from pathlib import Path
import hashlib, json, warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score,
    precision_score, recall_score, brier_score_loss
)

ROOT = Path(r"C:\Users\deeks\parkinsons-fog-research")
R = ROOT / "reports"
STAMP = "20261128_corrected"
HORIZONS = (1, 2, 3)
MODELS = ("LOGISTIC_REGRESSION", "HIST_GRADIENT_BOOSTING")
SENSORS = ("ankleL", "ankleR", "back", "wrist")
SEED = 20261128
BOOTSTRAPS = 2000
CONFIDENCE_CUTOFFS = (0.60, 0.70, 0.80)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def keyframe(df):
    return df.source_start_row.astype(str) + ":" + df.source_end_row.astype(str)

def build_features(source, candidates, sensor_cols):
    arr = source[sensor_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    records, keys = [], []
    for row in candidates.itertuples(index=False):
        a, b = int(row.source_start_row), int(row.source_end_row)
        w = arr[a:b+1]
        if len(w) == 0:
            raise ValueError("Empty observation window")
        feat = {}
        for j, name in enumerate(sensor_cols):
            v = w[:, j]
            valid = np.isfinite(v)
            good = v[valid]
            feat[name + "_missing"] = float(1 - valid.mean())
            if len(good):
                feat[name + "_mean"] = float(np.mean(good))
                feat[name + "_std"] = float(np.std(good))
                feat[name + "_rms"] = float(np.sqrt(np.mean(good**2)))
                feat[name + "_range"] = float(np.ptp(good))
                # Only differences between adjacent source rows that are both valid.
                adjacent = valid[:-1] & valid[1:]
                diffs = np.abs(np.diff(v)[adjacent])
                feat[name + "_median_abs_diff"] = (
                    float(np.median(diffs)) if len(diffs) else np.nan
                )
            else:
                for suffix in ("mean", "std", "rms", "range", "median_abs_diff"):
                    feat[name + "_" + suffix] = np.nan
        records.append(feat)
        keys.append(f"{a}:{b}")
    X = pd.DataFrame(records, index=keys)
    if X.index.has_duplicates:
        raise ValueError("Duplicate feature keys")
    return X

def model_for(name):
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if name == "LOGISTIC_REGRESSION":
        steps += [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000, class_weight="balanced",
                solver="liblinear", random_state=SEED
            ))
        ]
    elif name == "HIST_GRADIENT_BOOSTING":
        steps += [("model", HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=SEED
        ))]
    else:
        raise ValueError(name)
    return Pipeline(steps)

def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1-1e-6)
    return np.log(p/(1-p)).reshape(-1, 1)

def fit_calibrator(p, y):
    if len(np.unique(y)) < 2:
        raise ValueError("Inner OOF calibration data has only one class")
    cal = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    cal.fit(logit(p), y)
    return cal

def calibrated(cal, p):
    return cal.predict_proba(logit(p))[:, 1]

def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins+1)
    ans = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (
            (p < edges[i+1]) if i < bins-1 else (p <= edges[i+1])
        )
        if mask.any():
            ans += mask.mean() * abs(float(y[mask].mean()-p[mask].mean()))
    return float(ans)

def metrics(y, p, threshold):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = p >= threshold
    return {
        "prevalence_auprc_baseline": float(y.mean()) if len(y) else np.nan,
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p),
        "threshold": float(threshold)
    }

def choose_threshold(y, p):
    # Same prespecified F1 objective and high-threshold tie-break as the original.
    scores = [(f1_score(y, p >= t, zero_division=0), t)
              for t in np.linspace(0.01, 0.99, 99)]
    return float(max(scores, key=lambda z: (z[0], z[1]))[1])

def event_metrics(frame, threshold, horizon):
    # Event identity is retained within subject/session/task.
    group_cols = ["subjectID", "sessionID", "taskID"]
    events = {}
    for r in frame.loc[
        (frame.label == 1) & frame.future_fog_onset_timestamp.notna()
    ].itertuples(index=False):
        gid = tuple(getattr(r, c) for c in group_cols)
        ev = float(r.future_fog_onset_timestamp)
        events.setdefault(gid, set()).add(ev)

    alarms = []
    for gid, g in frame.groupby(group_cols, sort=False):
        g = g.sort_values("anchor_timestamp").reset_index(drop=True)
        idx = np.flatnonzero(g.probability.to_numpy() >= threshold)
        if not len(idx):
            continue
        episodes = [[int(idx[0])]]
        for k in idx[1:]:
            if float(g.loc[k, "anchor_timestamp"] -
                     g.loc[episodes[-1][-1], "anchor_timestamp"]) <= 1.5:
                episodes[-1].append(int(k))
            else:
                episodes.append([int(k)])
        for ep in episodes:
            rows = g.iloc[ep]
            alarms.append({
                "group": gid,
                "rows": rows,
                "start": float(rows.anchor_timestamp.iloc[0])
            })

    unmatched = {gid: set(vals) for gid, vals in events.items()}
    matched = 0
    false_alarms = 0
    for alarm in sorted(alarms, key=lambda x: (x["group"], x["start"])):
        gid = alarm["group"]
        possible = []
        for ev in unmatched.get(gid, set()):
            if any(
                float(row.anchor_timestamp) < ev <=
                float(row.anchor_timestamp) + horizon
                for row in alarm["rows"].itertuples(index=False)
            ):
                possible.append(ev)
        if possible:
            unmatched[gid].remove(min(possible))
            matched += 1
        else:
            false_alarms += 1

    n_events = sum(len(v) for v in events.values())
    exposure = len(frame) / 3600.0  # eligible candidate-anchor hours, not wall-clock hours
    return {
        "eligible_events": n_events,
        "detected_events": matched,
        "event_sensitivity": matched/n_events if n_events else np.nan,
        "alarm_episodes": len(alarms),
        "matched_alarm_episodes": matched,
        "false_alarm_episodes": false_alarms,
        "false_alarms_per_eligible_candidate_hour":
            false_alarms/exposure if exposure > 0 else np.nan,
        "eligible_candidate_anchor_hours": exposure
    }

def risk_coverage(y, p, threshold):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = p >= threshold
    error = (pred != y).astype(float)
    # Margin from the operating decision boundary, not epistemic uncertainty.
    margin = np.abs(p - threshold)
    order = np.argsort(-margin)
    rows = []
    for coverage in CONFIDENCE_CUTOFFS:
        n = max(1, int(np.ceil(len(y) * coverage)))
        keep = order[:n]
        rows.append({
            "coverage": n/len(y),
            "selective_error": float(error[keep].mean()),
            "retained_windows": int(n),
            "margin_definition": "absolute_probability_distance_from_selected_threshold"
        })
    # AURC using all ranked observations.
    ordered_error = error[order]
    cumulative = np.cumsum(ordered_error) / np.arange(1, len(y)+1)
    aurc = float(np.mean(cumulative))
    return rows, aurc

def bootstrap_metrics(frame, seed):
    rng = np.random.default_rng(seed)
    subjects = np.array(sorted(frame.subjectID.unique()))
    by = {s: frame[frame.subjectID == s] for s in subjects}
    vals = []
    for _ in range(BOOTSTRAPS):
        chosen = rng.choice(subjects, size=len(subjects), replace=True)
        sample = pd.concat([by[s] for s in chosen], ignore_index=True)
        if sample.label.nunique() == 2:
            vals.append(average_precision_score(sample.label, sample.probability))
    if len(vals) < BOOTSTRAPS * 0.5:
        warnings.warn("Many bootstrap replicates lacked both classes")
    return (
        float(np.quantile(vals, .025)) if vals else np.nan,
        float(np.quantile(vals, .975)) if vals else np.nan,
        len(vals)
    )

def main():
    source_path = ROOT / "data" / "raw" / "fogstar" / "sensor_data.csv"
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    source = pd.read_csv(source_path)
    sensor_cols = [
        c for c in source.columns
        if any(c.startswith(s + "_") for s in SENSORS)
    ]
    if len(sensor_cols) != 24:
        raise ValueError(f"Expected 24 IMU channels, found {len(sensor_cols)}")

    output_names = [
        f"fogstar_corrected_fold_metrics_{STAMP}.csv",
        f"fogstar_corrected_predictions_{STAMP}.csv",
        f"fogstar_corrected_robustness_{STAMP}.csv",
        f"fogstar_corrected_abstention_{STAMP}.csv",
        f"fogstar_corrected_bootstrap_{STAMP}.csv",
        f"fogstar_corrected_paired_bootstrap_{STAMP}.csv",
        f"fogstar_corrected_summary_{STAMP}.json",
        f"fogstar_corrected_sha256_{STAMP}.txt"
    ]
    paths = {n: R/n for n in output_names}
    collisions = [str(p) for p in paths.values() if p.exists()]
    if collisions:
        raise FileExistsError("Refusing to overwrite: " + ", ".join(collisions))

    fold_rows, pred_frames, robust_rows, abst_rows = [], [], [], []
    feature_cache = {}

    for h in HORIZONS:
        candidates_path = R / f"fogstar_h{h}s_continuous_candidates_20261128.csv"
        manifest_path = R / f"fogstar_h{h}s_loso_manifest_20261128.csv"
        candidates = pd.read_csv(candidates_path)
        manifest = pd.read_csv(manifest_path)
        candidates["key"] = keyframe(candidates)
        manifest["key"] = keyframe(manifest)
        if candidates.key.duplicated().any():
            raise ValueError(f"H{h}: duplicate candidate keys")
        if not set(manifest.loc[manifest.partition == "TEST", "key"]).issubset(set(candidates.key)):
            raise ValueError(f"H{h}: test manifest not contained in full candidates")

        X = build_features(source, candidates, sensor_cols)
        X.index.name = "key"
        feature_cache[h] = X
        candidate_by_key = candidates.set_index("key", drop=False)

        for fold in sorted(manifest.fold.unique()):
            fm = manifest[manifest.fold == fold]
            tr = fm[(fm.partition == "TRAIN") & (fm.negative_sampled.astype(bool) | (fm.label == 1))].copy()
            te = fm[fm.partition == "TEST"].copy()
            if tr.empty or te.empty:
                raise ValueError(f"H{h} fold {fold}: empty train/test")
            heldout = int(fm.heldout_subject.iloc[0])
            train_subjects = tr.subjectID.nunique()
            if heldout in set(tr.subjectID):
                raise ValueError("LOSO subject leakage detected")
            if te.subjectID.nunique() != 1 or int(te.subjectID.iloc[0]) != heldout:
                raise ValueError("Invalid outer test subject")

            # Inner validation is the complete, unsampled candidate stream for each
            # held-out inner subject. Only inner model fitting uses sampled negatives.
            groups = tr.subjectID.to_numpy()
            n_splits = min(5, len(np.unique(groups)))
            if n_splits < 2:
                raise ValueError("Insufficient inner subject groups")
            splitter = GroupKFold(n_splits=n_splits)
            oof_p, oof_y, oof_subject = [], [], []

            for inner_tr_idx, inner_va_idx in splitter.split(tr, tr.label, groups):
                inner_train = tr.iloc[inner_tr_idx]
                inner_val_subjects = set(tr.iloc[inner_va_idx].subjectID.unique())
                inner_val = candidates[candidates.subjectID.isin(inner_val_subjects)].copy()
                if inner_val.empty:
                    raise ValueError("Empty complete inner validation stream")
                Xitr = X.loc[inner_train.key]
                yitr = inner_train.label.astype(int).to_numpy()
                if len(np.unique(yitr)) < 2:
                    raise ValueError("Inner training fold contains one class")
                Xiva = X.loc[inner_val.key]
                model = model_for("LOGISTIC_REGRESSION")
                # Fit each model separately below; this placeholder is not used.
                del model

                for model_name in MODELS:
                    pass

                # Store validation subjects and rows; models are trained in the
                # model-specific loop below to prevent cross-model contamination.
                if "inner_cache" not in locals():
                    inner_cache = {}
                inner_cache[(h, fold, len(oof_p))] = (inner_train, inner_val)

            for model_name in MODELS:
                inner_predictions = []
                for inner_train, inner_val in [
                    inner_cache[k] for k in list(inner_cache)
                    if k[0] == h and k[1] == fold
                ]:
                    mdl = model_for(model_name)
                    Xitr = X.loc[inner_train.key]
                    yitr = inner_train.label.astype(int).to_numpy()
                    mdl.fit(Xitr, yitr)
                    raw = mdl.predict_proba(X.loc[inner_val.key])[:, 1]
                    part = inner_val[[
                        "key", "subjectID", "sessionID", "taskID", "label",
                        "anchor_timestamp", "future_fog_onset_timestamp",
                        "source_start_row", "source_end_row"
                    ]].copy()
                    part["raw_probability"] = raw
                    inner_predictions.append(part)

                oof = pd.concat(inner_predictions, ignore_index=True)
                if oof.key.duplicated().any():
                    raise ValueError("Duplicate inner OOF predictions")
                if len(oof) != sum(candidates.subjectID.isin(tr.subjectID.unique())):
                    raise ValueError("Incomplete inner OOF validation stream")
                cal = fit_calibrator(
                    oof.raw_probability.to_numpy(),
                    oof.label.astype(int).to_numpy()
                )
                oof["probability"] = calibrated(cal, oof.raw_probability.to_numpy())
                threshold = choose_threshold(
                    oof.label.astype(int).to_numpy(),
                    oof.probability.to_numpy()
                )

                final_model = model_for(model_name)
                final_model.fit(X.loc[tr.key], tr.label.astype(int).to_numpy())
                raw_test = final_model.predict_proba(X.loc[te.key])[:, 1]
                test_p = calibrated(cal, raw_test)

                test = te[[
                    "key", "subjectID", "sessionID", "taskID", "label",
                    "anchor_timestamp", "future_fog_onset_timestamp",
                    "source_start_row", "source_end_row"
                ]].copy()
                test["probability"] = test_p
                m = metrics(test.label, test_p, threshold)
                ev = event_metrics(test, threshold, h)
                fold_rows.append({
                    "horizon_s": h, "model": model_name, "fold": int(fold),
                    "heldout_subject": heldout, "train_subjects": train_subjects,
                    "test_windows": len(test), "test_positives": int(test.label.sum()),
                    "inner_oof_windows": len(oof), **m, **ev
                })
                test["horizon_s"] = h
                test["model"] = model_name
                test["fold"] = int(fold)
                test["heldout_subject"] = heldout
                test["selected_threshold"] = threshold
                pred_frames.append(test)

                rr, aurc = risk_coverage(test.label, test_p, threshold)
                for r in rr:
                    abst_rows.append({
                        "horizon_s": h, "model": model_name,
                        "heldout_subject": heldout, "threshold": threshold,
                        "aurc": aurc, **r
                    })

                # Feature-level robustness; explicitly not physical sensor simulation.
                for sensor in SENSORS:
                    stressed = X.loc[te.key].copy()
                    cols = [c for c in stressed.columns if c.startswith(sensor + "_")]
                    for c in cols:
                        stressed[c] = 1.0 if c.endswith("_missing") else np.nan
                    pp = calibrated(cal, final_model.predict_proba(stressed)[:, 1])
                    sm = metrics(test.label, pp, threshold)
                    robust_rows.append({
                        "horizon_s": h, "model": model_name,
                        "heldout_subject": heldout, "stress": "FEATURE_SENSOR_DROPOUT_" + sensor,
                        **sm
                    })

                stressed = X.loc[te.key].copy()
                rng = np.random.default_rng(SEED + h*1000 + fold)
                for c in stressed.columns:
                    if not c.endswith("_missing"):
                        sd = float(X.loc[tr.key, c].std(skipna=True))
                        if np.isfinite(sd) and sd > 0:
                            noise = rng.normal(0, .10*sd, size=len(stressed))
                            stressed[c] = stressed[c].to_numpy(dtype=float) + noise
                pp = calibrated(cal, final_model.predict_proba(stressed)[:, 1])
                sm = metrics(test.label, pp, threshold)
                robust_rows.append({
                    "horizon_s": h, "model": model_name,
                    "heldout_subject": heldout, "stress": "FEATURE_NOISE_10PCT_TRAIN_SD",
                    **sm
                })

            # Clear fold-specific inner cache.
            for k in [k for k in inner_cache if k[0] == h and k[1] == fold]:
                del inner_cache[k]

    folds = pd.DataFrame(fold_rows)
    predictions = pd.concat(pred_frames, ignore_index=True)
    robustness = pd.DataFrame(robust_rows)
    abstention = pd.DataFrame(abst_rows)

    bootstrap_rows, paired_rows = [], []
    for h in HORIZONS:
        frames = {}
        for model_name in MODELS:
            f = predictions[
                (predictions.horizon_s == h) & (predictions.model == model_name)
            ].copy()
            lo, hi, valid = bootstrap_metrics(f, SEED+h)
            frames[model_name] = f
            bootstrap_rows.append({
                "horizon_s": h, "model": model_name,
                "pooled_auprc": average_precision_score(f.label, f.probability)
                    if f.label.nunique() == 2 else np.nan,
                "bootstrap_ci_lower": lo, "bootstrap_ci_upper": hi,
                "valid_bootstrap_replicates": valid,
                "requested_bootstrap_replicates": BOOTSTRAPS
            })

        a, b = frames[MODELS[0]], frames[MODELS[1]]
        paired = a[["subjectID", "label", "probability"]].merge(
            b[["subjectID", "label", "probability"]],
            on="subjectID", suffixes=("_lr", "_hgb"), validate="many_to_many"
        )
        # Paired cluster bootstrap: resample subjects identically for both models.
        subjects = np.array(sorted(paired.subjectID.unique()))
        by = {s: paired[paired.subjectID == s] for s in subjects}
        rng = np.random.default_rng(SEED+100+h)
        diffs = []
        for _ in range(BOOTSTRAPS):
            chosen = rng.choice(subjects, len(subjects), replace=True)
            sample = pd.concat([by[s] for s in chosen], ignore_index=True)
            if sample.label_lr.nunique() == 2 and sample.label_hgb.nunique() == 2:
                d = average_precision_score(sample.label_lr, sample.probability_lr) - \
                    average_precision_score(sample.label_hgb, sample.probability_hgb)
                diffs.append(float(d))
        paired_rows.append({
            "horizon_s": h,
            "comparison": "LOGISTIC_REGRESSION_MINUS_HIST_GRADIENT_BOOSTING",
            "mean_paired_bootstrap_difference": float(np.mean(diffs)) if diffs else np.nan,
            "ci_lower": float(np.quantile(diffs, .025)) if diffs else np.nan,
            "ci_upper": float(np.quantile(diffs, .975)) if diffs else np.nan,
            "valid_replicates": len(diffs),
            "requested_replicates": BOOTSTRAPS
        })

    folds.to_csv(paths[f"fogstar_corrected_fold_metrics_{STAMP}.csv"], index=False)
    predictions.to_csv(paths[f"fogstar_corrected_predictions_{STAMP}.csv"], index=False)
    robustness.to_csv(paths[f"fogstar_corrected_robustness_{STAMP}.csv"], index=False)
    abstention.to_csv(paths[f"fogstar_corrected_abstention_{STAMP}.csv"], index=False)
    pd.DataFrame(bootstrap_rows).to_csv(paths[f"fogstar_corrected_bootstrap_{STAMP}.csv"], index=False)
    pd.DataFrame(paired_rows).to_csv(paths[f"fogstar_corrected_paired_bootstrap_{STAMP}.csv"], index=False)

    summary = {
        "status": "COMPLETED",
        "sklearn": sklearn.__version__,
        "protocol": "Outer 22-fold LOSO; inner subject GroupKFold; sampled negatives for fitting only; complete candidate streams for inner validation",
        "observation_window_seconds": 3,
        "stride_seconds": 1,
        "horizons_seconds": list(HORIZONS),
        "models": list(MODELS),
        "calibration": "Platt calibration on complete-prevalence inner OOF predictions; transfer to final outer model remains approximate",
        "threshold": "F1-maximising threshold selected on complete-prevalence calibrated inner OOF predictions; highest threshold breaks ties",
        "event_matching": "One-to-one matching within subject/session/task; only events represented by eligible candidate windows are counted",
        "exposure": "Eligible candidate-anchor hours, not wall-clock monitoring hours",
        "abstention": "Decision-boundary margin risk-coverage; margin is not epistemic uncertainty",
        "robustness": "Feature-level sensor dropout and 10% training-SD feature noise; not raw-signal perturbation",
        "bootstrap_replicates": BOOTSTRAPS,
        "limitations": [
            "Only two tabular model families evaluated in this corrected run",
            "No deep-learning models in this run",
            "Event denominator restricted to events represented in eligible candidate streams",
            "Eligible candidate-anchor hours are not wall-clock recording hours",
            "Feature-level robustness is not physical sensor-level robustness",
            "Calibration transfer from inner cross-fitted models to final outer models remains approximate",
            "No independent Daphnet benchmark or cross-dataset validation in this run",
            "No PPG/autonomic modality"
        ],
        "outputs": {k: str(v) for k, v in paths.items()}
    }
    summary_path = paths[f"fogstar_corrected_summary_{STAMP}.json"]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ledger = paths[f"fogstar_corrected_sha256_{STAMP}.txt"]
    inputs = [source_path]
    for h in HORIZONS:
        inputs += [
            R / f"fogstar_h{h}s_continuous_candidates_20261128.csv",
            R / f"fogstar_h{h}s_loso_manifest_20261128.csv"
        ]
    inputs += list(paths.values()) + [summary_path]
    ledger.write_text(
        "\n".join(f"{sha(p)}  {p}" for p in inputs if p.exists()) + "\n",
        encoding="utf-8"
    )

    print("CORRECTED EXPERIMENT: COMPLETED")
    print(f"FOLDS={folds.shape[0]} | PREDICTIONS={len(predictions)}")
    print(f"ROBUSTNESS_ROWS={len(robustness)} | ABSTENTION_ROWS={len(abstention)}")
    print(f"BOOTSTRAP={BOOTSTRAPS} | MODELS={len(MODELS)} | HORIZONS={len(HORIZONS)}")
    print("OUTPUTS=CREATED | SHA256=RECORDED")

if __name__ == "__main__":
    main()
