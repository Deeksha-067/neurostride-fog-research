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
STAMP = "20261128"
HORIZONS = (1, 2, 3)
MODELS = ("LOGISTIC_REGRESSION", "HIST_GRADIENT_BOOSTING")
SENSORS = ("ankleL", "ankleR", "back", "wrist")
SEED = 20261128
BOOTSTRAPS = 500

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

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
            good = v[np.isfinite(v)]
            feat[name + "_missing"] = float(1 - len(good)/len(v))
            if len(good):
                feat[name + "_mean"] = float(np.mean(good))
                feat[name + "_std"] = float(np.std(good))
                feat[name + "_rms"] = float(np.sqrt(np.mean(good**2)))
                feat[name + "_range"] = float(np.ptp(good))
                feat[name + "_median_abs_diff"] = (
                    float(np.median(np.abs(np.diff(good)))) if len(good)>1 else 0.0
                )
            else:
                for s in ("mean","std","rms","range","median_abs_diff"):
                    feat[name + "_" + s] = np.nan
        records.append(feat)
        keys.append(f"{a}:{b}")
    X = pd.DataFrame(records)
    X.index = keys
    if X.index.has_duplicates:
        raise ValueError("Duplicate source-window keys")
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
    else:
        steps += [("model", HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=SEED
        ))]
    return Pipeline(steps)

def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1-1e-6)
    return np.log(p/(1-p)).reshape(-1, 1)

def fit_calibrator(oof_p, y):
    if len(np.unique(y)) < 2:
        raise ValueError("Calibration data has only one class")
    cal = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    cal.fit(logit(oof_p), y)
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

def auprc(y, p):
    return float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else np.nan

def event_metrics(frame, threshold, horizon):
    events = sorted(set(
        float(x) for x in frame.loc[
            (frame.label == 1) & frame.future_fog_onset_timestamp.notna(),
            "future_fog_onset_timestamp"
        ]
    ))
    alarms = []
    for _, g in frame.groupby(["subjectID","sessionID","taskID"], sort=False):
        g = g.sort_values("anchor_timestamp").reset_index(drop=True)
        active = g.probability.to_numpy() >= threshold
        idx = np.flatnonzero(active)
        if not len(idx):
            continue
        groups = [[int(idx[0])]]
        for k in idx[1:]:
            if g.loc[k, "anchor_timestamp"] - g.loc[groups[-1][-1], "anchor_timestamp"] <= 1.5:
                groups[-1].append(int(k))
            else:
                groups.append([int(k)])
        for group in groups:
            rows = g.iloc[group]
            alarms.append({
                "rows": rows,
                "start": float(rows.anchor_timestamp.iloc[0])
            })

    unmatched = set(events)
    matched = 0
    false_alarms = 0
    for alarm in sorted(alarms, key=lambda x: x["start"]):
        possible = []
        for ev in unmatched:
            if any(
                float(row.anchor_timestamp) < ev <= float(row.anchor_timestamp)+horizon
                for row in alarm["rows"].itertuples(index=False)
            ):
                possible.append(ev)
        if possible:
            unmatched.remove(min(possible))
            matched += 1
        else:
            false_alarms += 1

    exposure_hours = len(frame) / 3600.0  # one eligible anchor per second
    return {
        "eligible_events": len(events),
        "detected_events": matched,
        "event_sensitivity": matched/len(events) if events else np.nan,
        "alarm_episodes": len(alarms),
        "matched_alarm_episodes": matched,
        "false_alarm_episodes": false_alarms,
        "false_alarms_per_eligible_hour": (
            false_alarms/exposure_hours if exposure_hours > 0 else np.nan
        ),
        "eligible_monitoring_hours": exposure_hours
    }

def choose_threshold(y, p):
    thresholds = np.linspace(0.01, 0.99, 99)
    scores = [(f1_score(y, p >= t, zero_division=0), t) for t in thresholds]
    best = max(scores, key=lambda z: (z[0], z[1]))
    return float(best[1])

def bootstrap_ci(frame, seed):
    rng = np.random.default_rng(seed)
    subjects = frame.subjectID.unique()
    vals = []
    by = {s: frame[frame.subjectID == s] for s in subjects}
    for _ in range(BOOTSTRAPS):
        chosen = rng.choice(subjects, size=len(subjects), replace=True)
        sample = pd.concat([by[s] for s in chosen], ignore_index=True)
        score = auprc(sample.label.to_numpy(), sample.probability.to_numpy())
        if np.isfinite(score):
            vals.append(score)
    if not vals:
        return np.nan, np.nan
    return tuple(np.quantile(vals, [0.025, 0.975]).tolist())

def main():
    src_path = ROOT / "data/raw/fogstar/sensor_data.csv"
    source = pd.read_csv(src_path)
    sensor_cols = [c for c in source.columns if any(
        c.startswith(s + "_") for s in SENSORS
    )]
    if len(sensor_cols) != 24:
        raise ValueError(f"Expected 24 IMU channels, got {len(sensor_cols)}")

    overall, subjects_out, robustness_out, predictions = [], [], [], []

    for h in HORIZONS:
        cand_path = R / f"fogstar_h{h}s_continuous_candidates_{STAMP}.csv"
        man_path = R / f"fogstar_h{h}s_loso_manifest_{STAMP}.csv"
        cand = pd.read_csv(cand_path)
        manifest = pd.read_csv(man_path)
        cand["key"] = cand.source_start_row.astype(str) + ":" + cand.source_end_row.astype(str)
        manifest["key"] = manifest.source_start_row.astype(str) + ":" + manifest.source_end_row.astype(str)

        X = build_features(source, cand, sensor_cols)
        if not set(manifest.key).issubset(set(X.index)):
            raise ValueError("Manifest references missing feature windows")

        for model_name in MODELS:
            for fold in sorted(manifest.fold.unique()):
                fm = manifest[manifest.fold == fold]
                tr = fm[fm.partition == "TRAIN"].drop_duplicates("key")
                te = fm[fm.partition == "TEST"].drop_duplicates("key")
                if set(tr.subjectID) & set(te.subjectID):
                    raise ValueError("Outer subject leakage detected")
                if len(te) != len(cand[cand.subjectID == te.heldout_subject.iloc[0]]):
                    raise ValueError("Held-out test stream is incomplete")

                Xtr = X.loc[tr.key].reset_index(drop=True)
                ytr = tr.label.astype(int).to_numpy()
                groups = tr.subjectID.to_numpy()
                Xte = X.loc[te.key].reset_index(drop=True)
                yte = te.label.astype(int).to_numpy()

                if len(np.unique(ytr)) < 2:
                    raise ValueError("Outer training fold has one class")

                # Inner subject-level cross-fitting for calibration and threshold selection.
                unique_groups = np.unique(groups)
                n_splits = min(5, len(unique_groups))
                if n_splits < 3:
                    raise ValueError("Too few training subjects for inner validation")
                splitter = GroupKFold(n_splits=n_splits)
                oof = np.full(len(ytr), np.nan)

                for inner_tr, inner_va in splitter.split(Xtr, ytr, groups):
                    if len(np.unique(ytr[inner_tr])) < 2:
                        raise ValueError("Inner training split has one class")
                    inner_model = model_for(model_name)
                    inner_model.fit(Xtr.iloc[inner_tr], ytr[inner_tr])
                    oof[inner_va] = inner_model.predict_proba(Xtr.iloc[inner_va])[:, 1]

                if np.isnan(oof).any():
                    raise ValueError("Incomplete inner out-of-fold predictions")

                cal = fit_calibrator(oof, ytr)
                oof_cal = calibrated(cal, oof)
                threshold = choose_threshold(ytr, oof_cal)

                final_model = model_for(model_name)
                final_model.fit(Xtr, ytr)
                raw_test_p = final_model.predict_proba(Xte)[:, 1]
                test_p = calibrated(cal, raw_test_p)

                test_frame = te.copy().reset_index(drop=True)
                test_frame["probability"] = test_p
                test_frame["raw_probability"] = raw_test_p
                test_frame["threshold"] = threshold
                test_frame["model"] = model_name
                test_frame["horizon_s"] = h
                test_frame["fold"] = fold
                predictions.append(test_frame)

                hard = (test_p >= threshold).astype(int)
                event = event_metrics(test_frame, threshold, h)
                overall.append({
                    "horizon_s": h, "model": model_name, "fold": fold,
                    "heldout_subject": te.heldout_subject.iloc[0],
                    "test_windows": len(yte), "positives": int(yte.sum()),
                    "AUPRC": auprc(yte, test_p),
                    "AUROC": float(roc_auc_score(yte, test_p)) if len(np.unique(yte)) == 2 else np.nan,
                    "F1_nested_threshold": float(f1_score(yte, hard, zero_division=0)),
                    "precision_nested_threshold": float(precision_score(yte, hard, zero_division=0)),
                    "recall_nested_threshold": float(recall_score(yte, hard, zero_division=0)),
                    "Brier": float(brier_score_loss(yte, test_p)),
                    "ECE_10bin": ece(yte, test_p),
                    "selected_threshold": threshold,
                    **event
                })

                # Confidence-based abstention; fixed confidence cutoffs, no test fitting.
                confidence = np.maximum(test_p, 1-test_p)
                for c in (0.60, 0.70, 0.80):
                    keep = confidence >= c
                    subjects_out.append({
                        "horizon_s": h, "model": model_name, "fold": fold,
                        "heldout_subject": te.heldout_subject.iloc[0],
                        "confidence_cutoff": c,
                        "coverage": float(keep.mean()),
                        "selective_error": (
                            float(np.mean(hard[keep] != yte[keep])) if keep.any() else np.nan
                        ),
                        "retained_windows": int(keep.sum())
                    })

                # Simulated sensor dropout, using the same trained model/calibrator.
                for sensor in SENSORS:
                    Xdrop = Xte.copy()
                    cols = [c for c in Xdrop.columns if c.startswith(sensor + "_")]
                    Xdrop.loc[:, cols] = np.nan
                    pdrop = calibrated(cal, final_model.predict_proba(Xdrop)[:, 1])
                    robustness_out.append({
                        "horizon_s": h, "model": model_name, "fold": fold,
                        "heldout_subject": te.heldout_subject.iloc[0],
                        "stress_test": "DROP_" + sensor,
                        "AUPRC": auprc(yte, pdrop)
                    })

                # 10% training-feature-SD Gaussian perturbation.
                Xnoise = Xte.copy()
                rng = np.random.default_rng(SEED + h*1000 + fold)
                numeric_cols = [c for c in Xnoise.columns if not c.endswith("_missing")]
                scale = Xtr[numeric_cols].std(axis=0).fillna(0).to_numpy()
                noise = rng.normal(size=Xnoise[numeric_cols].shape) * (0.10 * scale)
                Xnoise.loc[:, numeric_cols] = Xnoise[numeric_cols].to_numpy() + noise
                pnoise = calibrated(cal, final_model.predict_proba(Xnoise)[:, 1])
                robustness_out.append({
                    "horizon_s": h, "model": model_name, "fold": fold,
                    "heldout_subject": te.heldout_subject.iloc[0],
                    "stress_test": "GAUSSIAN_NOISE_10PCT",
                    "AUPRC": auprc(yte, pnoise)
                })

    pred = pd.concat(predictions, ignore_index=True)
    fold_df = pd.DataFrame(overall)
    abstain_df = pd.DataFrame(subjects_out)
    robust_df = pd.DataFrame(robustness_out)

    # Cluster bootstrap by held-out subject, separately per horizon/model.
    ci_rows = []
    for (h, model), g in pred.groupby(["horizon_s","model"]):
        lo, hi = bootstrap_ci(g, SEED+h)
        ci_rows.append({
            "horizon_s": h, "model": model,
            "pooled_AUPRC": auprc(g.label.to_numpy(), g.probability.to_numpy()),
            "subject_bootstrap_95CI_low": lo,
            "subject_bootstrap_95CI_high": hi,
            "subjects": int(g.subjectID.nunique())
        })

    paths = {
        "fold": R / f"fogstar_reliability_fold_metrics_{STAMP}.csv",
        "pred": R / f"fogstar_reliability_predictions_{STAMP}.csv",
        "abstain": R / f"fogstar_abstention_metrics_{STAMP}.csv",
        "robust": R / f"fogstar_robustness_metrics_{STAMP}.csv",
        "ci": R / f"fogstar_subject_bootstrap_ci_{STAMP}.csv"
    }
    fold_df.to_csv(paths["fold"], index=False)
    pred.to_csv(paths["pred"], index=False)
    abstain_df.to_csv(paths["abstain"], index=False)
    robust_df.to_csv(paths["robust"], index=False)
    pd.DataFrame(ci_rows).to_csv(paths["ci"], index=False)

    summary = {
        "status": "COMPLETED",
        "sklearn": sklearn.__version__,
        "protocol": "Outer 22-fold LOSO; inner 5-fold GroupKFold calibration/threshold selection",
        "threshold": "F1-maximising threshold selected only from inner OOF predictions",
        "calibration": "Logistic/Platt calibration fitted on inner OOF predictions",
        "event_matching": "Alarm episodes matched to eligible FoG onset within forecast horizon",
        "false_alarm_denominator": "Eligible candidate anchors at 1-second stride",
        "abstention": "Confidence cutoffs 0.60, 0.70, 0.80",
        "robustness": "Single-sensor feature dropout and 10% training-SD Gaussian noise",
        "limitations": [
            "Event metrics are limited to events represented in eligible candidate windows",
            "Eligible monitoring hours exclude windows removed by the event guard and continuity rules",
            "False alarm rate is per eligible monitoring hour, not total wall-clock recording hour",
            "Sensor dropout and Gaussian noise are simulated feature-level perturbations",
            "No external dataset validation or PPG modality",
            "Nested calibration is cross-fitted; calibration transfer to the full outer model remains an approximation"
        ],
        "outputs": {k: str(v) for k,v in paths.items()}
    }
    summary_path = R / f"fogstar_reliability_summary_{STAMP}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ledger = R / f"fogstar_reliability_sha256_{STAMP}.txt"
    inputs = [src_path, Path(__file__)]
    for h in HORIZONS:
        inputs += [
            R / f"fogstar_h{h}s_continuous_candidates_{STAMP}.csv",
            R / f"fogstar_h{h}s_loso_manifest_{STAMP}.csv"
        ]
    inputs += list(paths.values()) + [summary_path]
    ledger.write_text("\n".join(f"{sha(p)}  {p}" for p in inputs) + "\n", encoding="utf-8")

    print("NESTED RELIABILITY EXPERIMENT: COMPLETED")
    for row in ci_rows:
        print(
            f"H{row['horizon_s']} {row['model']}: "
            f"AUPRC={row['pooled_AUPRC']:.4f} "
            f"SUBJECT_BOOTSTRAP_95CI=[{row['subject_bootstrap_95CI_low']:.4f},"
            f"{row['subject_bootstrap_95CI_high']:.4f}]"
        )
    print(f"FOLD_EVALUATIONS={len(fold_df)} | PREDICTIONS={len(pred)}")
    print("EVENT_METRICS=RECORDED | ABSTENTION=RECORDED | ROBUSTNESS=RECORDED")
    print("REPORTS=CREATED | SHA256=RECORDED")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
