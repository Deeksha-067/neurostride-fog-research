"""FoG-STAR v4: subject-independent anticipatory FoG benchmark with false-alarm-capped
operating points, wall-clock exposure and per-subject reporting.

Does NOT modify v3 or any frozen input. Writes only to a new timestamped directory.
Protocol (same as v3 unless stated):
  * outer 22-fold LOSO, inner subject GroupKFold(5), negatives sampled 3:1 for fitting only
  * Platt calibration on complete-stream inner OOF predictions
  * thresholds chosen ONLY from inner OOF event-level results:
      - FA-capped: max event sensitivity s.t. FA/h <= cap, caps 0.5, 1, 2 (primary policy)
      - F1-max: reported separately (v3 policy, secondary)
  * exposure reported two ways: eligible-anchor hours AND raw wall-clock hours of the subject
Usage: python -I run_fogstar_v4_fa_capped_20261212.py [--horizons 1 2 3] [--models LR HGB RF XGB]
       [--max-folds N]   (N only for smoke tests; outputs are labelled SMOKE)
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
SENSORS = ("ankleL", "ankleR", "back", "wrist")
SEED = 20261212
CAPS = (0.5, 1.0, 2.0)
MERGE_S = 1.5          # same alarm-episode merge gap as v3 (anchors are 1 s apart)
N_GRID = 300


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_features(source, cand, cols):
    arr = source[cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    recs, keys = [], []
    for r in cand.itertuples(index=False):
        a, b = int(r.source_start_row), int(r.source_end_row)
        w = arr[a:b + 1]
        f = {}
        for j, n in enumerate(cols):
            v = w[:, j]; ok = np.isfinite(v); g = v[ok]
            f[n + "_missing"] = float(1 - ok.mean())
            if len(g):
                f[n + "_mean"] = g.mean(); f[n + "_std"] = g.std()
                f[n + "_rms"] = np.sqrt((g ** 2).mean()); f[n + "_range"] = np.ptp(g)
                adj = ok[:-1] & ok[1:]
                d = np.abs(np.diff(v)[adj])
                f[n + "_median_abs_diff"] = float(np.median(d)) if len(d) else np.nan
            else:
                for s in ("mean", "std", "rms", "range", "median_abs_diff"):
                    f[n + "_" + s] = np.nan
        recs.append(f); keys.append(f"{a}:{b}")
    X = pd.DataFrame(recs, index=keys)
    assert not X.index.has_duplicates
    return X


def make_model(name):
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if name == "LR":
        steps += [("scale", StandardScaler()),
                  ("m", LogisticRegression(max_iter=2000, class_weight="balanced",
                                           solver="liblinear", random_state=SEED))]
    elif name == "HGB":
        steps += [("m", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
                  max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED))]
    elif name == "RF":
        steps += [("m", RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                  class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]
    elif name == "XGB":
        from xgboost import XGBClassifier   # install on the server venv if missing
        steps += [("m", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                  eval_metric="logloss", n_jobs=4))]
    else:
        raise ValueError(name)
    return Pipeline(steps)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def ece(y, p, bins=10):
    e = np.linspace(0, 1, bins + 1); out = 0.0
    for i in range(bins):
        m = (p >= e[i]) & ((p < e[i + 1]) if i < bins - 1 else (p <= e[i + 1]))
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


class EventIndex:
    """Fast event-level scoring over many thresholds for one candidate stream."""
    def __init__(self, df, horizon):
        self.h = horizon; self.groups = []
        self.n_events = 0
        for _, g in df.groupby(["subjectID", "sessionID", "taskID"], sort=False):
            g = g.sort_values("anchor_timestamp")
            t = g.anchor_timestamp.to_numpy(float)
            ev = np.unique(g.loc[g.label == 1, "future_fog_onset_timestamp"].dropna().to_numpy(float))
            self.n_events += len(ev)
            self.groups.append((t, g.probability.to_numpy(float), ev))
        self.hours = len(df) / 3600.0

    def score(self, thr):
        det = fa = alarms = 0
        for t, p, ev in self.groups:
            idx = np.flatnonzero(p >= thr)
            if not len(idx):
                continue
            br = np.flatnonzero(np.diff(t[idx]) > MERGE_S) + 1
            eps = np.split(idx, br)
            alarms += len(eps)
            free = set(ev.tolist())
            for ep in eps:   # chronological one-to-one matching, earliest eligible onset
                hit = [e for e in free if np.any((t[ep] < e) & (e <= t[ep] + self.h))]
                if hit:
                    free.remove(min(hit)); det += 1
                else:
                    fa += 1
        return det, fa, alarms


def choose_thresholds(oof_df, horizon, wall_hours):
    """Pick thresholds from inner OOF only. Returns {policy: threshold}."""
    ix = EventIndex(oof_df, horizon)
    p = oof_df.probability.to_numpy()
    grid = np.unique(np.quantile(p, np.linspace(0, 1, N_GRID)))
    grid = np.append(grid, np.nextafter(p.max(), 2))
    rows = []
    y = oof_df.label.to_numpy(int)
    for thr in grid:
        det, fa, _ = ix.score(thr)
        pred = p >= thr
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int(((~pred) & (y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        rows.append((thr, det, fa / ix.hours, f1, fa / wall_hours))
    out = {}
    for cap in CAPS:
        feas = [r for r in rows if r[2] <= cap]
        # max sensitivity; tie -> lower threshold (more alarms within cap)
        best = max(feas, key=lambda r: (r[1], -r[0])) if feas else max(rows, key=lambda r: r[0])
        out[f"FA{cap}"] = float(best[0])
        # secondary: cap on false alarms per WALL-CLOCK hour of the inner subjects
        feas_w = [r for r in rows if r[4] <= cap]
        bw = max(feas_w, key=lambda r: (r[1], -r[0])) if feas_w else max(rows, key=lambda r: r[0])
        out[f"WALL_FA{cap}"] = float(bw[0])
    out["F1MAX"] = float(max(rows, key=lambda r: (r[3], r[0]))[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--models", nargs="+", default=["LR", "HGB", "RF"])
    ap.add_argument("--max-folds", type=int, default=None)
    a = ap.parse_args()
    smoke = a.max_folds is not None
    stamp = time.strftime("%Y%m%dT%H%M%S") + ("_SMOKE" if smoke else "")
    out = ROOT / "outputs" / f"fogstar_v4_fa_capped_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    src_path = ROOT / "data" / "raw" / "fogstar" / "sensor_data.csv"
    source = pd.read_csv(src_path)
    cols = [c for c in source.columns if any(c.startswith(s + "_") for s in SENSORS)]
    assert len(cols) == 24
    # wall-clock exposure per subject = sum of (max-min timestamp) over its recordings
    wc = (source.groupby(["subjectID", "sessionID", "taskID"]).timestamp
          .agg(lambda s: s.max() - s.min()).groupby("subjectID").sum() / 3600.0)

    fold_rows, pred_frames = [], []
    for h in a.horizons:
        cand = pd.read_csv(R / f"fogstar_h{h}s_continuous_candidates_20261128.csv")
        man = pd.read_csv(R / f"fogstar_h{h}s_loso_manifest_20261128.csv")
        for d in (cand, man):
            d["key"] = d.source_start_row.astype(str) + ":" + d.source_end_row.astype(str)
        X = build_features(source, cand, cols)
        folds = sorted(man.fold.unique())[: a.max_folds]
        for fold in folds:
            fm = man[man.fold == fold]
            tr = fm[(fm.partition == "TRAIN") & (fm.negative_sampled.astype(bool) | (fm.label == 1))]
            te = fm[fm.partition == "TEST"]
            ho = int(fm.heldout_subject.iloc[0])
            assert ho not in set(tr.subjectID), "LOSO leakage"
            splits = list(GroupKFold(n_splits=min(5, tr.subjectID.nunique()))
                          .split(tr, tr.label, tr.subjectID.to_numpy()))
            for mname in a.models:
                parts = []
                for itr, iva in splits:
                    sub_tr = tr.iloc[itr]
                    val = cand[cand.subjectID.isin(tr.iloc[iva].subjectID.unique())]
                    m = make_model(mname).fit(X.loc[sub_tr.key], sub_tr.label.astype(int))
                    q = val[["key", "subjectID", "sessionID", "taskID", "label",
                             "anchor_timestamp", "future_fog_onset_timestamp"]].copy()
                    q["raw"] = m.predict_proba(X.loc[val.key])[:, 1]
                    parts.append(q)
                oof = pd.concat(parts, ignore_index=True)
                cal = LogisticRegression(C=1.0, max_iter=1000).fit(logit(oof.raw), oof.label.astype(int))
                oof["probability"] = cal.predict_proba(logit(oof.raw))[:, 1]
                thr = choose_thresholds(oof, h, float(sum(wc.get(int(k), 0) for k in oof.subjectID.unique())))

                final = make_model(mname).fit(X.loc[tr.key], tr.label.astype(int))
                t = te[["key", "subjectID", "sessionID", "taskID", "label",
                        "anchor_timestamp", "future_fog_onset_timestamp"]].copy()
                t["probability"] = cal.predict_proba(logit(final.predict_proba(X.loc[te.key])[:, 1]))[:, 1]
                y = t.label.to_numpy(int); p = t.probability.to_numpy()
                ixe = EventIndex(t, h)
                base = dict(horizon_s=h, model=mname, fold=int(fold), heldout_subject=ho,
                            test_windows=len(t), test_positives=int(y.sum()),
                            auprc=average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan,
                            auroc=roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
                            brier=brier_score_loss(y, p), ece=ece(y, p),
                            anchor_hours=ixe.hours, wallclock_hours=float(wc.get(ho, np.nan)))
                for pol, th in thr.items():
                    det, fa, al = ixe.score(th)
                    fold_rows.append({**base, "policy": pol, "threshold": th,
                                      "eligible_events": ixe.n_events, "detected": det,
                                      "false_alarm_episodes": fa, "alarm_episodes": al})
                t["horizon_s"] = h; t["model"] = mname; t["fold"] = int(fold)
                pred_frames.append(t)
                print(f"H{h} fold {fold} {mname} done", flush=True)

    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(out / "fold_policy_metrics.csv", index=False)
    pd.concat(pred_frames).to_csv(out / "outer_predictions.csv", index=False)
    g = folds_df.groupby(["horizon_s", "model", "policy"]).agg(
        events=("eligible_events", "sum"), detected=("detected", "sum"),
        fa=("false_alarm_episodes", "sum"), anchor_h=("anchor_hours", "sum"),
        wallclock_h=("wallclock_hours", "sum")).reset_index()
    g["sensitivity"] = g.detected / g.events
    g["fa_per_anchor_h"] = g.fa / g.anchor_h
    g["fa_per_wallclock_h"] = g.fa / g.wallclock_h
    g.to_csv(out / "pooled_summary.csv", index=False)
    # frozen-provenance record
    inputs = [src_path] + sorted(R.glob("fogstar_h?s_*_20261128.csv"))
    cfg = dict(seed=SEED, caps=CAPS, merge_gap_s=MERGE_S, grid=N_GRID, args=vars(a),
               sklearn=sklearn.__version__, script=Path(__file__).name, script_sha256=sha(__file__),
               inputs={p.name: sha(p) for p in inputs},
               notes="Exposure reported as anchor-hours and wall-clock hours; thresholds from inner OOF only.")
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(g.round(3).to_string())
    print("OUTPUT:", out)


if __name__ == "__main__":
    sys.exit(main())
