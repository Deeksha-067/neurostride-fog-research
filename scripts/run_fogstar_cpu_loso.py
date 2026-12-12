from pathlib import Path
import hashlib, json, platform, warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, brier_score_loss
)

ROOT = Path(r"C:\Users\deeks\parkinsons-fog-research")
REPORTS = ROOT / "reports"
STAMP = "20261128"
HORIZONS = (1, 2, 3)
MODELS = ("LOGISTIC_REGRESSION", "HIST_GRADIENT_BOOSTING")
SEED = 20261128

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def features(raw):
    df = pd.read_csv(raw)
    sensor_cols = [c for c in df.columns if any(
        c.startswith(p) for p in ("ankleL_", "ankleR_", "back_", "wrist_")
    )]
    if len(sensor_cols) != 24:
        raise ValueError(f"Expected 24 IMU channels, got {len(sensor_cols)}")

    # Window features are calculated from the original source rows.
    X = df[sensor_cols].apply(pd.to_numeric, errors="coerce")
    return X, sensor_cols

def extract_window_features(source, manifest, sensor_cols):
    # Source row IDs are stable references into the untouched CSV.
    arr = source[sensor_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    out = []
    for r in manifest.itertuples(index=False):
        w = arr[int(r.source_start_row):int(r.source_end_row)+1]
        if len(w) == 0:
            raise ValueError("Empty source window")
        row = {}
        for j, name in enumerate(sensor_cols):
            v = w[:, j]
            valid = v[np.isfinite(v)]
            prefix = name
            row[prefix + "_missing"] = float(1 - len(valid) / len(v))
            if len(valid):
                row[prefix + "_mean"] = float(np.mean(valid))
                row[prefix + "_std"] = float(np.std(valid))
                row[prefix + "_rms"] = float(np.sqrt(np.mean(valid**2)))
                row[prefix + "_range"] = float(np.max(valid) - np.min(valid))
                row[prefix + "_median_abs_diff"] = (
                    float(np.median(np.abs(np.diff(valid)))) if len(valid) > 1 else 0.0
                )
            else:
                for stat in ("mean", "std", "rms", "range", "median_abs_diff"):
                    row[prefix + "_" + stat] = np.nan
        out.append(row)
    return pd.DataFrame(out)

def make_model(name):
    if name == "LOGISTIC_REGRESSION":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1500, class_weight="balanced",
                random_state=SEED, solver="liblinear"
            ))
        ])
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=SEED
        ))
    ])

def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i+1] if i < bins-1 else p <= edges[i+1])
        if mask.any():
            total += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(total)

def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None

def main():
    source_path = ROOT / "data/raw/fogstar/sensor_data.csv"
    source = pd.read_csv(source_path)
    sensor_cols = [c for c in source.columns if any(
        c.startswith(p) for p in ("ankleL_", "ankleR_", "back_", "wrist_")
    )]
    if len(sensor_cols) != 24:
        raise ValueError("Source schema mismatch")

    results = []
    all_predictions = []

    for h in HORIZONS:
        manifest_path = REPORTS / f"fogstar_h{h}s_loso_manifest_{STAMP}.csv"
        manifest = pd.read_csv(manifest_path)
        if manifest.empty:
            raise ValueError(f"Empty manifest H{h}")
        if not set(manifest.partition.unique()) == {"TRAIN", "TEST"}:
            raise ValueError("Unexpected partition values")

        X_all = extract_window_features(source, manifest, sensor_cols)
        y_all = manifest.label.astype(int).to_numpy()
        subjects = manifest.subjectID.to_numpy()
        folds = manifest.fold.to_numpy()
        partitions = manifest.partition.to_numpy()

        for model_name in MODELS:
            fold_predictions = []
            for fold in sorted(np.unique(folds)):
                tr = (folds == fold) & (partitions == "TRAIN")
                te = (folds == fold) & (partitions == "TEST")
                if not tr.any() or not te.any():
                    raise ValueError(f"Empty train/test fold H{h} fold{fold}")
                if len(np.unique(y_all[tr])) < 2:
                    raise ValueError(f"Training fold has one class H{h} fold{fold}")

                model = make_model(model_name)
                model.fit(X_all.loc[tr], y_all[tr])
                prob = model.predict_proba(X_all.loc[te])[:, 1]

                fold_predictions.append(pd.DataFrame({
                    "horizon_s": h,
                    "model": model_name,
                    "fold": fold,
                    "subjectID": subjects[te],
                    "label": y_all[te],
                    "probability": prob,
                    "anchor_timestamp": manifest.loc[te, "anchor_timestamp"].to_numpy(),
                    "sessionID": manifest.loc[te, "sessionID"].to_numpy(),
                    "taskID": manifest.loc[te, "taskID"].to_numpy()
                }))

            pred = pd.concat(fold_predictions, ignore_index=True)
            all_predictions.append(pred)
            y = pred.label.to_numpy()
            p = pred.probability.to_numpy()
            hard = (p >= 0.5).astype(int)

            results.append({
                "horizon_s": h,
                "model": model_name,
                "test_windows": int(len(y)),
                "positive_windows": int(y.sum()),
                "negative_windows": int((y == 0).sum()),
                "AUPRC": float(average_precision_score(y, p)),
                "AUROC": safe_auc(y, p),
                "precision_at_0.5": float(precision_score(y, hard, zero_division=0)),
                "recall_at_0.5": float(recall_score(y, hard, zero_division=0)),
                "F1_at_0.5": float(f1_score(y, hard, zero_division=0)),
                "Brier": float(brier_score_loss(y, p)),
                "ECE_10bin": ece(y, p),
                "subjects_tested": int(pred.subjectID.nunique()),
            })

    result_df = pd.DataFrame(results)
    pred_df = pd.concat(all_predictions, ignore_index=True)
    result_path = REPORTS / f"fogstar_cpu_loso_results_{STAMP}.csv"
    pred_path = REPORTS / f"fogstar_cpu_loso_predictions_{STAMP}.csv"
    json_path = REPORTS / f"fogstar_cpu_loso_summary_{STAMP}.json"
    result_df.to_csv(result_path, index=False)
    pred_df.to_csv(pred_path, index=False)

    summary = {
        "status": "COMPLETED",
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "models": list(MODELS),
        "horizons": list(HORIZONS),
        "validation": "22-fold subject-independent LOSO",
        "features": "24 IMU channels x mean/std/RMS/range/median absolute difference/missing fraction",
        "threshold": 0.5,
        "threshold_selection": "No tuning; fixed threshold",
        "test_subjects_used_for_fitting": False,
        "limitations": [
            "Overlapping 1-second-stride windows are correlated",
            "Window-level metrics are not event-level clinical performance",
            "No nested threshold optimisation or external validation",
            "No PPG modality in FoG-STAR",
            "No event-level false alarms/hour computed in this baseline"
        ],
        "results": results
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ledger = REPORTS / f"fogstar_cpu_loso_sha256_{STAMP}.txt"
    files = [source_path, Path(__file__)] + [
        REPORTS / f"fogstar_h{h}s_loso_manifest_{STAMP}.csv" for h in HORIZONS
    ] + [result_path, pred_path, json_path]
    ledger.write_text(
        "\n".join(f"{sha(f)}  {f}" for f in files) + "\n",
        encoding="utf-8"
    )

    print("CPU LOSO EXPERIMENT: COMPLETED")
    for r in results:
        print(
            f"H{r['horizon_s']} {r['model']}: "
            f"AUPRC={r['AUPRC']:.4f} AUROC={r['AUROC'] if r['AUROC'] is not None else 'NA'} "
            f"F1={r['F1_at_0.5']:.4f} BRIER={r['Brier']:.4f}"
        )
    print(f"TEST_PREDICTIONS={len(pred_df)} | SUBJECTS={pred_df.subjectID.nunique()}")
    print("REPORTS=CREATED | SHA256=RECORDED")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
