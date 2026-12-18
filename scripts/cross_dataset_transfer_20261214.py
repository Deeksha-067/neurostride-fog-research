"""Daphnet <-> FoG-STAR transfer on the sensors both have (exploratory).

Shared inputs: acceleration MAGNITUDE (orientation-free, in g) at the ankle (FoG-STAR: left ankle)
and lower trunk/back, resampled to 60 Hz. Features per 3 s window and sensor: mean, SD, range, RMS,
median absolute difference, and share of spectral power in 0.5-3, 3-8 and 8-20 Hz.
Candidate windows and labels are the existing manifests (their definitions differ in detail).
Within  = leave-one-subject-out on the same dataset. Transfer = fit on ALL of the other dataset.
Negatives are subsampled 3:1 for fitting. Metric: AUROC and AUPRC lift per test subject.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from run_fogstar_v4_fa_capped_20261212 import ROOT, R, make_model

OUT = R / "cross_dataset_transfer_20261214"


def feats(sig, hz):
    n = 180
    out = []
    for x in sig:
        t = np.arange(len(x)) / hz
        y = np.interp(np.linspace(0, t[-1], n), t, x)
        P = np.abs(np.fft.rfft(y - y.mean())) ** 2
        fr = np.fft.rfftfreq(n, t[-1] / (n - 1))
        tot = P[(fr >= .5) & (fr < 20)].sum() + 1e-12
        out += [y.mean(), y.std(), np.ptp(y), np.sqrt((y ** 2).mean()), np.median(np.abs(np.diff(y)))]
        out += [P[(fr >= a) & (fr < b)].sum() / tot for a, b in ((.5, 3), (3, 8), (8, 20))]
    return out


def daphnet(h):
    c = pd.read_csv(R / f"daphnet_h{h}s_continuous_candidates_20261129_095454.csv")
    raw, X = {}, []
    for r in c.itertuples():
        if r.recording not in raw:
            a = np.loadtxt(ROOT / f"data/raw/daphnet/dataset_fog_release/dataset/{r.recording}.txt")
            raw[r.recording] = [np.linalg.norm(a[:, i:i + 3], axis=1) / 1000.0 for i in (1, 7)]  # ankle, trunk
        X.append(feats([s[r.source_start_row:r.source_end_row + 1] for s in raw[r.recording]], 64.0))
    return c.subjectID.to_numpy(), c.label.to_numpy(int), np.array(X)


def fogstar(h, sig):
    c = pd.read_csv(R / f"fogstar_h{h}s_continuous_candidates_20261128.csv")
    X = []
    for r in c.itertuples():
        w = [s[r.source_start_row:r.source_end_row + 1] for s in sig]
        w = [pd.Series(x).interpolate(limit_direction="both").fillna(1.0).to_numpy() for x in w]
        X.append(feats(w, 60.0))
    return c.subjectID.to_numpy(), c.label.to_numpy(int), np.array(X)


def fit(name, X, y, rng):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.concatenate([pos, rng.choice(neg, min(len(neg), 3 * len(pos)), replace=False)])
    return make_model(name).fit(X[idx], y[idx])


def main():
    if Path(f"{OUT}.md").exists():
        raise SystemExit("Refusing to overwrite")
    src = pd.read_csv(ROOT / "data/raw/fogstar/sensor_data.csv")
    sig = [np.linalg.norm(src[[f"{s}_acc_{a}" for a in "xyz"]].to_numpy(float), axis=1) for s in ("ankleL", "back")]
    rng = np.random.default_rng(20261214)
    rows = []
    for h in (1, 2, 3):
        data = {"Daphnet": daphnet(h), "FoG-STAR": fogstar(h, sig)}
        med = {k: np.median(v[2][:, [0, 8]], 0) for k, v in data.items()}
        print(h, "median magnitude (g) ankle, trunk:", {k: v.round(2).tolist() for k, v in med.items()}, flush=True)
        for test, (subj, y, X) in data.items():
            other = next(k for k in data if k != test)
            for name in ("LR", "HGB"):
                full = fit(name, data[other][2], data[other][1], rng)
                for s in pd.unique(subj):
                    m = subj == s
                    if not y[m].any():
                        continue
                    within = fit(name, X[~m], y[~m], rng)
                    for kind, model in (("within", within), ("transfer", full)):
                        p = model.predict_proba(X[m])[:, 1]
                        rows.append(dict(horizon_s=h, tested_on=test, model=name, training=kind, subject=s,
                                         auroc=roc_auc_score(y[m], p),
                                         lift=average_precision_score(y[m], p) / y[m].mean()))
    E = pd.DataFrame(rows)
    E.to_csv(f"{OUT}_by_subject.csv", index=False)
    T = E.groupby(["horizon_s", "tested_on", "model", "training"])[["auroc", "lift"]].mean().round(3).reset_index()
    Path(f"{OUT}.md").write_text(
        f"# Cross-dataset transfer (ankle + trunk acceleration magnitude)\nScript `scripts/{Path(__file__).name}`.\n\n" +
        "\n".join(["| " + " | ".join(T.columns) + " |", "|" + "---|" * len(T.columns)] +
                  ["| " + " | ".join(str(v) for v in r) + " |" for r in T.itertuples(index=False)]) +
        "\n\nMeans over test subjects with positives. AUROC 0.5 and lift 1 are chance.\n", encoding="utf-8")
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
