"""Does a longer look-back, or context (standing-then-walking, turning), improve FoG onset prediction?

FIXED BEFORE RUNNING
  Arms (all LR+HGB+RF averaged, same folds, windows, 3:1 sampling, one seed as in richer_features):
    old     existing models (Daphnet frozen 7-model ensemble; FoG-STAR v4 LR+HGB+RF)
    short   3 s richer features (the earlier "new" arm, read from richer_features_20261214_predictions.csv)
    hist    short + five 3 s blocks BEFORE the window (SD, jerk, freeze index per block, plus slopes)
    context hist + movement context: share of the last 18 s moving, seconds since last stationary
            second, count of stationary seconds; FoG-STAR only: back gyroscope mean, max, peak ratio
  PRIMARY: per-participant AUPRC, context minus old, and hist minus old, paired bootstrap over
           participants, 6 cells. "Improved" only if an interval is above zero.
  Secondary: hist - short, context - hist (what each addition adds); AUROC; event sensitivity at
           5, 10, 30 false alarms per hour (threshold swept on test data for all arms alike: comparison only).
  Stationary second: SD of trunk/back acceleration magnitude < 0.02 g. History is cut at the start of
  the recording (missing blocks are left empty and imputed from training data).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from run_fogstar_v4_fa_capped_20261212 import ROOT, R, make_model
from daphnet_missed_event_analysis_20261212 import RAW
from richer_features_model_20261214 import datasets, curve

OUT = R / "long_history_context_20261214"
SEED, B, STILL = 20261214, 4000, 0.02


def block(x, hz):
    P = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), 256)) ** 2
    f = np.fft.rfftfreq(256, 1 / hz)
    lo, hi = P[(f >= .5) & (f < 3)].sum(), P[(f >= 3) & (f < 8)].sum()
    return [x.std(), np.sqrt(np.mean((np.diff(x) * hz) ** 2)), np.log((hi + 1e-9) / (lo + 1e-9))]


def history(sigs, a, g0, hz):
    n, out = int(3 * hz), []
    for s in sigs:
        blocks = np.array([block(s[a - k * n:a - (k - 1) * n], hz) if a - k * n >= g0 else [np.nan] * 3
                           for k in range(1, 6)])
        out += blocks.ravel().tolist()
        ok = ~np.isnan(blocks[:, 0])
        for j in range(3):
            v = blocks[ok, j][::-1]
            out.append(np.polyfit(np.arange(len(v)), v, 1)[0] if len(v) >= 3 else np.nan)
    return out


def context(trunk, gyro, a, b, g0, hz):
    s0 = max(g0, a - int(15 * hz))
    n = int(hz)
    bins = [trunk[i:i + n].std() for i in range(b + 1 - n * ((b + 1 - s0) // n), b + 1, n)]
    moving = np.array(bins) >= STILL
    run = 0
    for m in moving[::-1]:
        if not m:
            break
        run += 1
    out = [moving[-3:].mean(), moving.mean(), run, int((~moving).sum())]
    if gyro is not None:
        g = gyro[max(g0, a - int(15 * hz)):b + 1]
        out += [gyro[a:b + 1].mean(), g.max(), g.max() / (g.mean() + 1e-6)]
    return out


def long_features(name, c):
    H, C = [], []
    if name == "Daphnet":
        raw = {}
        for r in c.recording.unique():
            a = np.loadtxt(RAW / f"{r}.txt")
            raw[r] = [np.linalg.norm(a[:, i:i + 3], axis=1) / 1000 for i in (1, 4, 7)]
        for r in c.itertuples():
            s = raw[r.recording]
            H.append(history(s, int(r.source_start_row), 0, 64.0))
            C.append(context(s[2], None, int(r.source_start_row), int(r.source_end_row), 0, 64.0))
    else:
        src = pd.read_csv(ROOT / "data/raw/fogstar/sensor_data.csv")
        sig = [np.linalg.norm(src[[f"{s}_{k}_{a}" for a in "xyz"]].to_numpy(float), axis=1)
               for s in ("ankleL", "ankleR", "back", "wrist") for k in ("acc", "gyro")]
        sig = [pd.Series(x).interpolate(limit_direction="both").fillna(0).to_numpy() for x in sig]
        first = src.groupby(["subjectID", "sessionID", "taskID"]).apply(lambda g: g.index.min()).to_dict()
        for r in c.itertuples():
            g0 = first[(r.subjectID, r.sessionID, r.taskID)]
            a, b = int(r.source_start_row), int(r.source_end_row)
            H.append(history(sig, a, g0, 60.0))
            C.append(context(sig[4], sig[5], a, b, g0, 60.0))
    return np.array(H, float), np.array(C, float)


def main():
    if Path(f"{OUT}.md").exists():
        raise SystemExit("Refusing to overwrite")
    short = pd.read_csv(R / "richer_features_20261214_predictions.csv")
    rng = np.random.default_rng(SEED)
    W, Ev, P = [], [], []
    for name, h, c, X, events in datasets():
        s = short[(short.dataset == name) & (short.horizon_s == h)]
        assert len(s) == len(c) and (s.label.to_numpy() == c.label.to_numpy()).all() \
            and np.allclose(s.t.to_numpy(), c.t.to_numpy()), "short-arm rows do not line up"
        c["short"] = s.new.to_numpy()
        Hh, Cc = long_features(name, c)
        arms = {"hist": np.hstack([X, Hh]), "context": np.hstack([X, Hh, Cc])}
        y, subj = c.label.to_numpy(int), c.subjectID.to_numpy()
        for arm in arms:
            c[arm] = 0.0
        for sub in pd.unique(subj):
            te = subj == sub
            pos, neg = np.flatnonzero(~te & (y == 1)), np.flatnonzero(~te & (y == 0))
            idx = np.concatenate([pos, rng.choice(neg, min(len(neg), 3 * len(pos)), replace=False)])
            for arm, M in arms.items():
                c.loc[te, arm] = np.mean([make_model(m).fit(M[idx], y[idx]).predict_proba(M[te])[:, 1]
                                          for m in ("LR", "HGB", "RF")], axis=0)
        names = ["old", "short", "hist", "context"]
        per = []
        for sub, g in c.groupby("subjectID"):
            if 0 < g.label.sum() < len(g):
                per.append([f(g.label, g[n]) for f in (average_precision_score, roc_auc_score) for n in names])
        per = np.array(per)
        boot = rng.integers(0, len(per), (B, len(per)))

        def ci(v):
            lo, hi = np.quantile(v[boot].mean(1), [.025, .975])
            return f"{v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        ap = {n: per[:, i] for i, n in enumerate(names)}
        au = {n: per[:, 4 + i] for i, n in enumerate(names)}
        W.append({"dataset": name, "H": h, "subjects": len(per),
                  **{f"AUPRC {n}": round(ap[n].mean(), 3) for n in names},
                  "hist-old": ci(ap["hist"] - ap["old"]), "context-old": ci(ap["context"] - ap["old"]),
                  "hist-short": ci(ap["hist"] - ap["short"]), "context-hist": ci(ap["context"] - ap["hist"]),
                  "AUROC old": round(au["old"].mean(), 3), "AUROC context": round(au["context"].mean(), 3)})
        res = {n: curve(c, n, events, h) for n in names}
        for rate in (5, 10, 30):
            Ev.append({"dataset": name, "H": h, "fa_per_h": rate, **{n: round(res[n][rate], 3) for n in names}})
        P.append(c[["subjectID", "rec", "t", "label", *names]].assign(dataset=name, horizon_s=h))
        print(name, h, W[-1], flush=True)
    pd.concat(P).to_csv(f"{OUT}_predictions.csv", index=False)
    W, Ev = pd.DataFrame(W), pd.DataFrame(Ev)

    def md(x):
        return "\n".join(["| " + " | ".join(map(str, x.columns)) + " |", "|" + "---|" * len(x.columns)] +
                         ["| " + " | ".join(str(v) for v in r) + " |" for r in x.itertuples(index=False)])
    Path(f"{OUT}.md").write_text(
        f"# Longer history and context\nScript `scripts/{Path(__file__).name}` (plan fixed in docstring).\n\n"
        f"## Per-participant AUPRC (differences with 95% intervals)\n{md(W)}\n\n## Event sensitivity\n{md(Ev)}\n",
        encoding="utf-8")
    print(md(W)); print(md(Ev))


if __name__ == "__main__":
    main()
