"""FoG-STAR: raw-signal corruption and a sensor-quality gate (subject-independent, exploratory).

Per LOSO fold (v4 manifests): LR and HGB are fitted on clean training windows (3:1 negatives); the
held-out subject's windows are corrupted in the RAW signal, one sensor at a time:
  dropout  all six channels missing          flatline  channels hold their first value
  noise    Gaussian, 1 x training SD         spikes    2% of samples shifted by 10 x training SD
Gate: a sensor is flagged in a window if >50% missing, or any channel is flat, or any channel's
median or maximum sample-to-sample change exceeds the 99.5th percentile (median) / 1.5 x the 99.9th
percentile (maximum) of TRAINING windows. Window: 0 flags good, 1 degraded, 2+ unsuitable.
Mitigation: features of flagged sensors are set to missing before prediction.
Metric: AUPRC of the LR+HGB mean probability, pooled over held-out subjects (uncalibrated).
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from run_fogstar_v4_fa_capped_20261212 import ROOT, R, SENSORS, make_model

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = R / "fogstar_quality_gate_robustness_20261214"
KINDS = ("dropout", "flatline", "noise", "spikes")


def features(W):
    miss = np.isnan(W).mean(1)
    mad = np.nanmedian(np.abs(np.diff(W, axis=1)), axis=1)
    return np.concatenate([miss, np.nanmean(W, 1), np.nanstd(W, 1), np.sqrt(np.nanmean(W ** 2, 1)),
                           np.nanmax(W, 1) - np.nanmin(W, 1), mad], axis=1)


def stats(W):
    a = np.abs(np.diff(W, axis=1))
    return np.nanmedian(a, 1), np.nanmax(a, 1)


def gate(W, med_lim, max_lim, groups):
    med, mx = stats(W)
    miss = np.isnan(W).mean(1)
    flat = (np.nanmax(W, 1) - np.nanmin(W, 1)) <= 1e-9
    bad = flat | (med > med_lim) | (mx > max_lim) | (miss > 0.5)
    return np.stack([bad[:, g].any(1) for g in groups], 1)


def corrupt(W, kind, g, sd, rng):
    X = W.copy()
    if kind == "dropout":
        X[:, :, g] = np.nan
    elif kind == "flatline":
        X[:, :, g] = X[:, :1, g]
    elif kind == "noise":
        X[:, :, g] += rng.normal(0, 1, X[:, :, g].shape) * sd[g]
    else:
        hit = rng.random(X[:, :, g].shape) < 0.02
        X[:, :, g] += hit * rng.choice([-10.0, 10.0], hit.shape) * sd[g]
    return X


def mask(F, flags, groups, ncol):
    F = F.copy()
    for i, g in enumerate(groups):
        cols = np.concatenate([np.asarray(g) + k * ncol for k in range(6)])
        rows = np.flatnonzero(flags[:, i])
        F[np.ix_(rows, cols[ncol * 0:])] = np.nan
        F[np.ix_(rows, np.asarray(g))] = 1.0      # missing fraction of a masked sensor
    return F


def main():
    if Path(f"{OUT}.md").exists():
        raise SystemExit("Refusing to overwrite")
    rng = np.random.default_rng(20261214)
    src = pd.read_csv(ROOT / "data/raw/fogstar/sensor_data.csv")
    cols = [c for c in src.columns if c.split("_")[0] in SENSORS]
    groups = [[i for i, c in enumerate(cols) if c.startswith(s + "_")] for s in SENSORS]
    arr = src[cols].to_numpy(float)
    preds, flags_log = [], []
    for h in (1, 2, 3):
        cand = pd.read_csv(R / f"fogstar_h{h}s_continuous_candidates_20261128.csv")
        man = pd.read_csv(R / f"fogstar_h{h}s_loso_manifest_20261128.csv")
        for d in (cand, man):
            d["key"] = d.source_start_row.astype(str) + ":" + d.source_end_row.astype(str)
        length = int((cand.source_end_row - cand.source_start_row).min()) + 1
        W = np.stack([arr[e - length + 1:e + 1] for e in cand.source_end_row])
        F = features(W)
        pos = pd.Series(np.arange(len(cand)), index=cand.key)
        for fold in sorted(man.fold.unique()):
            fm = man[man.fold == fold]
            tr = fm[(fm.partition == "TRAIN") & (fm.negative_sampled.astype(bool) | (fm.label == 1))]
            te = fm[fm.partition == "TEST"]
            itr, ite = pos[tr.key].to_numpy(), pos[te.key].to_numpy()
            assert not set(tr.subjectID) & set(te.subjectID)
            trall = np.flatnonzero(cand.subjectID.isin(tr.subjectID.unique()))
            sd = np.nanstd(W[trall].reshape(-1, W.shape[2]), 0)
            med, mx = stats(W[trall])
            med_lim, max_lim = np.nanpercentile(med, 99.5, 0), 1.5 * np.nanpercentile(mx, 99.9, 0)
            models = [make_model(n).fit(F[itr], tr.label.astype(int)) for n in ("LR", "HGB")]
            prob = lambda X: np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)

            def record(kind, sensor, W2, F2):
                fl = gate(W2, med_lim, max_lim, groups)
                gated = prob(mask(F2, fl, groups, W.shape[2]))
                preds.append(pd.DataFrame(dict(horizon_s=h, kind=kind, sensor=sensor, label=te.label.to_numpy(),
                                               ungated=prob(F2), gated=gated)))
                nb = fl.sum(1)
                flags_log.append(dict(horizon_s=h, kind=kind, sensor=sensor, windows=len(nb),
                                      corrupted_sensor_flagged=(fl[:, SENSORS.index(sensor)].sum() if sensor != "none" else 0),
                                      degraded=(nb == 1).sum(), unsuitable=(nb >= 2).sum()))

            record("clean", "none", W[ite], F[ite])
            for kind in KINDS:
                for s, g in zip(SENSORS, groups):
                    W2 = corrupt(W[ite], kind, g, sd, rng)
                    record(kind, s, W2, features(W2))
        print(f"H{h} done", flush=True)

    P, L = pd.concat(preds), pd.DataFrame(flags_log)
    rows = []
    for (h, kind, s), g in P.groupby(["horizon_s", "kind", "sensor"]):
        rows.append(dict(horizon_s=h, kind=kind, sensor=s, ungated=average_precision_score(g.label, g.ungated),
                         gated=average_precision_score(g.label, g.gated), prevalence=g.label.mean()))
    A = pd.DataFrame(rows)
    A.to_csv(f"{OUT}_by_sensor.csv", index=False)
    T = A.groupby(["horizon_s", "kind"])[["ungated", "gated", "prevalence"]].mean().round(3).reset_index()
    G = L.groupby(["kind"])[["windows", "corrupted_sensor_flagged", "degraded", "unsuitable"]].sum().reset_index()
    for c in ("corrupted_sensor_flagged", "degraded", "unsuitable"):
        G[c] = (G[c] / G.windows).round(3)

    def md(x):
        return "\n".join(["| " + " | ".join(map(str, x.columns)) + " |", "|" + "---|" * len(x.columns)] +
                         ["| " + " | ".join(str(v) for v in r) + " |" for r in x.itertuples(index=False)])
    Path(f"{OUT}.md").write_text(
        f"# FoG-STAR: sensor corruption and quality gate\nScript `scripts/{Path(__file__).name}` (method in docstring).\n\n"
        f"## Gate flags (share of windows)\n{md(G)}\n\n## AUPRC, mean over the corrupted sensor\n{md(T)}\n", encoding="utf-8")
    print(G.to_string(index=False)); print(T.to_string(index=False))


if __name__ == "__main__":
    main()
