"""Does a richer gait representation predict FoG onset better than the current models?

FIXED BEFORE RUNNING
  New inputs per sensor (accelerometer magnitude; also gyroscope magnitude on FoG-STAR), 3 s window:
    mean, SD, RMS of jerk, power in 0.5-3 and 3-8 Hz, freeze index (3-8 / 0.5-3), dominant
    frequency, spectral entropy, and the change (second half minus first half) of SD, freeze index
    and jerk; plus correlation between sensor magnitudes.
  Models: LR, HGB, RF (v4 settings), probabilities averaged. Same folds, windows, 3:1 sampling.
  Baseline: FoG-STAR = v4 LR+HGB+RF ensemble; Daphnet = frozen 7-model ensemble.
  PRIMARY: mean per-participant AUPRC difference (new - baseline), paired bootstrap, 6 cells.
  Secondary: per-participant AUROC; event sensitivity at 5, 10, 30 false alarms/hour (one threshold
  swept on test data for both methods alike: comparison only).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from run_fogstar_v4_fa_capped_20261212 import ROOT, R, make_model
from daphnet_missed_event_analysis_20261212 import S, RAW, raw_events

OUT = R / "richer_features_20261214"
SEED, B = 20261214, 4000


def one(x, hz):
    def base(v):
        P = np.abs(np.fft.rfft((v - v.mean()) * np.hanning(len(v)), 256)) ** 2
        f = np.fft.rfftfreq(256, 1 / hz)
        lo, hi = P[(f >= .5) & (f < 3)].sum(), P[(f >= 3) & (f < 8)].sum()
        band = P[(f >= .5) & (f < 20)]
        q = band / (band.sum() + 1e-12)
        jerk = np.sqrt(np.mean((np.diff(v) * hz) ** 2))
        return (lo, hi, np.log((hi + 1e-9) / (lo + 1e-9)), f[(f >= .5) & (f < 20)][band.argmax()],
                -(q * np.log(q + 1e-12)).sum(), jerk, v.std())
    lo, hi, fi, dom, ent, jerk, sd = base(x)
    a, b = base(x[:len(x) // 2]), base(x[len(x) // 2:])
    return [x.mean(), sd, jerk, np.log(lo + 1e-9), np.log(hi + 1e-9), fi, dom, ent,
            b[6] - a[6], b[2] - a[2], b[5] - a[5]]


def extract(signals, a, b, hz):
    out, w = [], []
    for s in signals:
        v = s[a:b + 1]
        ok = np.isfinite(v)
        v = np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok]) if ok.sum() > 1 else np.zeros(len(v))
        out += one(v, hz) if ok.sum() > 1 else [np.nan] * 11
        w.append(v)
    for i in range(len(w)):
        for j in range(i + 1, len(w)):
            out.append(np.corrcoef(w[i], w[j])[0, 1] if w[i].std() > 0 and w[j].std() > 0 else 0.0)
    return out


def datasets():
    base = pd.read_csv(S / "outer_test_predictions.csv").groupby(["horizon_s", "candidate_id"], sort=False).agg(
        p=("calibrated_probability", "mean")).p
    raw = {}
    for h in (1, 2, 3):
        c = pd.read_csv(R / f"daphnet_h{h}s_continuous_candidates_20261129_095454.csv")
        X = []
        for r in c.itertuples():
            if r.recording not in raw:
                a = np.loadtxt(RAW / f"{r.recording}.txt")
                raw[r.recording] = [np.linalg.norm(a[:, i:i + 3], axis=1) / 1000 for i in (1, 4, 7)]
            X.append(extract(raw[r.recording], r.source_start_row, r.source_end_row, 64.0))
        c["old"] = base.loc[h].loc[c.candidate_id].to_numpy()
        c["t"] = c.anchor_timestamp_ms / 1000
        c["rec"] = c.recording
        ev = {k: np.array([e["onset_ms"] / 1000 for e in raw_events(k)]) for k in c.rec.unique()}
        yield "Daphnet", h, c, np.array(X), ev
    src = pd.read_csv(ROOT / "data/raw/fogstar/sensor_data.csv")
    sig = [np.linalg.norm(src[[f"{s}_{k}_{a}" for a in "xyz"]].to_numpy(float), axis=1)
           for s in ("ankleL", "ankleR", "back", "wrist") for k in ("acc", "gyro")]
    old = pd.read_csv(ROOT / "outputs/fogstar_v4_fa_capped_20261212T181340/outer_predictions.csv")
    old = old.groupby(["horizon_s", "key"]).probability.mean()
    for h in (1, 2, 3):
        c = pd.read_csv(R / f"fogstar_h{h}s_continuous_candidates_20261128.csv")
        X = [extract(sig, r.source_start_row, r.source_end_row, 60.0) for r in c.itertuples()]
        c["old"] = old.loc[h].loc[c.source_start_row.astype(str) + ":" + c.source_end_row.astype(str)].to_numpy()
        c["t"] = c.anchor_timestamp
        c["rec"] = c.subjectID.astype(str) + "-" + c.sessionID.astype(str) + "-" + c.taskID.astype(str)
        ev = {k: np.unique(g.loc[g.label == 1, "future_fog_onset_timestamp"].dropna().to_numpy())
              for k, g in c.groupby("rec")}
        yield "FoG-STAR", h, c, np.array(X), ev


def curve(c, score, events, h):
    subs = sorted(c.subjectID.unique())
    det, fa, E = [], [], np.zeros(len(subs))
    groups = []
    for rec, g in c.groupby("rec"):
        g = g.sort_values("t")
        t = g.t.to_numpy()
        ev = np.array([o for o in events.get(rec, []) if np.any((t <= o) & (t >= o - h))])
        i = subs.index(g.subjectID.iloc[0])
        E[i] += len(ev)
        groups.append((i, t, g[score].to_numpy(), ev))
    for thr in np.unique(np.quantile(c[score], 1 - np.logspace(-4, 0, 160))):
        d_, f_ = np.zeros(len(subs)), np.zeros(len(subs))
        for i, t, s, ev in groups:
            idx = np.flatnonzero(s >= thr)
            if not len(idx):
                continue
            starts = t[idx][np.r_[True, np.diff(t[idx]) > 3.0]]
            used = np.zeros(len(starts), bool)
            for o in ev:
                k = np.flatnonzero(~used & (starts >= o - h) & (starts <= o))
                if len(k):
                    used[k[-1]] = True; d_[i] += 1
            f_[i] += (~used).sum()
        det.append(d_); fa.append(f_)
    hours = len(c) / 3600
    det, fa = np.array(det), np.array(fa)
    return {rate: (det[fa.sum(1) / hours <= rate].sum(1).max(initial=0) / E.sum()) for rate in (5, 10, 30)}


def main():
    if Path(f"{OUT}.md").exists():
        raise SystemExit("Refusing to overwrite")
    rng = np.random.default_rng(SEED)
    W, Ev, P = [], [], []
    for name, h, c, X, events in datasets():
        y, subj = c.label.to_numpy(int), c.subjectID.to_numpy()
        new = np.zeros(len(c))
        for s in pd.unique(subj):
            te = subj == s
            pos, neg = np.flatnonzero(~te & (y == 1)), np.flatnonzero(~te & (y == 0))
            idx = np.concatenate([pos, rng.choice(neg, min(len(neg), 3 * len(pos)), replace=False)])
            new[te] = np.mean([make_model(m).fit(X[idx], y[idx]).predict_proba(X[te])[:, 1]
                               for m in ("LR", "HGB", "RF")], axis=0)
        c["new"] = new
        per = []
        for s, g in c.groupby("subjectID"):
            if 0 < g.label.sum() < len(g):
                per.append([average_precision_score(g.label, g.old), average_precision_score(g.label, g.new),
                            roc_auc_score(g.label, g.old), roc_auc_score(g.label, g.new)])
        per = np.array(per)
        boot = rng.integers(0, len(per), (B, len(per)))
        d_ap, d_au = (per[:, 1] - per[:, 0])[boot].mean(1), (per[:, 3] - per[:, 2])[boot].mean(1)
        W.append(dict(dataset=name, horizon_s=h, subjects=len(per), auprc_old=per[:, 0].mean(),
                      auprc_new=per[:, 1].mean(), auprc_ci_low=np.quantile(d_ap, .025),
                      auprc_ci_high=np.quantile(d_ap, .975), auroc_old=per[:, 2].mean(),
                      auroc_new=per[:, 3].mean(), auroc_ci_low=np.quantile(d_au, .025),
                      auroc_ci_high=np.quantile(d_au, .975)))
        a, b = curve(c, "old", events, h), curve(c, "new", events, h)
        for rate in a:
            Ev.append(dict(dataset=name, horizon_s=h, fa_per_h=rate, old=a[rate], new=b[rate]))
        keep = c[["subjectID", "rec", "t", "label", "old", "new"]].assign(dataset=name, horizon_s=h)
        P.append(keep)
        print(name, h, {k: round(float(v), 3) for k, v in W[-1].items() if k.startswith("au")}, flush=True)
    W, Ev = pd.DataFrame(W).round(3), pd.DataFrame(Ev).round(3)
    pd.concat(P).to_csv(f"{OUT}_predictions.csv", index=False)

    def md(x):
        return "\n".join(["| " + " | ".join(map(str, x.columns)) + " |", "|" + "---|" * len(x.columns)] +
                         ["| " + " | ".join(str(v) for v in r) + " |" for r in x.itertuples(index=False)])
    Path(f"{OUT}.md").write_text(
        f"# Richer gait features vs current models\nScript `scripts/{Path(__file__).name}` (plan fixed in docstring).\n\n"
        f"## Window level (per participant; intervals are for new - old)\n{md(W)}\n\n## Event sensitivity\n{md(Ev)}\n",
        encoding="utf-8")
    print(W.to_string(index=False)); print(Ev.to_string(index=False))


if __name__ == "__main__":
    main()
