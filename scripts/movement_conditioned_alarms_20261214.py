"""Movement-conditioned causal alarm scores, one event definition for both datasets (exploratory).
(A first version used percentiles; they tied at the maximum too often to meet any alarm limit and
were replaced by z-scores after seeing that.)

Per window, using ONLY that participant's earlier windows and no labels:
  raw          model probability (mean over models), unchanged
  self         robust z-score of the log-odds against all of the participant's earlier windows
  conditioned  the same, against the K earlier windows closest in movement intensity
  movement     movement intensity itself (no model) - the baseline any method must beat
"self" and "conditioned" raise no alarm during the first WARMUP windows; events there count as missed.
Events and matching are identical for both datasets: an alarm episode (gaps <= 3 s merged) must
START in [onset - H, onset]; one-to-one. Curves sweep one global threshold, so operating points are
chosen with test data for every method alike: a comparison of scores, not a deployable result.
Summary: sensitivity at 5, 10 and 30 false alarms per hour; paired bootstrap over participants.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from daphnet_missed_event_analysis_20261212 import ROOT, S, R, RAW, raw_events

OUT = R / "movement_conditioned_alarms_20261214"
K, WARMUP, B, RATES, SEED = 60, 60, 4000, (5, 10, 30), 20261214
METHODS = ("raw", "self", "conditioned", "movement")


def add_scores(g):
    """g: one participant's windows in time order."""
    p, m = g.p.to_numpy(), g.move.to_numpy()
    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def z(v, ref):   # robust z-score against the reference windows
        med = np.median(ref)
        return (v - med) / (1.4826 * np.median(np.abs(ref - med)) + 1e-3)
    s, c = np.full(len(g), -1e9), np.full(len(g), -1e9)
    for i in range(WARMUP, len(g)):
        s[i] = z(x[i], x[:i])
        c[i] = z(x[i], x[:i][np.argsort(np.abs(m[:i] - m[i]))[:K]])
    out = g.copy(); out["raw"], out["self"], out["conditioned"], out["movement"] = p, s, c, m; return out


def count(groups, method, thr):
    """per participant: detections, false alarms"""
    out = {}
    for subj, t, scores, onsets, h_s in groups:
        idx = np.flatnonzero(scores[method] >= thr)
        det = fa = 0
        if len(idx):
            starts = t[idx][np.r_[True, np.diff(t[idx]) > 3.0]]
            used = np.zeros(len(starts), bool)
            for o in onsets:
                cand = np.flatnonzero(~used & (starts >= o - h_s) & (starts <= o))
                if len(cand):
                    used[cand[-1]] = True; det += 1
            fa = int((~used).sum())
        a, b = out.get(subj, (0, 0))
        out[subj] = (a + det, b + fa)
    return out


def load():
    d = pd.read_csv(S / "outer_test_predictions.csv")
    d = d.groupby(["horizon_s", "candidate_id", "recording", "subjectID"], sort=False).agg(
        p=("calibrated_probability", "mean"), t=("anchor_timestamp_ms", "first")).reset_index()
    d["t"] /= 1000.0
    raw = {r: np.loadtxt(RAW / f"{r}.txt") for r in d.recording.unique()}
    move = {}
    for h in (1, 2, 3):
        c = pd.read_csv(R / f"daphnet_h{h}s_continuous_candidates_20261129_095454.csv")
        for r in c.itertuples():
            w = raw[r.recording][int(r.source_start_row):int(r.source_end_row) + 1, 1:10]
            move[r.candidate_id] = np.mean([np.linalg.norm(w[:, i:i + 3], axis=1).std() for i in (0, 3, 6)])
    d["move"] = d.candidate_id.map(move)
    d["rec"] = d.recording
    events = {r: np.array([e["onset_ms"] / 1000.0 for e in raw_events(r)]) for r in raw}

    f = pd.read_csv(ROOT / "outputs/fogstar_v4_fa_capped_20261212T181340/outer_predictions.csv")
    f = f.groupby(["horizon_s", "key", "subjectID", "sessionID", "taskID"], sort=False).agg(
        p=("probability", "mean"), t=("anchor_timestamp", "first"), label=("label", "first"),
        onset=("future_fog_onset_timestamp", "first")).reset_index()
    src = pd.read_csv(ROOT / "data/raw/fogstar/sensor_data.csv")
    acc = [np.linalg.norm(src[[f"{s}_acc_{a}" for a in "xyz"]].to_numpy(float), axis=1)
           for s in ("ankleL", "ankleR", "back", "wrist")]

    def intensity(key):
        a, b = map(int, key.split(":"))
        return np.mean([np.nanstd(x[a:b + 1]) for x in acc if np.isfinite(x[a:b + 1]).any()])
    f["move"] = f.key.map(intensity)
    f["rec"] = f.subjectID.astype(str) + "-" + f.sessionID.astype(str) + "-" + f.taskID.astype(str)
    fev = {r: np.unique(g.loc[g.label == 1, "onset"].dropna().to_numpy()) for r, g in f.groupby("rec")}
    # recording order for "earlier": Daphnet recording name; FoG-STAR session then task
    return {"Daphnet": (d, events, ["recording", "t"]), "FoG-STAR": (f, fev, ["sessionID", "taskID", "t"])}


def main():
    if Path(f"{OUT}.md").exists():
        raise SystemExit("Refusing to overwrite")
    rng = np.random.default_rng(SEED)
    rows, diffs = [], []
    for name, (d, events, order) in load().items():
        for h, dh in d.groupby("horizon_s"):
            groups, hours, n_events = [], {}, {}
            for subj, g in dh.groupby("subjectID"):
                g = add_scores(g.sort_values(order))
                hours[subj] = len(g) / 3600.0
                for rec, q in g.groupby("rec", sort=False):
                    t = q.t.to_numpy()
                    ev = events.get(rec, np.array([]))
                    ev = np.array([o for o in ev if np.any((t <= o) & (t >= o - h))])
                    n_events[subj] = n_events.get(subj, 0) + len(ev)
                    groups.append((subj, t, {m: q[m].to_numpy() for m in METHODS}, ev, float(h)))
            subs = sorted(hours)
            E = np.array([n_events.get(s, 0) for s in subs]); H = np.array([hours[s] for s in subs])
            curves = {}
            for m in METHODS:
                allv = np.concatenate([g[2][m] for g in groups])
                allv = allv[allv > -1e8]
                grid = np.unique(np.quantile(allv, 1 - np.logspace(-4, 0, 160)))
                per = [count(groups, m, th) for th in grid]
                det = np.array([[c[s][0] for s in subs] for c in per])
                fa = np.array([[c[s][1] for s in subs] for c in per])
                curves[m] = (det, fa)

            def sens(m, idx, rate):
                det, fa = curves[m]
                ok = fa[:, idx].sum(1) / H[idx].sum() <= rate
                return det[ok][:, idx].sum(1).max() / E[idx].sum() if ok.any() else 0.0
            everyone = np.arange(len(subs))
            for rate in RATES:
                point = {m: sens(m, everyone, rate) for m in METHODS}
                rows.append(dict(dataset=name, horizon_s=h, fa_per_h=rate, events=int(E.sum()),
                                 **{m: round(v, 3) for m, v in point.items()}))
                boot = [rng.integers(0, len(subs), len(subs)) for _ in range(B)]
                boot = [b for b in boot if E[b].sum()]
                for other in ("raw", "self", "movement"):
                    x = np.array([sens("conditioned", b, rate) - sens(other, b, rate) for b in boot])
                    diffs.append(dict(dataset=name, horizon_s=h, fa_per_h=rate, comparison=f"conditioned - {other}",
                                      diff=round(point["conditioned"] - point[other], 3),
                                      ci_low=round(np.quantile(x, .025), 3), ci_high=round(np.quantile(x, .975), 3)))
            print(name, h, "done", flush=True)
    T, D = pd.DataFrame(rows), pd.DataFrame(diffs)
    T.to_csv(f"{OUT}.csv", index=False); D.to_csv(f"{OUT}_differences.csv", index=False)

    def md(x):
        return "\n".join(["| " + " | ".join(map(str, x.columns)) + " |", "|" + "---|" * len(x.columns)] +
                         ["| " + " | ".join(str(v) for v in r) + " |" for r in x.itertuples(index=False)])
    Path(f"{OUT}.md").write_text(
        f"# Movement-conditioned alarm scores\nScript `scripts/{Path(__file__).name}` (method in docstring). K={K}, warm-up={WARMUP}.\n\n"
        f"## Event sensitivity at fixed false-alarm rates\n{md(T)}\n\n## Paired differences (95% participant bootstrap)\n{md(D)}\n",
        encoding="utf-8")
    print(T.to_string(index=False))
    sig = D[(D.ci_low > 0) | (D.ci_high < 0)]
    print(len(D), "differences; intervals excluding zero:"); print(sig.to_string(index=False))


if __name__ == "__main__":
    main()
