"""FoG-STAR v4: (A) detections vs chance, (B) pre-event rise after matching movement intensity.

Read-only on the v4 run and raw data.
A) Null = each recording's alarm mask circularly shifted by a random offset (keeps the number and
   length of alarm episodes). Detections counted with v4's own EventIndex; observed counts are
   asserted equal to fold_policy_metrics.csv. p = (1 + #{null >= observed}) / (1 + N).
B) Movement intensity of an anchor = std of acceleration magnitude over its observation window,
   mean of 4 sensors. Event block = anchors with onset in (anchor, anchor+H]; background = H
   consecutive anchors with no onset in reach. Percentile of the event's max probability among the
   same subject's background blocks: all (plain) or the K closest in intensity (matched).
   movement_only = percentile of the event's intensity itself. CI = bootstrap over subjects.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from run_fogstar_v4_fa_capped_20261212 import ROOT, R, SENSORS, MERGE_S, EventIndex

RUN = ROOT / "outputs" / "fogstar_v4_fa_capped_20261212T181340"
OUT = R / "fogstar_v4_checks_20261212"
N, B, K, SEED = 5000, 5000, 30, 20261212
GRP = ["subjectID", "sessionID", "taskID"]


def md(x):
    return "\n".join(["| " + " | ".join(x.columns) + " |", "|" + "---|" * len(x.columns)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in x.itertuples(index=False)])


def pct(ref, x):
    return float(((ref < x).sum() + 0.5 * (ref == x).sum()) / len(ref))


def detections(t, mask, ev, h):
    idx = np.flatnonzero(mask)
    if not len(idx) or not len(ev):
        return 0
    free, det = set(ev.tolist()), 0
    for ep in np.split(idx, np.flatnonzero(np.diff(t[idx]) > MERGE_S) + 1):
        hit = [e for e in free if np.any((t[ep] < e) & (e <= t[ep] + h))]
        if hit:
            free.remove(min(hit)); det += 1
    return det


def main():
    if Path(f"{OUT}.md").exists():
        raise SystemExit("Refusing to overwrite")
    rng = np.random.default_rng(SEED)
    P = pd.read_csv(RUN / "outer_predictions.csv")
    F = pd.read_csv(RUN / "fold_policy_metrics.csv")

    chance = []
    for (h, model, policy), cell in F[F.policy.isin(["F1MAX", "FA1.0"])].groupby(["horizon_s", "model", "policy"]):
        preds = P[(P.horizon_s == h) & (P.model == model)]
        sims, observed = np.zeros(N, int), 0
        for r in cell.itertuples():
            test = preds[preds.heldout_subject == r.heldout_subject] if "heldout_subject" in preds else \
                preds[preds.subjectID == r.heldout_subject]
            ix = EventIndex(test, h)
            assert ix.score(r.threshold)[0] == r.detected, "observed detections not reproduced"
            observed += r.detected
            for t, p, ev in ix.groups:
                mask = p >= r.threshold
                if not mask.any() or not len(ev):
                    continue
                by_shift = np.array([detections(t, np.roll(mask, s), ev, h) for s in range(len(t))])
                sims += by_shift[rng.integers(0, len(t), N)]
        chance.append(dict(horizon_s=h, model=model, policy=policy, observed=observed,
                           chance_mean=round(sims.mean(), 2), chance_q95=np.quantile(sims, .95),
                           p_value=round((1 + (sims >= observed).sum()) / (1 + N), 4)))
    C = pd.DataFrame(chance)
    C.to_csv(f"{OUT}_chance.csv", index=False)

    src = pd.read_csv(ROOT / "data/raw/fogstar/sensor_data.csv")
    acc = [np.linalg.norm(src[[f"{s}_acc_{a}" for a in "xyz"]].to_numpy(float), axis=1) for s in SENSORS]
    cache = {}

    def intensity(key):
        if key not in cache:
            a, b = map(int, key.split(":"))
            v = [np.nanstd(x[a:b + 1]) for x in acc if np.isfinite(x[a:b + 1]).any()]
            cache[key] = float(np.mean(v))
        return cache[key]

    P["move"] = P.key.map(intensity)
    assert P["move"].notna().all()
    rows = []
    for (h, model, subj), g in P.groupby(["horizon_s", "model", "subjectID"]):
        bs, bm, events = [], [], []
        for _, q in g.groupby(GRP):
            q = q.sort_values("anchor_timestamp")
            t, s, m = (q[c].to_numpy(float) for c in ("anchor_timestamp", "probability", "move"))
            on = np.unique(q.loc[q.label == 1, "future_fog_onset_timestamp"].dropna().to_numpy(float))
            for o in on:
                k = (t < o) & (o <= t + h)
                events.append((s[k].max(), m[k].mean()))
            for i in range(len(t) - h + 1):
                a, z = t[i], t[i + h - 1]
                if z - a <= h - 1 + 0.5 and not np.any((on > a) & (on <= z + h)):
                    bs.append(s[i:i + h].max()); bm.append(m[i:i + h].mean())
        bs, bm = np.array(bs), np.array(bm)
        if not len(bs):
            continue
        for s, m in events:
            near = np.argsort(np.abs(bm - m))[:K]
            rows.append((h, model, subj, pct(bs, s), pct(bs[near], s), pct(bm, m), len(bs)))
    E = pd.DataFrame(rows, columns=["horizon_s", "model", "subject", "plain", "matched", "movement", "n_background"])
    E.to_csv(f"{OUT}_movement_per_event.csv", index=False)
    out = []
    for (h, model), g in E.groupby(["horizon_s", "model"]):
        by = [x.matched.to_numpy() for _, x in g.groupby("subject")]
        boot = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(B)]
        out.append(dict(horizon_s=h, model=model, events=len(g), subjects=len(by), plain=round(g.plain.mean(), 3),
                        matched=round(g.matched.mean(), 3), ci_low=round(np.quantile(boot, .025), 3),
                        ci_high=round(np.quantile(boot, .975), 3), movement_only=round(g.movement.mean(), 3)))
    M = pd.DataFrame(out)
    M.to_csv(f"{OUT}_movement.csv", index=False)
    Path(f"{OUT}.md").write_text(
        f"# FoG-STAR v4: chance and movement checks\nScript `scripts/{Path(__file__).name}` (methods in docstring). "
        f"N={N}, K={K}.\n\n## A. Detections vs chance\n{md(C)}\n\n"
        f"## B. Pre-event percentile (0.5 = chance)\nMedian background blocks per subject: "
        f"{int(E.n_background.median())}.\n\n{md(M)}\n", encoding="utf-8")
    print(C.to_string(index=False)); print(M.to_string(index=False))
    print("median background blocks", E.n_background.median())


if __name__ == "__main__":
    main()
