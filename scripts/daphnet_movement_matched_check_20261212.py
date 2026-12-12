"""Does the pre-FoG score rise survive matching on movement intensity? (read-only, descriptive)

Movement intensity of an anchor = std of acceleration magnitude over its 3 s observation window,
averaged over ankle, thigh and trunk. Block = as in daphnet_missed_event_analysis: pre-event
anchors in [onset-H, onset]; background = H+1 consecutive anchors with no onset within H after.
  plain    = percentile of the event's max score among all background blocks of the same subject
  matched  = the same, among only the K background blocks closest in intensity (same subject)
  movement = percentile of the event's intensity itself (how much movement alone separates)
95% CI: bootstrap over subjects of the mean matched percentile. 0.5 = chance.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from daphnet_missed_event_analysis_20261212 import ROOT, S, R, RAW, raw_events

K, B, SEED = 200, 5000, 20261212
OUT = R / "daphnet_movement_matched_20261212"


def pct(ref, x):
    return float(((ref < x).sum() + 0.5 * (ref == x).sum()) / len(ref))


def main():
    if Path(f"{OUT}.md").exists():
        sys.exit("Refusing to overwrite")
    p = pd.read_csv(S / "outer_test_predictions.csv")
    raw = {r: np.loadtxt(RAW / f"{r}.txt") for r in p.recording.unique()}
    events = {r: raw_events(r) for r in raw}
    move = {}
    for h in (1, 2, 3):
        c = pd.read_csv(R / f"daphnet_h{h}s_continuous_candidates_20261129_095454.csv")
        for r in c.itertuples():
            w = raw[r.recording][int(r.source_start_row):int(r.source_end_row) + 1, 1:10]
            move[r.candidate_id] = np.mean([np.linalg.norm(w[:, i:i + 3], axis=1).std() for i in (0, 3, 6)])
    p["move"] = p.candidate_id.map(move)
    assert p["move"].notna().all()

    rows = []
    for (h, model, subj), g in p.groupby(["horizon_s", "model", "subjectID"]):
        h_ms, bs, bm, ev = h * 1000.0, [], [], []
        for rec, q in g.groupby("recording"):
            q = q.sort_values("anchor_timestamp_ms")
            t, s, m = (q[c].to_numpy() for c in ("anchor_timestamp_ms", "calibrated_probability", "move"))
            on = np.array([e["onset_ms"] for e in events[rec]])
            for o in on:
                k = (t >= o - h_ms) & (t <= o)
                if k.any():
                    ev.append((rec, o, s[k].max(), m[k].mean()))
            for i in range(len(t) - h):
                if t[i + h] - t[i] <= h_ms + 500 and not np.any((on >= t[i]) & (on <= t[i + h] + h_ms)):
                    bs.append(s[i:i + h + 1].max()); bm.append(m[i:i + h + 1].mean())
        bs, bm = np.array(bs), np.array(bm)
        for rec, o, s, m in ev:
            near = np.argsort(np.abs(bm - m))[:K]
            rows.append((h, model, subj, rec, o, pct(bs, s), pct(bs[near], s), pct(bm, m)))
    E = pd.DataFrame(rows, columns=["horizon_s", "model", "subject", "recording", "onset_ms",
                                    "plain", "matched", "movement"])
    E.to_csv(f"{OUT}_per_event.csv", index=False)

    rng, out = np.random.default_rng(SEED), []
    for (h, model), g in E.groupby(["horizon_s", "model"]):
        by = [x.matched.to_numpy() for _, x in g.groupby("subject")]
        boot = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(B)]
        out.append(dict(horizon_s=h, model=model, events=len(g), plain=g.plain.mean(), matched=g.matched.mean(),
                        ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975),
                        movement_only=g.movement.mean()))
    T = pd.DataFrame(out).round(3)
    T.to_csv(f"{OUT}.csv", index=False)
    table = "\n".join(["| " + " | ".join(T.columns) + " |", "|" + "---|" * len(T.columns)] +
                      ["| " + " | ".join(str(v) for v in r) + " |" for r in T.itertuples(index=False)])
    Path(f"{OUT}.md").write_text(
        f"# Daphnet: pre-event score rise after matching movement intensity\n"
        f"Script `scripts/{Path(__file__).name}` (definitions in docstring). K={K}. Values are mean percentiles.\n\n"
        f"{table}\n", encoding="utf-8")
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
