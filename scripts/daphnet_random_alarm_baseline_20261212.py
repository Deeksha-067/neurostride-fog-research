"""Do the Daphnet benchmark's event detections beat randomly timed alarms? (read-only inputs)

For each horizon x model at the 1 FA/h target, every recording gets the SAME number of alarm
episodes the benchmark raised there (recovered from fold_metrics matches + false_alarm_episodes),
placed uniformly at random on that recording's candidate anchors. Detections are counted with
the frozen matching rule. p = (1 + #{random >= observed}) / (1 + N).

Usage: python daphnet_random_alarm_baseline_20261212.py <fold_metrics.csv>
"""
import importlib.util, re, sys, types
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
RAW = ROOT / "data/raw/daphnet/dataset_fog_release/dataset"
EVAL = ROOT / "server_frozen/daphnet_event_evaluation_20261130_084306.py"
N, SEED = 20000, 20261212


def onsets(rec):
    a = np.loadtxt(RAW / f"{rec}.txt")
    y, t = a[:, 10].astype(int), a[:, 0]
    return t[np.flatnonzero((y == 2) & np.r_[False, y[:-1] != 2])]


def count(events, alarms, h_ms):
    """Frozen rule: events in onset order take the latest unused alarm in [onset-H, onset]."""
    used, det = set(), 0
    for e in events:
        for i in range(bisect_right(alarms, e) - 1, bisect_left(alarms, e - h_ms) - 1, -1):
            if i not in used:
                used.add(i); det += 1
                break
    return det


def main():
    spec = importlib.util.spec_from_file_location("ev", EVAL)
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    d = pd.read_csv(sys.argv[1])
    out = R / "daphnet_random_alarm_baseline_20261212.csv"
    if out.exists():
        sys.exit(f"Refusing to overwrite {out}")
    rng = np.random.default_rng(SEED)
    raw_onsets, rows = {}, []
    for h in (1, 2, 3):
        cand = pd.read_csv(R / f"daphnet_h{h}s_continuous_candidates_20261129_095454.csv")
        h_ms = h * 1000.0
        anchors, events = {}, {}
        for rec, g in cand.groupby("recording"):
            t = np.sort(g.anchor_timestamp_ms.to_numpy())
            raw_onsets.setdefault(rec, onsets(rec))
            anchors[rec] = t
            events[rec] = [o for o in raw_onsets[rec] if np.any((t <= o) & (t >= o - h_ms))]
        cell = d[(d.horizon_s == h) & (d.reference_fa_per_hour == 1.0)]
        for model, g in cell.groupby("model"):
            n_alarm = Counter()
            for r in g.itertuples():
                recs = [x for x in cand[cand.subjectID == r.heldout_subject].recording.unique()]
                # inputs must reproduce the benchmark's eligibility and exposure exactly
                assert sum(len(events[x]) for x in recs) == r.n_events, "event count mismatch"
                hrs = sum(ev.wall_clock_exposure_hours(anchors[x]) for x in recs)
                assert np.isclose(hrs, r.wall_clock_exposure_hours), "exposure mismatch"
                text = str(r.false_alarm_episodes)
                n_alarm.update(re.findall(r"'recording': '(S\d+R\d+)'", text))
                for m in re.finditer(r"'recording': '(S\d+R\d+)'[^}]*?'detected': True", str(r.matches)):
                    n_alarm[m.group(1)] += 1
            total = int(g.n_alarm_episodes.sum())
            assert sum(n_alarm.values()) == total, f"alarm recovery mismatch {h} {model}"
            observed = int(g.n_detected_events.sum())
            sims = np.zeros(N, dtype=int)
            for rec, k in n_alarm.items():
                for i in range(N):
                    pick = sorted(rng.choice(anchors[rec], size=k, replace=False).tolist())
                    sims[i] += count(events[rec], pick, h_ms)
            rows.append(dict(horizon_s=h, model=model, alarms=total, observed_detected=observed,
                             random_mean=sims.mean(), random_q95=np.quantile(sims, .95),
                             p_value=(1 + (sims >= observed).sum()) / (1 + N)))
            print(rows[-1], flush=True)
    # spot-check the fast counter against the frozen matcher
    t = sorted(rng.uniform(0, 1e5, 60).tolist()); e = sorted(rng.uniform(0, 1e5, 40).tolist())
    ref = ev.match_alarms_to_events(
        [{"episode_id": str(i), "recording": "R", "start_ms": x} for i, x in enumerate(t)],
        [{"recording": "R", "event_id": str(i), "onset_ms": x} for i, x in enumerate(e)], 3000.0)
    assert ref["n_detected_events"] == count(e, t, 3000.0), "matcher mismatch"
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
