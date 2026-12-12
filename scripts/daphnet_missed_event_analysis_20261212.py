"""Why does the frozen Daphnet benchmark miss FoG events? (read-only inputs; descriptive)

Inputs (server_frozen/): outer_test_predictions.csv, fold_metrics.csv, frozen evaluator; raw recordings.
Per eligible event: pre-event score = max calibrated probability on anchors in [onset-H, onset].
  * percentile  = share of the SAME subject's background blocks it exceeds (ties half). Background
    blocks are runs of H+1 consecutive candidate anchors with no onset within H after them. 0.5 = chance.
  * reached     = pre-event score >= the threshold the benchmark actually used (1 FA/h target).
  * ORACLE      = per subject, the best threshold at <=1 FA/h chosen WITH test labels. It is an upper
    bound for diagnosis only and is never a result.
"""
import importlib.util, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S, R = ROOT / "server_frozen", ROOT / "reports"
RAW = ROOT / "data/raw/daphnet/dataset_fog_release/dataset"
STEM = R / "daphnet_missed_events"


def load_ev():
    spec = importlib.util.spec_from_file_location("ev", S / "daphnet_event_evaluation_20261130_084306.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def raw_events(rec):
    a = np.loadtxt(RAW / f"{rec}.txt"); t, y = a[:, 0], a[:, 10].astype(int)
    on = np.flatnonzero((y == 2) & np.r_[False, y[:-1] != 2])
    off = np.flatnonzero((y == 2) & np.r_[y[1:] != 2, True])
    out, prev_end = [], None
    for k, s in enumerate(on):
        e = off[off >= s][0]
        out.append(dict(recording=rec, event_id=f"{rec}_E{k:04d}", onset_ms=t[s],
                        duration_s=(t[e] - t[s]) / 1000,
                        since_previous_s=np.nan if prev_end is None else (t[s] - prev_end) / 1000))
        prev_end = t[e]
    return out


def main():
    report = Path(f"{STEM}_20261212.md")
    if report.exists():
        sys.exit("Refusing to overwrite")
    ev = load_ev()
    p = pd.read_csv(S / "outer_test_predictions.csv")
    f = pd.read_csv(S / "fold_metrics.csv")
    f = f[f.reference_fa_per_hour == 1.0].set_index(["horizon_s", "heldout_subject", "model"])
    events = {r: raw_events(r) for r in p.recording.unique()}
    erows, orows = [], []
    for (h, model, subj), g in p.groupby(["horizon_s", "model", "subjectID"]):
        h_ms, bg, mine, streams = h * 1000.0, [], [], []
        for rec, q in g.groupby("recording"):
            q = q.sort_values("anchor_timestamp_ms")
            t, pr = q.anchor_timestamp_ms.to_numpy(), q.calibrated_probability.to_numpy()
            evs = []
            for e in events[rec]:
                m = (t >= e["onset_ms"] - h_ms) & (t <= e["onset_ms"])
                if m.any():
                    evs.append(e); mine.append((e, float(pr[m].max())))
            on = np.array([e["onset_ms"] for e in events[rec]])
            w = h + 1
            for i in range(0, len(t) - w + 1):
                if t[i + w - 1] - t[i] > h_ms + 500:
                    continue
                if not np.any((on >= t[i]) & (on <= t[i + w - 1] + h_ms)):
                    bg.append(pr[i:i + w].max())
            streams.append((rec, t, pr, evs))
        key = (h, subj, model)
        thr = f.loc[key, "threshold"]
        assert len(mine) == f.loc[key, "n_events"], "event count mismatch"
        if not mine:
            continue
        bg = np.sort(np.array(bg))
        for e, s in mine:
            pct = (np.searchsorted(bg, s, "left") + np.searchsorted(bg, s, "right")) / 2 / len(bg)
            erows.append(dict(horizon_s=h, model=model, subject=subj, **e, score=s,
                              percentile=pct, threshold=thr, reached=bool(s >= thr)))
        # oracle upper bound
        hours = sum(ev.wall_clock_exposure_hours(t) for _, t, _, _ in streams)
        allp = np.concatenate([pr for _, _, pr, _ in streams])
        best = 0
        evlist = [e for st in streams for e in st[3]]
        for th in np.unique(np.quantile(allp, np.linspace(0.8, 1, 201))):
            alarms = []
            for rec, t, pr, _ in streams:
                m = pr >= th
                alarms += ev.merge_alarm_episodes(rec, t[m], pr[m], th, 3000.0)
            r = ev.match_alarms_to_events(alarms, evlist, h_ms)
            if r["n_false_alarm_episodes"] / hours <= 1.0:
                best = max(best, r["n_detected_events"])
        orows.append(dict(horizon_s=h, model=model, subject=subj, events=len(mine), oracle_detected=best,
                          actual_detected=int(f.loc[key, "n_detected_events"])))
    E, O = pd.DataFrame(erows), pd.DataFrame(orows)
    E.to_csv(f"{STEM}_per_event_20261212.csv", index=False)
    O.to_csv(f"{STEM}_oracle_20261212.csv", index=False)

    # false alarms relative to the next/previous onset
    fa = []
    for (h, subj, model), r in f.iterrows():
        for m in re.finditer(r"'recording': '(S\d+R\d+)', 'start_ms': (?:np\.float64\()?([0-9.]+)",
                             str(r.false_alarm_episodes)):
            rec, s = m.group(1), float(m.group(2))
            on = np.array([e["onset_ms"] for e in raw_events(rec)]) if rec not in events else \
                np.array([e["onset_ms"] for e in events[rec]])
            after = (on[on >= s] - s).min() / 1000 if np.any(on >= s) else np.inf
            before = (s - on[on < s]).min() / 1000 if np.any(on < s) else np.inf
            fa.append(dict(horizon_s=h, model=model, recording=rec, to_next_onset_s=after,
                           since_last_onset_s=before))
    F = pd.DataFrame(fa)
    assert len(F) == int(f.n_false_alarm_episodes.sum()), "false-alarm parse mismatch"
    F.to_csv(f"{STEM}_false_alarms_20261212.csv", index=False)

    def md(df):
        c = [str(x) for x in df.columns]
        return "\n".join(["| " + " | ".join(c) + " |", "|" + "---|" * len(c)] +
                         ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)])
    sep = E.groupby(["horizon_s", "model"]).agg(events=("score", "size"), median_percentile=("percentile", "median"),
        share_above_90th=("percentile", lambda x: (x > .9).mean()), share_reaching_threshold=("reached", "mean")).reset_index()
    orc = O.groupby(["horizon_s", "model"])[["events", "actual_detected", "oracle_detected"]].sum().reset_index()
    one = E.groupby(["horizon_s", "subject", "recording", "event_id", "duration_s", "since_previous_s"],
                    dropna=False).percentile.mean().reset_index()
    subj = one.groupby(["horizon_s", "subject"]).percentile.median().unstack(0).reset_index()
    one["since_prev"] = pd.cut(one.since_previous_s.fillna(1e9), [-1, 5, 15, 60, 1e10],
                               labels=["<=5 s", "5-15 s", "15-60 s", ">60 s or first"])
    gap = one.groupby(["horizon_s", "since_prev"], observed=True).percentile.agg(["size", "median"]).reset_index()
    F["where"] = np.select([F.to_next_onset_s <= 10, F.since_last_onset_s <= 10],
                           ["<=10 s before an onset", "<=10 s after an onset"], "further from onsets")
    far = F.groupby(["horizon_s", "where"]).size().unstack(fill_value=0).reset_index()
    byrec = F.groupby("recording").size().sort_values(ascending=False).head(6).reset_index(name="false_alarms")
    report.write_text(f"""# Daphnet missed-event analysis (frozen benchmark, descriptive)
Script `scripts/{Path(__file__).name}`. Definitions and the ORACLE caveat are in its docstring.

## 1. Does the score rise before events? (percentile 0.5 = no better than ordinary walking)
{md(sep.round(3))}

## 2. Actual detections vs ORACLE threshold (uses test labels; upper bound only, 1 FA/h per subject)
{md(orc)}

## 3. Median event percentile by subject (mean over 7 models first)
{md(subj.round(3))}

## 4. By time since the previous episode
{md(gap.round(3))}

## 5. False alarms at the 1 FA/h target (all models summed)
{md(far)}

Recordings with most false alarms:
{md(byrec)}

## Limits
Descriptive; no significance tests. Events within a subject are correlated, and the 7 models score the same events.
The 10 s false-alarm bands are not compared with how often a random time falls in them.
""", encoding="utf-8")
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
