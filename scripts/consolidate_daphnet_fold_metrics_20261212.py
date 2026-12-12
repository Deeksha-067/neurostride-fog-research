"""Consolidate the frozen Daphnet benchmark's fold_metrics.csv (read-only) into report tables.

Usage: python consolidate_daphnet_fold_metrics_20261212.py <path to fold_metrics.csv>
Refuses to overwrite existing outputs.
"""
import ast, hashlib, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
KEY = ["horizon_s", "reference_fa_per_hour", "model"]


def lead_times(cell):
    """lead_time_ms of detected events, from the stringified `matches` column."""
    return [float(x) for x in re.findall(r"'lead_time_ms': (?:np\.float64\()?([0-9.]+)", str(cell))]


def md(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    src = Path(sys.argv[1])
    d = pd.read_csv(src)
    assert len(d) == 630 and not d.duplicated(KEY + ["heldout_subject"]).any()
    outs = [R / f"daphnet_consolidated_{n}_20261212.csv" for n in ("per_model", "per_subject")]
    report = R / "daphnet_consolidation_20261212.md"
    for p in outs + [report]:
        if p.exists():
            sys.exit(f"Refusing to overwrite {p}")

    d["leads"] = d.matches.map(lead_times)
    assert int(d.leads.map(len).sum()) == int(d.n_detected_events.sum()), "lead-time parse mismatch"
    rows = []
    for key, g in d.groupby(KEY):
        ev, det = g.n_events.sum(), g.n_detected_events.sum()
        fa, hrs = g.n_false_alarm_episodes.sum(), g.wall_clock_exposure_hours.sum()
        rate = g.n_false_alarm_episodes / g.wall_clock_exposure_hours
        leads = [x for l in g.leads for x in l]
        with_ev = g[g.n_events > 0]
        rows.append(dict(zip(KEY, key), events=int(ev), detected=int(det), sensitivity=det / ev,
                         false_alarms=int(fa), fa_per_h=fa / hrs,
                         subjects_over_cap=int((rate > key[1]).sum()), max_subject_fa_per_h=rate.max(),
                         subjects_with_detection=int((with_ev.n_detected_events > 0).sum()),
                         median_lead_s=np.median(leads) / 1000 if leads else np.nan,
                         mean_auprc=with_ev.auprc.mean(), mean_prevalence=(with_ev.positives / with_ev.n).mean(),
                         mean_brier=g.brier.mean(), mean_ece=g.ece_10_bins.mean()))
    model = pd.DataFrame(rows)
    subj = d[["heldout_subject"] + KEY + ["n_events", "n_detected_events", "n_false_alarm_episodes",
              "wall_clock_exposure_hours", "false_alarms_per_wall_clock_hour", "auprc", "brier",
              "ece_10_bins", "threshold"]]
    model.to_csv(outs[0], index=False)
    subj.to_csv(outs[1], index=False)

    pooled = d.groupby("horizon_s")[["n_detected_events", "n_events", "n_false_alarm_episodes",
                                     "wall_clock_exposure_hours"]].sum()
    pooled["fa_per_h"] = pooled.n_false_alarm_episodes / pooled.wall_clock_exposure_hours
    at1 = d[d.reference_fa_per_hour == 1.0]
    a = at1.groupby("horizon_s")[["n_detected_events", "n_events", "n_false_alarm_episodes",
                                  "wall_clock_exposure_hours"]].sum()
    a["fa_per_h"] = a.n_false_alarm_episodes / a.wall_clock_exposure_hours
    def tidy(t):
        t = t.reset_index()
        return t.round({"wall_clock_exposure_hours": 3, "fa_per_h": 3})
    m1 = model[model.reference_fa_per_hour == 1.0].drop(columns="reference_fa_per_hour").round(3)
    events = d.groupby(["heldout_subject", "horizon_s"]).n_events.first().unstack().reset_index()
    per_s = at1.groupby(["heldout_subject", "horizon_s"]).n_detected_events.sum().unstack().reset_index()

    report.write_text(f"""# Daphnet benchmark consolidation (corrected nested LOSO)
Date 2026-12-12. Source: `fold_metrics.csv` of `outputs/daphnet_nested_loso_corrected_20261130T114543Z`
(630 rows), copied read-only from the server. SHA-256 `{hashlib.sha256(src.read_bytes()).hexdigest()}`.
Script: `scripts/{Path(__file__).name}`. Full tables: `{outs[0].name}`, `{outs[1].name}`.

## 1. Correction to the handover
The handover's "at 1 FA/h" figures are sums over **all 7 models and all 3 FA targets** (21 runs per event):

{md(tidy(pooled))}

The 1 FA/h target alone (still summed over 7 models):

{md(tidy(a))}

Do not cite the pooled figures as an operating point. No single system achieved them.

## 2. Per model at the 1 FA/h target
AUPRC is the mean over subjects with events; compare it with mean_prevalence (chance level).

{md(m1)}

All three targets are in the per-model CSV.

## 3. Subjects
Eligible events per subject (single model):

{md(events)}

Detections at 1 FA/h, summed over 7 models:

{md(per_s)}

S04 and S10 have no eligible events, so they contribute false alarms and exposure only.

## Limits
- Detections are very few; model ranking on sensitivity is not meaningful at these counts.
- Whether any detection count exceeds a chance-alarm baseline has not been tested.
- Brier and ECE are dominated by the majority negative class.
""", encoding="utf-8")
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
