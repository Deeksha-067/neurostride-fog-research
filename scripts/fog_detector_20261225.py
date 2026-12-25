"""Freezing-of-gait DETECTION (spot a freeze as it starts) on people not seen in training.

FIXED BEFORE RUNNING
  Windows: 2 s, every 0.5 s, causal. Label = the window's last sample is annotated freeze.
  Daphnet annotation 0 (outside the experiment) is dropped. Datasets are never merged.
  Model: HistGradientBoosting + RandomForest probabilities averaged, on per-sensor gait features
  (richer_features `extract`). Training negatives 3:1. One seed. Leave-one-subject-out.
  Baseline: classic freeze index (3-8 Hz / 0.5-3 Hz power) of the trunk/back accelerometer, no training.
  Alarm: decisions above threshold, gaps <= 3 s merged into one alarm.
  Threshold: chosen ONLY on training participants (3-fold grouped inner predictions): the one that
  catches most freezes with <= 30 false alarms per hour. Never on the test participant.
  Freeze caught: an alarm is on at some moment in [onset, onset + 2 s].
  False alarm: an alarm that starts outside every [onset - 1 s, offset].
  False alarms per hour: per hour of monitored non-freeze time.
  PASS (per dataset): >= 70% of freezes caught within 2 s AND <= 30 false alarms per hour AND more
  caught than 95% of 500 circular time-shifts of the same alarms.
  Also reported: delay, share of non-freeze time with the alarm on, per-participant results, and the
  same numbers for the baseline.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from richer_features_model_20261214 import extract
from daphnet_missed_event_analysis_20261212 import RAW

R = ROOT / "reports"
OUT = ROOT / "outputs/fog_detector_20261225"
SEED, FA_CAP, STEP = 20261225, 30.0, 0.5


def recordings(name):
    """yield subject, recording, hz, list of sensor magnitude signals, fog (0/1), valid, index of trunk/back acc"""
    if name == "Daphnet":
        for f in sorted(RAW.glob("S*R*.txt")):
            a = np.loadtxt(f)
            sig = [np.linalg.norm(a[:, i:i + 3], axis=1) / 1000 for i in (1, 4, 7)]
            yield f.stem[:3], f.stem, 64.0, sig, a[:, 10] == 2, a[:, 10] > 0, 2
    else:
        src = pd.read_csv(ROOT / "data/raw/fogstar/sensor_data.csv")
        for key, g in src.groupby(["subjectID", "sessionID", "taskID"]):
            sig = [np.linalg.norm(g[[f"{s}_{k}_{a}" for a in "xyz"]].to_numpy(float), axis=1)
                   for s in ("ankleL", "ankleR", "back", "wrist") for k in ("acc", "gyro")]
            yield str(key[0]), "-".join(map(str, key)), 60.0, sig, g.fog.to_numpy() == 1, np.ones(len(g), bool), 4


def build(name):
    rows, X, events = [], [], {}
    for sub, rec, hz, sig, fog, valid, back in recordings(name):
        n, w = len(fog), int(round(2 * hz))
        on = np.flatnonzero(fog & np.r_[True, ~fog[:-1]])
        off = np.flatnonzero(fog & np.r_[~fog[1:], True])
        events[rec] = [(a / hz, (b + 1) / hz) for a, b in zip(on, off)]
        for end in np.arange(w - 1, n, STEP * hz).round().astype(int):
            a = end - w + 1
            if not valid[a:end + 1].all():
                continue
            v = sig[back][a:end + 1]
            v = v[np.isfinite(v)]
            fi = 0.0
            if len(v) > 8:
                P = np.abs(np.fft.rfft(v - v.mean(), 256)) ** 2
                f = np.fft.rfftfreq(256, 1 / hz)
                fi = P[(f >= 3) & (f < 8)].sum() / (P[(f >= .5) & (f < 3)].sum() + 1e-9)
            rows.append((sub, rec, (end + 1) / hz, int(fog[end]), fi))
            X.append(extract(sig, a, end, hz))
    c = pd.DataFrame(rows, columns=["subject", "rec", "t", "label", "freeze_index"])
    return c, np.array(X, np.float32), events


def fit_predict(X, y, tr, te, seed):
    rng = np.random.default_rng(seed)
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    idx = np.r_[pos, rng.choice(neg, min(len(neg), 3 * len(pos)), replace=False)]
    A = np.nan_to_num(X[idx], nan=-999.0, posinf=1e9, neginf=-999.0)
    B = np.nan_to_num(X[te], nan=-999.0, posinf=1e9, neginf=-999.0)
    models = (HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, l2_regularization=1.0, random_state=seed),
              RandomForestClassifier(n_estimators=120, min_samples_leaf=5, n_jobs=8, random_state=seed))
    return np.mean([m.fit(A, y[idx]).predict_proba(B)[:, 1] for m in models], axis=0)


def alarms(t, s, thr):
    """merged alarms as (start, end) arrays"""
    on = t[s >= thr]
    if not len(on):
        return np.empty(0), np.empty(0)
    cut = np.diff(on) > 3.0
    return on[np.r_[True, cut]], on[np.r_[cut, True]]


def outcome(t, s, thr, ev):
    """(delay or nan per freeze), number of false alarms"""
    start, end = alarms(t, s, thr)
    hit = t[s >= thr]
    delays = []
    for on, off in ev:
        inside = (start <= on + 2) & (end >= on)        # alarm on somewhere in [onset, onset+2]
        if not inside.any():
            delays.append(np.nan)
            continue
        h = hit[(hit >= on) & (hit <= on + 2)]
        covering = ((start <= on) & (end >= on)).any()
        delays.append(0.0 if covering else (h[0] - on if len(h) else np.nan))
    false = sum(not any(on - 1 <= a <= off for on, off in ev) for a in start)
    return delays, false


def monitored_hours(c, ev):
    nonfreeze = sum(int((g.label == 0).sum()) for _, g in c.groupby("rec"))
    return nonfreeze * STEP / 3600


def choose(c, col, events):
    groups = [(g.t.to_numpy(), g[col].to_numpy(), events[r]) for r, g in c.groupby("rec")]
    hours = monitored_hours(c, events)
    best, best_thr = (-1, 0), np.inf
    for thr in np.unique(np.quantile(c[col], np.linspace(.3, .999, 120))):
        res = [outcome(t, s, thr, e) for t, s, e in groups]
        caught = sum(np.isfinite(d).sum() for d, _ in res)
        fa = sum(f for _, f in res) / hours
        if fa <= FA_CAP and (caught, -fa) > best:
            best, best_thr = (caught, -fa), thr
    return best_thr


def evaluate(c, events, col, thr_col):
    rows, shifted = [], np.zeros(500)
    rng = np.random.default_rng(SEED)
    for rec, g in c.groupby("rec"):
        g = g.sort_values("t")
        t, s, thr, ev = g.t.to_numpy(), g[col].to_numpy(), g[thr_col].iloc[0], events[rec]
        d, f = outcome(t, s, thr, ev)
        on_time = 0
        start, end = alarms(t, s, thr)
        for a, b in zip(start, end):
            on_time += int(((t >= a) & (t <= b) & (g.label.to_numpy() == 0)).sum())
        rows.append(dict(subject=g.subject.iloc[0], rec=rec, freezes=len(ev), caught=int(np.isfinite(d).sum()),
                         delays=[x for x in d if np.isfinite(x)], false=f,
                         hours=float((g.label == 0).sum()) * STEP / 3600, on_nonfreeze=on_time,
                         nonfreeze=int((g.label == 0).sum())))
        if len(ev):
            for i, k in enumerate(rng.integers(1, len(s), 500) if len(s) > 1 else []):
                dd, _ = outcome(t, np.roll(s, k), thr, ev)
                shifted[i] += np.isfinite(dd).sum()
    d = pd.DataFrame(rows)
    E, C = d.freezes.sum(), d.caught.sum()
    delays = np.concatenate([np.array(x, float) for x in d.delays])
    by = d.groupby("subject")[["freezes", "caught"]].sum()
    by = by[by.freezes > 0]
    return dict(freezes=int(E), caught=int(C), sensitivity=C / E, fa_per_h=d.false.sum() / d.hours.sum(),
                median_delay_s=float(np.median(delays)) if len(delays) else np.nan,
                alarm_on_nonfreeze=d.on_nonfreeze.sum() / d.nonfreeze.sum(),
                chance_95th=float(np.quantile(shifted, .95) / E),
                median_participant_sensitivity=float((by.caught / by.freezes).median()),
                participants=len(by))


def main(names):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        c, X, events = build(name)
        y, g = c.label.to_numpy(), c.subject.to_numpy()
        print(name, "windows", len(c), "freeze share", round(float(y.mean()), 3),
              "freezes", sum(map(len, events.values())), flush=True)
        parts = []
        for k, sub in enumerate(sorted(c.subject.unique())):
            part = OUT / f"{name}_{sub}.pkl"
            if not part.exists():
                te, tr = np.flatnonzero(g == sub), np.flatnonzero(g != sub)
                inner = c.iloc[tr].copy()
                p = np.zeros(len(tr))
                for i, (a, b) in enumerate(GroupKFold(3).split(tr, groups=g[tr])):
                    p[b] = fit_predict(X, y, tr[a], tr[b], SEED + i)
                inner["model"] = p
                out = c.iloc[te].copy()
                out["model"] = fit_predict(X, y, tr, te, SEED)
                out["thr_model"] = choose(inner, "model", events)
                out["thr_freeze_index"] = choose(inner, "freeze_index", events)
                out.to_pickle(part)
            parts.append(pd.read_pickle(part))
            print(name, "done", sub, flush=True)
        d = pd.concat(parts)
        d.to_csv(OUT / f"{name}_predictions.csv", index=False)
        res = pd.DataFrame([dict(dataset=name, method=m, **evaluate(d, events, col, "thr_" + col))
                            for m, col in (("model", "model"), ("freeze index", "freeze_index"))])
        res["pass"] = (res.sensitivity >= .7) & (res.fa_per_h <= FA_CAP) & (res.sensitivity > res.chance_95th)
        res.to_csv(R / f"fog_detector_20261225_{name}.csv", index=False)
        print(res.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["Daphnet", "FoG-STAR"])
