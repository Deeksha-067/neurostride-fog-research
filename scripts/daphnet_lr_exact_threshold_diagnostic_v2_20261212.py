"""Daphnet LR threshold-grid diagnostic, v2: uses the FROZEN runner and evaluator.

v1 (daphnet_lr_exact_threshold_diagnostic_20261212.py) re-implemented event matching, events,
exposure, sampling, model settings and features without sight of the frozen code and differed
in all of them. Its results must not be cited. v2 imports the frozen files (hash-checked) and
reuses their feature loading, sampling, LR fit, calibrator, event extraction, alarm merging,
matching and wall-clock exposure. The only change under test is the threshold grid:
  QUANTILE201     the frozen grid (201 quantiles + one value above the max)
  EXACT_DISTINCT  every distinct calibrated inner-OOF score + one value above the max
Selection rule is the frozen one for both: among thresholds within the FA/h cap, prefer those
with >=1 alarm and take max sensitivity (tie: lower threshold); else the highest zero-alarm one.

Reproduction check: the QUANTILE201 thresholds are compared with the thresholds saved in the
benchmark's LogisticRegression checkpoints (read-only).

    python scripts/daphnet_lr_exact_threshold_diagnostic_v2_20261212.py --smoke
    python scripts/daphnet_lr_exact_threshold_diagnostic_v2_20261212.py
"""
import argparse, hashlib, importlib.util, json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_daphnet_nested_loso_corrected_20261130T114448Z.py"
EVALUATOR = ROOT / "scripts" / "daphnet_event_evaluation_20261130_084306.py"
BENCH = ROOT / "outputs" / "daphnet_nested_loso_corrected_20261130T114543Z"
SHA = {RUNNER: "45aec823cb1b7a6c762b951fb18aa09286e97614eb30813ddc1605404f2ea196",
       EVALUATOR: "e1d6a022ffd1be68bb0a8722879b5d70fc23557e20eb9fe22ea3f1ae13d0167e"}
LR = "LogisticRegression"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Stream:
    """Frozen event_eval, with per-stream quantities computed once so many thresholds are cheap."""
    def __init__(self, run, ev, df, prob, horizon, raw):
        self.ev, self.h_ms = ev, horizon * 1000.0
        self.recs, self.events, self.hours = [], [], 0.0
        for rec, g in df.assign(_prob=prob).groupby("recording", sort=True):
            g = g.sort_values("anchor_timestamp_ms")
            t = g.anchor_timestamp_ms.to_numpy()
            self.hours += ev.wall_clock_exposure_hours(t)
            self.recs.append((rec, t, g._prob.to_numpy()))
            for e in run.extract_events(rec, raw):
                if np.any((t <= e["onset_ms"]) & (t >= e["onset_ms"] - self.h_ms)):
                    self.events.append(e)

    def score(self, thr):
        alarms = []
        for rec, t, p in self.recs:
            m = p >= thr   # merge_alarm_episodes applies the same filter; pre-filtering is for speed
            alarms += self.ev.merge_alarm_episodes(rec, t[m], p[m], thr, 3000.0)
        r = self.ev.match_alarms_to_events(alarms, self.events, self.h_ms)
        return (r["n_detected_events"], r["n_false_alarm_episodes"], r["n_alarm_episodes"],
                r["event_sensitivity"])


def select(scored, hours, target, p_max):
    """scored: ascending list of (thr, det, fa, alarms, sens). Frozen selection rule."""
    nonzero, zero = [], None
    for thr, det, fa, alarms, sens in scored:
        rate = fa / hours if hours else np.nan
        if not np.isfinite(rate) or rate > target:
            continue
        item = (sens if np.isfinite(sens) else -1.0, -thr, thr)
        if alarms > 0:
            nonzero.append(item)
        else:
            zero = item
    if nonzero:
        return max(nonzero, key=lambda x: (x[0], x[1]))[2]
    return zero[2] if zero else float(np.nextafter(p_max, np.inf))


def grids(p):
    above = [np.nextafter(float(np.max(p)), np.inf)]
    return {"QUANTILE201": np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, 201)), above])),
            "EXACT_DISTINCT": np.unique(np.concatenate([p, above]))}


def saved_thresholds(h, subject):
    f = BENCH / f"checkpoint_h{h}_{subject}_{LR}.pkl"
    if not f.exists():
        return {}
    with open(f, "rb") as fh:   # our own frozen benchmark checkpoint
        ck = pickle.load(fh)
    return {r["reference_fa_per_hour"]: r["threshold"] for r in ck["threshold_rows"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--smoke", action="store_true", help="H2, first subject only")
    a = ap.parse_args()
    for path, want in SHA.items():
        if sha(path) != want:
            sys.exit(f"Frozen file changed or wrong: {path.name}")
    run, ev = load(RUNNER, "frozen_runner"), load(EVALUATOR, "frozen_eval")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + ("_SMOKE" if a.smoke else "")
    out = ROOT / "outputs" / f"daphnet_lr_exact_threshold_diagnostic_v2_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    raw = run.load_raw()
    rows = []
    for h in ([2] if a.smoke else a.horizons):
        feat, manifest, numeric = run.load_horizon(h, raw)
        subjects = sorted(feat.subjectID.unique())
        for outer_i, ho in list(enumerate(subjects))[:1 if a.smoke else None]:
            fm = manifest[manifest.heldout_subject == ho]
            train_ids = set(fm.loc[fm.partition == "TRAIN", "candidate_id"])
            test_ids = set(fm.loc[fm.partition == "TEST", "candidate_id"])
            outer_train = feat[feat.subjectID != ho].copy()
            test = feat[feat.candidate_id.isin(test_ids)].copy()
            final = feat[feat.candidate_id.isin(train_ids)].copy()
            assert set(test.subjectID) == {ho} and ho not in set(final.subjectID), "LOSO leakage"
            final = run.sample_train(final, run.SEED + h * 10000 + outer_i * 100 + 999)

            parts = []
            for inner_i, vs in enumerate(sorted(outer_train.subjectID.unique())):
                val = outer_train[outer_train.subjectID == vs].copy()
                tr = run.sample_train(outer_train[outer_train.subjectID != vs].copy(),
                                      run.SEED + h * 10000 + outer_i * 100 + inner_i)
                q = val[["candidate_id", "recording", "subjectID", "label", "anchor_timestamp_ms"]].copy()
                q["raw_probability"] = run.fit_predict(
                    LR, tr, val, numeric, raw, run.SEED + h * 100000 + outer_i * 1000 + inner_i * 10)
                parts.append(q)
            oof = pd.concat(parts, ignore_index=True)
            cal = run.fit_calibrator(oof.raw_probability.to_numpy(), oof.label.to_numpy(int))
            p = run.calibrate(cal, oof.raw_probability.to_numpy())
            p_test = run.calibrate(cal, run.fit_predict(
                LR, final, test, numeric, raw, run.SEED + h * 10000000 + outer_i * 100))

            inner = Stream(run, ev, oof, p, h, raw)
            outer = Stream(run, ev, test, p_test, h, raw)
            frozen = saved_thresholds(h, ho)
            for gname, grid in grids(p).items():
                scored = [(float(t), *inner.score(float(t))) for t in grid]
                for cap in run.RATES:
                    thr = select(scored, inner.hours, cap, float(np.max(p)))
                    idet, ifa, _, _ = inner.score(thr)
                    odet, ofa, oal, _ = outer.score(thr)
                    ref = frozen.get(cap)
                    rows.append(dict(
                        horizon_s=h, heldout_subject=ho, cap=cap, grid=gname, n_grid=len(grid),
                        threshold=thr, inner_events=len(inner.events), inner_detected=idet,
                        inner_fa_per_h=ifa / inner.hours, outer_events=len(outer.events),
                        outer_detected=odet, outer_alarm_episodes=oal, outer_false_alarms=ofa,
                        outer_hours=outer.hours, scores_tied_at_threshold=int(np.sum(p == thr)),
                        frozen_threshold=ref,
                        matches_frozen=(None if ref is None or gname != "QUANTILE201"
                                        else bool(np.isclose(thr, ref, rtol=1e-6, atol=1e-9)))))
            pd.DataFrame(rows).to_csv(out / "per_fold.csv", index=False)
            print(f"H{h} {ho} done", flush=True)

    df = pd.DataFrame(rows)
    s = df.groupby(["horizon_s", "cap", "grid"])[
        ["inner_events", "inner_detected", "outer_events", "outer_detected",
         "outer_false_alarms", "outer_hours"]].sum()
    s["outer_fa_per_h"] = s.outer_false_alarms / s.outer_hours
    s.to_csv(out / "summary.csv")
    checked = df.matches_frozen.dropna()
    repro = f"{int(checked.astype(bool).sum())}/{len(checked)}"
    (out / "config.json").write_text(json.dumps(dict(
        script_sha256=sha(__file__), frozen={p.name: sha(p) for p in SHA},
        quantile_thresholds_matching_benchmark=repro, args=vars(a)), indent=2))
    print(s.round(3).to_string())
    print("REPRODUCTION (quantile thresholds equal to benchmark):", repro)
    print("OUTPUT:", out)


if __name__ == "__main__":
    main()
