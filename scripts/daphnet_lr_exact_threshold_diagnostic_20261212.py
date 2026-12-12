"""Daphnet LogisticRegression threshold-grid diagnostic (bounded, read-only on frozen inputs).

Question: does the 201-quantile threshold grid miss feasible operating points that an
exact search over EVERY distinct calibrated inner-OOF score would find?

Scope: Logistic Regression only; H1/H2/H3; 10 outer held-out subjects (30 outer groups);
9 inner subject folds per group (~270 inner fits). Diagnostic only - it does not replace or
modify the frozen seven-model benchmark (outputs/daphnet_nested_loso_corrected_20261130T114543Z).

Both grids use the SAME rule: calibrated OOF probabilities (Platt), alarm if p >= threshold,
reject thresholds whose OOF false alarms/hour exceed the cap, maximise event sensitivity,
tie -> lower threshold. Grid A = 201 quantiles + one value above the max. Grid B = every
distinct OOF score + one value above the max. Held-out subject labels are never used to
choose thresholds or fit the calibrator.

IMPORTANT LIMITS (read before interpreting):
  * This script re-implements the event evaluator from the written protocol (3000 ms alarm
    merge, one-to-one matching, onset in (anchor, anchor+H], eligibility from candidate
    labels, exposure from candidate-stream wall-clock). It was written WITHOUT access to
    daphnet_event_evaluation_20261130_084306.py, so absolute numbers can differ slightly
    from the frozen benchmark. The A-vs-B comparison is internally consistent. Run with
    --compare-benchmark to see how far the thresholds drift from the benchmark's saved ones.
  * Model hyper-parameters mirror the FoG-STAR LR (balanced, liblinear). Check them against
    the frozen runner before drawing conclusions about absolute performance.

Run on the GPU server inside the (fog) venv:
    python scripts/daphnet_lr_exact_threshold_diagnostic_20261212.py
    python scripts/daphnet_lr_exact_threshold_diagnostic_20261212.py --smoke   # 1 subject, H2
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
SEED = 20261130
CAPS = (0.5, 1.0, 2.0)
MERGE_MS = 3000.0
MAN_STAMP, FEAT_STAMP = "20261129_095454", "20261130_080631"
KNOWN_SHA = {   # from the handover; informational check only
    "scripts/run_daphnet_nested_loso_corrected_20261130T114448Z.py":
        "45aec823cb1b7a6c762b951fb18aa09286e97614eb30813ddc1605404f2ea196",
    "reports/daphnet_experiment_protocol_v1_20261130_080631.json":
        "def7e4a8bc9bec6d13fe9e80ba7ead84439020f64c4352413a16494e8a163814",
    "scripts/daphnet_event_evaluation_20261130_084306.py":
        "e1d6a022ffd1be68bb0a8722879b5d70fc23557e20eb9fe22ea3f1ae13d0167e",
}
META = {"candidate_id", "recording", "subjectID", "horizon_s", "label", "fold", "partition",
        "heldout_subject", "negative_sampled", "anchor_timestamp_ms", "future_end_timestamp_ms",
        "future_fog_onset_timestamp_ms", "observation_start_timestamp_ms",
        "observation_end_timestamp_ms", "source_start_row", "source_end_row",
        "observation_samples", "future_samples"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def make_lr():
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("scale", StandardScaler()),
                     ("m", LogisticRegression(max_iter=2000, class_weight="balanced",
                                              solver="liblinear", random_state=SEED))])


class Stream:
    """Event scorer for one candidate stream (any set of recordings)."""
    def __init__(self, df, horizon):
        self.h_ms = horizon * 1000.0
        self.groups, self.n_events, span_ms = [], 0, 0.0
        for _, g in df.groupby("recording", sort=False):
            g = g.sort_values("anchor_timestamp_ms")
            t = g.anchor_timestamp_ms.to_numpy(float)
            ev = np.unique(g.loc[g.label == 1, "future_fog_onset_timestamp_ms"].dropna().to_numpy(float))
            self.n_events += len(ev)
            self.groups.append((t, g.probability.to_numpy(float), ev))
            span_ms += t.max() - g.observation_start_timestamp_ms.min() if len(g) else 0.0
        self.hours = span_ms / 3.6e6

    def score(self, thr):
        det = fa = alarms = 0
        for t, p, ev in self.groups:
            idx = np.flatnonzero(p >= thr)
            if not len(idx):
                continue
            eps = np.split(idx, np.flatnonzero(np.diff(t[idx]) > MERGE_MS) + 1)
            alarms += len(eps)
            free = set(ev.tolist())
            for ep in eps:
                hit = [e for e in free if np.any((t[ep] < e) & (e <= t[ep] + self.h_ms))]
                if hit:
                    free.remove(min(hit)); det += 1
                else:
                    fa += 1
        return det, fa, alarms


def grid_quantile(p):
    return np.append(np.unique(np.quantile(p, np.linspace(0, 1, 201))), np.nextafter(p.max(), np.inf))


def grid_exact(p):
    return np.append(np.unique(p), np.nextafter(p.max(), np.inf))


def pick(stream, grid, cap):
    best = None
    for thr in grid:
        det, fa, _ = stream.score(thr)
        if fa / stream.hours > cap:
            continue
        key = (det, -thr)
        if best is None or key > best[0]:
            best = (key, thr, det, fa)
    if best is None:   # nothing feasible -> highest threshold in grid (fewest alarms)
        thr = float(grid.max()); det, fa, _ = stream.score(thr)
        return thr, det, fa, False
    return float(best[1]), best[2], best[3], True


def evaluate_grids(oof_stream, p, cap_grid_cache):
    """Score each distinct threshold once per grid; reuse across caps."""
    out = {}
    for name, grid in cap_grid_cache.items():
        rows = [(thr, *oof_stream.score(thr)[:2]) for thr in grid]
        out[name] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--smoke", action="store_true", help="1 outer subject, H2 only; output labelled SMOKE")
    ap.add_argument("--compare-benchmark", action="store_true",
                    help="print saved benchmark threshold rows location if found (no writes)")
    a = ap.parse_args()
    horizons = [2] if a.smoke else a.horizons
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + ("_SMOKE" if a.smoke else "")
    out = ROOT / "outputs" / f"daphnet_lr_exact_threshold_diagnostic_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    prov = {}
    for rel, want in KNOWN_SHA.items():
        p = ROOT / rel
        prov[rel] = {"exists": p.exists(), "sha256": sha(p) if p.exists() else None,
                     "matches_handover": (sha(p) == want) if p.exists() else None}
    print("PROVENANCE:", json.dumps(prov, indent=1))
    if a.compare_benchmark:
        bench = ROOT / "outputs" / "daphnet_nested_loso_corrected_20261130T114543Z"
        print("benchmark dir exists:", bench.exists(), "| files:",
              sorted(x.name for x in bench.glob("*.csv")) if bench.exists() else [])

    rows = []
    for h in horizons:
        man = pd.read_csv(R / f"daphnet_h{h}s_loso_manifest_{MAN_STAMP}.csv")
        cand = pd.read_csv(R / f"daphnet_h{h}s_continuous_candidates_{MAN_STAMP}.csv")
        feat_path = R / f"daphnet_h{h}s_features_{FEAT_STAMP}.csv"
        feat = pd.read_csv(feat_path)
        if "candidate_id" not in feat.columns:
            sys.exit(f"{feat_path.name} has no candidate_id column; columns: {list(feat.columns)[:15]}")
        fcols = [c for c in feat.columns if c not in META and pd.api.types.is_numeric_dtype(feat[c])]
        feat = feat.drop_duplicates("candidate_id").set_index("candidate_id")[fcols]
        missing = set(cand.candidate_id) - set(feat.index)
        if missing:
            sys.exit(f"H{h}: {len(missing)} candidates lack features (e.g. {sorted(missing)[:3]})")
        print(f"H{h}: {len(fcols)} feature columns; {len(cand)} candidates", flush=True)

        subjects = sorted(man.heldout_subject.unique())
        if a.smoke:
            subjects = subjects[:1]
        for ho in subjects:
            fm = man[man.heldout_subject == ho]
            tr = fm[(fm.partition == "TRAIN") & (fm.negative_sampled.astype(bool) | (fm.label == 1))]
            te = fm[fm.partition == "TEST"]
            assert ho not in set(tr.subjectID) and set(te.subjectID) == {ho}, "LOSO leakage"
            full_train_subjects = sorted(fm[fm.partition == "TRAIN"].subjectID.unique())
            parts = []
            splitter = GroupKFold(n_splits=len(full_train_subjects))   # 9 inner subject folds
            for itr, iva in splitter.split(tr, tr.label, tr.subjectID.to_numpy()):
                sub = tr.iloc[itr]
                val_subj = set(tr.iloc[iva].subjectID)
                val = cand[cand.subjectID.isin(val_subj)]
                m = make_lr().fit(feat.loc[sub.candidate_id], sub.label.astype(int))
                q = val.copy(); q["raw"] = m.predict_proba(feat.loc[val.candidate_id])[:, 1]
                parts.append(q)
            oof = pd.concat(parts, ignore_index=True)
            assert not oof.candidate_id.duplicated().any()
            cal = LogisticRegression(C=1.0, max_iter=1000).fit(logit(oof.raw), oof.label.astype(int))
            oof["probability"] = cal.predict_proba(logit(oof.raw))[:, 1]

            final = make_lr().fit(feat.loc[tr.candidate_id], tr.label.astype(int))
            t = te.copy()
            t["probability"] = cal.predict_proba(logit(final.predict_proba(feat.loc[t.candidate_id])[:, 1]))[:, 1]
            oof_s, test_s = Stream(oof, h), Stream(t, h)
            p = oof.probability.to_numpy()
            grids = {"QUANTILE201": grid_quantile(p), "EXACT_DISTINCT": grid_exact(p)}
            for cap in CAPS:
                for gname, grid in grids.items():
                    thr, idet, ifa, feas = pick(oof_s, grid, cap)
                    odet, ofa, oal = test_s.score(thr)
                    tied = int(np.sum(np.isclose(p, thr, rtol=0, atol=0)))
                    rows.append(dict(horizon_s=h, heldout_subject=ho, cap=cap, grid=gname,
                                     n_grid=len(grid), threshold=thr, feasible=feas,
                                     inner_events=oof_s.n_events, inner_detected=idet,
                                     inner_fa_per_h=ifa / oof_s.hours,
                                     outer_events=test_s.n_events, outer_detected=odet,
                                     outer_alarm_episodes=oal, outer_false_alarms=ofa,
                                     outer_hours=test_s.hours,
                                     outer_fa_per_h=ofa / test_s.hours if test_s.hours else np.nan,
                                     oof_scores_tied_at_threshold=tied))
            print(f"H{h} {ho} done", flush=True)
            pd.DataFrame(rows).to_csv(out / "lr_grid_comparison_per_fold.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out / "lr_grid_comparison_per_fold.csv", index=False)
    piv = df.pivot_table(index=["horizon_s", "cap"], columns="grid",
                         values=["outer_detected", "outer_false_alarms", "inner_detected"], aggfunc="sum")
    piv.to_csv(out / "lr_grid_comparison_summary.csv")
    same = (df.pivot_table(index=["horizon_s", "heldout_subject", "cap"], columns="grid",
                           values="threshold").pipe(lambda d: (d.QUANTILE201 != d.EXACT_DISTINCT)).sum())
    cfg = dict(seed=SEED, caps=CAPS, merge_ms=MERGE_MS, sklearn=sklearn.__version__,
               script=Path(__file__).name, script_sha256=sha(__file__), provenance=prov,
               thresholds_that_differ_between_grids=int(same), args=vars(a),
               caveat="Event evaluator re-implemented from protocol text; see script docstring.")
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(piv.to_string()); print("thresholds differing between grids:", int(same)); print("OUTPUT:", out)


if __name__ == "__main__":
    sys.exit(main())
