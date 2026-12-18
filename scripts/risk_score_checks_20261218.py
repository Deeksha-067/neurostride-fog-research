"""Stricter checks on the risk-score result (risk_score_20261215).

FIXED BEFORE RUNNING
  A. Multiplicity. For model minus movement AUPRC in the six primary cells (2 datasets x W = 10, 20, 30):
     exact sign-flip permutation test over participants, Holm-adjusted across the six.
  B. Fairer chance level. Within each recording the model's scores are circularly shifted by a random
     offset (at least 60 windows) 200 times, which keeps their time structure but breaks the link to
     freezes. Reported: where the real alarm-level sensitivity at 10 false alarms/hour falls in that
     null (p = (1 + count of null >= real) / 201) and the null's 95th percentile.
  C. Other seeds (Daphnet only). Everything refitted twice more with different negative sampling and
     model seeds. Also a tougher simple rival: logistic regression on the trunk's own 3 s gait
     features (11 values), trained identically.
  VERDICT RULE for "the Daphnet risk-score result is confirmed":
     (1) Holm-adjusted p < 0.05 for model - movement in at least 2 of the 3 Daphnet cells, AND
     (2) alarm-level null p < 0.05 at 10 false alarms/hour in those same cells, AND
     (3) model - movement has the same sign in all three cells for both extra seeds, AND
     (4) model beats the trunk-feature LR in at least 2 of 3 cells (interval above zero, either seed).
     Otherwise "partly confirmed" if (1) and (2) hold, else "not confirmed".
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from run_fogstar_v4_fa_capped_20261212 import R, make_model
from daphnet_missed_event_analysis_20261212 import RAW, raw_events
from richer_features_model_20261214 import curve
from risk_score_20261215 import load, WS

OUT = R / "risk_score_checks_20261218"
REPS, B = 200, 4000


def per_participant(c, cols):
    out = {k: [] for k in cols}
    for _, g in c.groupby("subjectID"):
        if 0 < g.label.sum() < len(g):
            for k in cols:
                out[k].append(average_precision_score(g.label, g[k]))
    return {k: np.array(v) for k, v in out.items()}


def sign_flip_p(d):
    flips = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return float((np.abs(flips @ d) >= abs(d.sum()) - 1e-12).mean())


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def main():
    if Path(f"{OUT}.md").exists():
        raise SystemExit("Refusing to overwrite")
    rng = np.random.default_rng(20261218)
    P = pd.read_csv(R / "risk_score_20261215_predictions.csv")
    lines = ["# Stricter checks on the risk-score result", "",
             f"Script `scripts/{Path(__file__).name}`; rules fixed in its docstring.", ""]

    # A. multiplicity
    rows = []
    for (name, w), c in P.groupby(["dataset", "W"]):
        pp = per_participant(c, ["model", "movement"])
        d = pp["model"] - pp["movement"]
        boot = rng.integers(0, len(d), (B, len(d)))
        lo, hi = np.quantile(d[boot].mean(1), [.05 / 12, 1 - .05 / 12])
        rows.append(dict(dataset=name, W=w, subjects=len(d), diff=round(d.mean(), 3),
                         ci_99_17=f"[{lo:+.3f}, {hi:+.3f}]", p_exact=sign_flip_p(d)))
    A = pd.DataFrame(rows)
    A["p_holm"] = holm(A.p_exact.to_numpy())
    A["p_exact"] = A.p_exact.round(4)
    A["p_holm"] = A.p_holm.round(4)

    # B. block-shift null at 10 false alarms per hour
    onsets = {}
    for r in P[P.dataset == "Daphnet"].rec.unique():
        onsets[r] = np.array([e["onset_ms"] / 1000 for e in raw_events(r)])
    for r, g in P[P.dataset == "FoG-STAR"].groupby("rec"):
        pass
    rows = []
    for w in WS:
        c = P[(P.dataset == "Daphnet") & (P.W == w)].sort_values(["rec", "t"]).reset_index(drop=True)
        real = curve(c, "model", onsets, float(w))[10]
        null = []
        for _ in range(REPS):
            s = c.copy()
            for r, idx in s.groupby("rec").indices.items():
                k = int(rng.integers(60, max(61, len(idx) - 60)))
                s.loc[s.index[idx], "model"] = np.roll(s.model.to_numpy()[idx], k)
            null.append(curve(s, "model", onsets, float(w))[10])
        null = np.array(null)
        rows.append(dict(dataset="Daphnet", W=w, real_sens_10_per_h=round(real, 3),
                         null_95th_pct=round(float(np.quantile(null, .95)), 3),
                         null_mean=round(float(null.mean()), 3), p=round((1 + (null >= real).sum()) / (REPS + 1), 4)))
        print("B", rows[-1], flush=True)
    Bt = pd.DataFrame(rows)

    # C. other seeds and the tougher rival (Daphnet only)
    c0, X0, m0, iv, _ = load("Daphnet")
    onsets_d = {r: np.array([a for a, _ in v]) for r, v in iv.items()}
    end = (c0.groupby("rec").t.max() + 1).to_dict()
    C_rows = []
    for seed in (1, 2):
        rs = np.random.default_rng(seed)
        for w in WS:
            keep = np.array([t + w <= end[r] for r, t in zip(c0.rec, c0.t)])
            c, X, m = c0[keep].copy().reset_index(drop=True), X0[keep], m0[keep]
            y = np.array([int(np.any((onsets_d[r] > t) & (onsets_d[r] <= t + w))) for r, t in zip(c.rec, c.t)])
            c["label"] = y
            subj = c.subjectID.to_numpy()
            for k in ("model", "movement", "trunk_lr"):
                c[k] = 0.0
            for s in pd.unique(subj):
                te = subj == s
                pos, neg = np.flatnonzero(~te & (y == 1)), np.flatnonzero(~te & (y == 0))
                idx = np.concatenate([pos, rs.choice(neg, min(len(neg), 3 * len(pos)), replace=False)])
                ps = []
                for k in ("LR", "HGB", "RF"):
                    mdl = make_model(k)
                    mdl.set_params(m__random_state=seed)
                    ps.append(mdl.fit(X[idx], y[idx]).predict_proba(X[te])[:, 1])
                c.loc[te, "model"] = np.mean(ps, axis=0)
                lm = LogisticRegression(max_iter=1000).fit(np.log(m[idx] + 1e-4)[:, None], y[idx])
                c.loc[te, "movement"] = lm.predict_proba(np.log(m[te] + 1e-4)[:, None])[:, 1]
                tl = make_model("LR").fit(X[idx][:, 22:33], y[idx])
                c.loc[te, "trunk_lr"] = tl.predict_proba(X[te][:, 22:33])[:, 1]
            pp = per_participant(c, ["model", "movement", "trunk_lr"])
            boot = rs.integers(0, len(pp["model"]), (B, len(pp["model"])))

            def ci(d):
                lo, hi = np.quantile(d[boot].mean(1), [.025, .975])
                return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
            C_rows.append(dict(seed=seed, W=w, AUPRC_model=round(pp["model"].mean(), 3),
                               AUPRC_movement=round(pp["movement"].mean(), 3),
                               AUPRC_trunk_lr=round(pp["trunk_lr"].mean(), 3),
                               model_minus_movement=ci(pp["model"] - pp["movement"]),
                               model_minus_trunk_lr=ci(pp["model"] - pp["trunk_lr"])))
            print("C", C_rows[-1], flush=True)
    Ct = pd.DataFrame(C_rows)

    def md(x):
        return "\n".join(["| " + " | ".join(map(str, x.columns)) + " |", "|" + "---|" * len(x.columns)] +
                         ["| " + " | ".join(str(v) for v in r) + " |" for r in x.itertuples(index=False)])
    lines += ["## A. Model minus movement, exact sign-flip test, Holm across the six cells (99.17% intervals)", md(A), "",
              "## B. Block-shift null for alarm-level sensitivity at 10 false alarms per hour", md(Bt), "",
              "## C. Two other seeds and the trunk-feature LR rival (Daphnet)", md(Ct), ""]
    Path(f"{OUT}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
