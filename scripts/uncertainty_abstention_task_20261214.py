"""Calibration, selective prediction (abstention) and FoG-STAR task analysis from stored outer predictions.

Read-only. Exploratory. Models' calibrated probabilities per window are averaged (ensemble).
Abstention rules withhold the least certain (1 - coverage) share of each subject's windows:
  confidence   - ensemble mean closest to 0.5 (conventional max-probability confidence)
  disagreement - largest SD of probability across models
  random       - reference (average of 200 draws)
No labels are used to rank windows.
Task baseline: score each window only by the FoG rate of its task in OTHER subjects.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
OUT = R / "uncertainty_abstention_task_20261214"


def md(x):
    return "\n".join(["| " + " | ".join(map(str, x.columns)) + " |", "|" + "---|" * len(x.columns)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in x.itertuples(index=False)])


def ece(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return sum((b == i).mean() * abs(y[b == i].mean() - p[b == i].mean()) for i in range(bins) if (b == i).any())


def main():
    if Path(f"{OUT}.md").exists():
        raise SystemExit("Refusing to overwrite")
    rng = np.random.default_rng(20261214)
    d = pd.read_csv(ROOT / "server_frozen/outer_test_predictions.csv")
    d = d.rename(columns={"calibrated_probability": "p", "candidate_id": "key"})
    f = pd.read_csv(ROOT / "outputs/fogstar_v4_fa_capped_20261212T181340/outer_predictions.csv")
    f = f.rename(columns={"probability": "p"})
    sel, cal = [], []
    for name, t in (("Daphnet", d), ("FoG-STAR", f)):
        e = t.groupby(["horizon_s", "subjectID", "key"], sort=False).agg(
            p=("p", "mean"), sd=("p", "std"), label=("label", "first"), n=("p", "size")).reset_index()
        for h, g in e.groupby("horizon_s"):
            y, p = g.label.to_numpy(), g.p.to_numpy()
            per = [ece(x.label.to_numpy(), x.p.to_numpy()) for _, x in g.groupby("subjectID")]
            cal.append(dict(dataset=name, horizon_s=h, models=int(g.n.iloc[0]), prevalence=y.mean(),
                            brier=np.mean((p - y) ** 2), brier_of_prevalence=y.mean() * (1 - y.mean()),
                            ece=ece(y, p), ece_median_subject=np.median(per), ece_worst_subject=max(per),
                            mean_p_on_positives=p[y == 1].mean()))
            scores = {"confidence": -np.abs(g.p - 0.5), "disagreement": g.sd}
            for cov in (0.9, 0.8, 0.7):
                def evaluate(keep):
                    yk, pk = y[keep], p[keep]
                    return np.array([np.mean((pk - yk) ** 2), yk.sum() / y.sum(),
                                     average_precision_score(yk, pk) / yk.mean() if yk.any() else np.nan])
                size = g.groupby("subjectID").size()
                for rule in ("confidence", "disagreement", "random"):
                    vals = []
                    for _ in range(200 if rule == "random" else 1):
                        u = pd.Series(rng.random(len(g)), index=g.index) if rule == "random" else scores[rule]
                        rank = u.groupby(g.subjectID).rank(method="first")   # low = most certain
                        vals.append(evaluate((rank <= np.ceil(cov * g.subjectID.map(size))).to_numpy()))
                    b, pos, lift = np.nanmean(vals, axis=0)
                    sel.append(dict(dataset=name, horizon_s=h, coverage=cov, rule=rule, brier=b,
                                    positives_kept=pos, auprc_over_prevalence=lift))
    C, S = pd.DataFrame(cal).round(4), pd.DataFrame(sel).round(4)

    task, per_task = [], []
    for h, g in f.groupby("horizon_s"):
        w = g.groupby(["subjectID", "key", "taskID"], sort=False).agg(p=("p", "mean"), label=("label", "first")).reset_index()
        base = np.zeros(len(w))
        for s in w.subjectID.unique():
            rate = w[w.subjectID != s].groupby("taskID").label.mean()
            base[w.subjectID == s] = w.loc[w.subjectID == s, "taskID"].map(rate).fillna(0)
        within, weights = [], []
        for tid, x in w.groupby("taskID"):
            ok = 0 < x.label.sum() < len(x)
            a = roc_auc_score(x.label, x.p) if ok else np.nan
            per_task.append(dict(horizon_s=h, task=tid, windows=len(x), positives=int(x.label.sum()),
                                 auroc_within_task=a))
            if ok:
                within.append(a); weights.append(x.label.sum())
        task.append(dict(horizon_s=h, auroc_model=roc_auc_score(w.label, w.p),
                         auroc_task_only=roc_auc_score(w.label, base),
                         auroc_model_within_task=np.average(within, weights=weights)))
    T, PT = pd.DataFrame(task).round(3), pd.DataFrame(per_task).round(3)
    C.to_csv(f"{OUT}_calibration.csv", index=False); S.to_csv(f"{OUT}_selective.csv", index=False)
    PT.to_csv(f"{OUT}_tasks.csv", index=False)
    Path(f"{OUT}.md").write_text(
        f"# Calibration, abstention and task analysis\nScript `scripts/{Path(__file__).name}` (method in docstring).\n\n"
        f"## Calibration of the ensemble\n{md(C)}\n\n## Selective prediction\n{md(S)}\n\n"
        f"## FoG-STAR: task identity\n{md(T)}\n\n{md(PT)}\n", encoding="utf-8")
    print(C.to_string(index=False)); print(S[S.coverage == 0.8].to_string(index=False)); print(T.to_string(index=False)); print(PT[PT.horizon_s == 2].to_string(index=False))


if __name__ == "__main__":
    main()
