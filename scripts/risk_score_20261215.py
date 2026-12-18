"""Can the same signals flag a HIGH-RISK PERIOD (a freeze begins within the next W seconds)?

FIXED BEFORE RUNNING
  Target: window label = 1 if a FoG onset falls in (anchor, anchor + W], W = 10, 20, 30 s. Windows are the
          existing 3 s candidates; those whose next W seconds run past the end of the recording are dropped.
  Model:  LR + HGB + RF averaged on 3 s richer features + 15 s history + movement context (the "context"
          arm of long_history_context). Leave-one-subject-out, 3:1 negative sampling, one seed.
  Baselines (trained the same way, only on training participants):
          movement  logistic regression on the window's trunk/back acceleration SD
          task      FoG-STAR only: share of positive windows per task among training participants
  PRIMARY: per-participant AUPRC, model minus movement baseline, paired bootstrap over participants,
          6 cells (2 datasets x 3 W). "Useful" only if an interval is above zero.
  SECONDARY: model minus task baseline (FoG-STAR); the same comparison restricted to windows with no
          FoG in the previous 30 s (otherwise "a freeze just happened" can drive the score);
          AUROC; alarm-level sensitivity at 5, 10, 30 false alarms per hour (episodes merged within 3 s;
          detection = episode starts in [onset - W, onset]; threshold swept on test data for all
          scores alike) next to the chance level 1 - exp(-rate * W / 3600).
"""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from run_fogstar_v4_fa_capped_20261212 import ROOT, R, make_model
from daphnet_missed_event_analysis_20261212 import RAW, raw_events
from richer_features_model_20261214 import extract, curve
from long_history_context_20261214 import long_features

OUT = R / "risk_score_20261215"
SEED, B, WS = 20261215, 4000, (10, 20, 30)


def load(name):
    """candidate frame c (subjectID, rec, t, label_h1, source rows), features X, movement m,
    events {rec: onset seconds}, intervals {rec: [(on, off)]}, rec_end {rec: seconds}"""
    iv, end = {}, {}
    if name == "Daphnet":
        c = pd.read_csv(R / "daphnet_h1s_continuous_candidates_20261129_095454.csv")
        c["rec"], c["t"] = c.recording, c.anchor_timestamp_ms / 1000
        raw, X, m = {}, [], []
        for r in c.rec.unique():
            a = np.loadtxt(RAW / f"{r}.txt")
            raw[r] = [np.linalg.norm(a[:, i:i + 3], axis=1) / 1000 for i in (1, 4, 7)]
            end[r] = a[-1, 0] / 1000
            iv[r] = [(e["onset_ms"] / 1000, e["onset_ms"] / 1000 + e["duration_s"]) for e in raw_events(r)]
        for r in c.itertuples():
            X.append(extract(raw[r.rec], r.source_start_row, r.source_end_row, 64.0))
            m.append(raw[r.rec][2][r.source_start_row:r.source_end_row + 1].std())
        sensors = None
    else:
        c = pd.read_csv(R / "fogstar_h1s_continuous_candidates_20261128.csv")
        c["rec"] = c.subjectID.astype(str) + "-" + c.sessionID.astype(str) + "-" + c.taskID.astype(str)
        c["t"] = c.anchor_timestamp
        src = pd.read_csv(ROOT / "data/raw/fogstar/sensor_data.csv")
        sig = [np.linalg.norm(src[[f"{s}_{k}_{a}" for a in "xyz"]].to_numpy(float), axis=1)
               for s in ("ankleL", "ankleR", "back", "wrist") for k in ("acc", "gyro")]
        for key, g in src.groupby(["subjectID", "sessionID", "taskID"]):
            r = "-".join(map(str, key))
            f, t = g.fog.to_numpy(int), g.timestamp.to_numpy()
            on = np.flatnonzero((f == 1) & np.r_[True, f[:-1] == 0])
            off = np.flatnonzero((f == 1) & np.r_[f[1:] == 0, True])
            iv[r] = [(t[a], t[b]) for a, b in zip(on, off)]
            end[r] = t[-1]
        X = [extract(sig, r.source_start_row, r.source_end_row, 60.0) for r in c.itertuples()]
        m = [np.nanstd(sig[4][r.source_start_row:r.source_end_row + 1]) for r in c.itertuples()]
    H, C = long_features(name, c)
    m = np.array(m, float)
    m[~np.isfinite(m)] = np.nanmedian(m)     # sensor missing: use the typical value (no labels used)
    return c, np.hstack([np.array(X, float), H, C]), m, iv, end


def main():
    if Path(f"{OUT}.md").exists():
        raise SystemExit("Refusing to overwrite")
    rng = np.random.default_rng(SEED)
    W_rows, E_rows, P = [], [], []
    for name in ("Daphnet", "FoG-STAR"):
        part = Path(f"{OUT}_{name}_part.pkl")        # finished datasets are reused if the run is restarted
        if part.exists():
            w_, e_, p_ = pickle.loads(part.read_bytes())
            W_rows += w_; E_rows += e_; P += p_
            continue
        n0 = (len(W_rows), len(E_rows), len(P))
        c0, X0, m0, iv, end = load(name)
        end = (c0.groupby("rec").t.max() + 1).to_dict()   # labelled extent of each recording
        onsets = {r: np.array([a for a, _ in v]) for r, v in iv.items()}
        since = np.array([min([t - b for a, b in iv[r] if b <= t] or [np.inf]) for r, t in zip(c0.rec, c0.t)])
        for w in WS:
            keep = np.array([t + w <= end[r] for r, t in zip(c0.rec, c0.t)])
            c, X, m = c0[keep].copy().reset_index(drop=True), X0[keep], m0[keep]
            y = np.array([int(np.any((onsets[r] > t) & (onsets[r] <= t + w))) for r, t in zip(c.rec, c.t)])
            c["label"], c["recent"] = y, since[keep] < 30
            subj = c.subjectID.to_numpy()
            for col in ("model", "movement", "task"):
                c[col] = 0.0
            for s in pd.unique(subj):
                te = subj == s
                pos, neg = np.flatnonzero(~te & (y == 1)), np.flatnonzero(~te & (y == 0))
                idx = np.concatenate([pos, rng.choice(neg, min(len(neg), 3 * len(pos)), replace=False)])
                c.loc[te, "model"] = np.mean([make_model(k).fit(X[idx], y[idx]).predict_proba(X[te])[:, 1]
                                              for k in ("LR", "HGB", "RF")], axis=0)
                lm = LogisticRegression(max_iter=1000).fit(np.log(m[idx] + 1e-4)[:, None], y[idx])
                c.loc[te, "movement"] = lm.predict_proba(np.log(m[te] + 1e-4)[:, None])[:, 1]
                if name == "FoG-STAR":
                    rate = pd.Series(y[~te]).groupby(c.taskID.to_numpy()[~te]).mean()
                    c.loc[te, "task"] = c.taskID[te].map(rate).fillna(y[~te].mean()).to_numpy()
            scores = ["model", "movement"] + (["task"] if name == "FoG-STAR" else [])
            per = {k: [] for k in ("prev", *[f"{f}_{s}" for f in ("ap", "au", "apq") for s in scores])}
            for s, g in c.groupby("subjectID"):
                if not 0 < g.label.sum() < len(g):
                    continue
                per["prev"].append(g.label.mean())
                q = g[~g.recent]
                for k in scores:
                    per[f"ap_{k}"].append(average_precision_score(g.label, g[k]))
                    per[f"au_{k}"].append(roc_auc_score(g.label, g[k]))
                    per[f"apq_{k}"].append(average_precision_score(q.label, q[k]) if 0 < q.label.sum() < len(q) else np.nan)
            per = {k: np.array(v) for k, v in per.items()}
            boot = rng.integers(0, len(per["prev"]), (B, len(per["prev"])))

            def ci(v):
                v = np.where(np.isnan(v), np.nanmean(v), v)
                lo, hi = np.quantile(v[boot].mean(1), [.025, .975])
                return f"{v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
            row = {"dataset": name, "W": w, "subjects": len(per["prev"]), "windows": len(c),
                   "positive share": round(float(c.label.mean()), 3), "recent-FoG share": round(float(c.recent.mean()), 3),
                   "AUPRC model": round(per["ap_model"].mean(), 3), "AUPRC movement": round(per["ap_movement"].mean(), 3),
                   "model-movement": ci(per["ap_model"] - per["ap_movement"]),
                   "AUROC model": round(per["au_model"].mean(), 3), "AUROC movement": round(per["au_movement"].mean(), 3),
                   "no-recent model-movement": ci(per["apq_model"] - per["apq_movement"])}
            if name == "FoG-STAR":
                row["AUPRC task"] = round(per["ap_task"].mean(), 3)
                row["model-task"] = ci(per["ap_model"] - per["ap_task"])
            W_rows.append(row)
            ev = {k: curve(c, k, onsets, float(w)) for k in scores}
            for rate in (5, 10, 30):
                E_rows.append({"dataset": name, "W": w, "fa_per_h": rate,
                               "chance": round(1 - np.exp(-rate * w / 3600), 3),
                               **{k: round(ev[k][rate], 3) for k in scores}})
            P.append(c[["subjectID", "rec", "t", "label", "recent", *scores]].assign(dataset=name, W=w))
            print(name, w, row, flush=True)
        part.write_bytes(pickle.dumps((W_rows[n0[0]:], E_rows[n0[1]:], P[n0[2]:])))
    pd.concat(P).to_csv(f"{OUT}_predictions.csv", index=False)
    for name in ("Daphnet", "FoG-STAR"):
        Path(f"{OUT}_{name}_part.pkl").unlink(missing_ok=True)
    Wd, Ed = pd.DataFrame(W_rows), pd.DataFrame(E_rows)

    def md(x):
        return "\n".join(["| " + " | ".join(map(str, x.columns)) + " |", "|" + "---|" * len(x.columns)] +
                         ["| " + " | ".join(str(v) for v in r) + " |" for r in x.itertuples(index=False)])
    Path(f"{OUT}.md").write_text(
        f"# Risk-score target (freeze begins within W seconds)\nScript `scripts/{Path(__file__).name}` (plan fixed in docstring).\n\n"
        f"## Per-participant AUPRC (differences with 95% intervals)\n{md(Wd)}\n\n## Alarm-level sensitivity\n{md(Ed)}\n", encoding="utf-8")
    print(md(Wd)); print(md(Ed))


if __name__ == "__main__":
    main()
