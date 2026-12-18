"""Figures (paper/figures) and demo replay (demo/) from saved predictions. No model is retrained.

DEMO SELECTION RULE (fixed before drawing): Daphnet participant whose per-participant AUPRC at
W = 10 s is the median of those with events (not the best one); that participant's recording with
the most freeze onsets. Alarm threshold: lowest giving at most 10 false alarms/hour over all
Daphnet (swept on test data, so illustrative only).
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from daphnet_missed_event_analysis_20261212 import RAW, raw_events

R = ROOT / "reports"
FIG, DEMO = ROOT / "paper/figures", ROOT / "demo"
BLUE, AQUA, GRAY, INK, MUTED, RED = "#2a78d6", "#1baf7a", "#9a9994", "#0b0b0b", "#52514e", "#e34948"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c3c2b7", "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "savefig.dpi": 200})


def per_subject_ap(d, col, label="label", sub="subjectID"):
    return pd.Series({s: average_precision_score(g[label], g[col]) for s, g in d.groupby(sub) if g[label].any()})


def fig_attempts():
    rich = pd.read_csv(R / "richer_features_20261214_predictions.csv")
    longh = pd.read_csv(R / "long_history_context_20261214_predictions.csv")
    cnn = pd.read_csv(ROOT / "outputs/convnext_laptop_20261214/predictions.csv")
    names = ["Existing models", "Richer features", "+ longer history", "+ movement context",
             "ConvNeXt (scratch)", "ConvNeXt (pretrained)"]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharey=True, sharex=True)
    for row, ds in zip(axes, ("Daphnet", "FoG-STAR")):
        for ax, h in zip(row, (1, 2, 3)):
            a = rich[(rich.dataset == ds) & (rich.horizon_s == h)]
            b = longh[(longh.dataset == ds) & (longh.horizon_s == h)]
            v = [per_subject_ap(a, "old").mean(), per_subject_ap(a, "new").mean(),
                 per_subject_ap(b, "hist").mean(), per_subject_ap(b, "context").mean()]
            for arm in ("scratch", "pretrained"):
                c = cnn[(cnn.dataset == ds) & (cnn.horizon_s == h) & (cnn.arm == arm)]
                v.append(per_subject_ap(c, "p", sub="subject").mean())
            y = np.arange(len(v))[::-1]
            ax.barh(y, v, 0.65, color=[GRAY] + [BLUE] * 5)
            ax.axvline(v[0], color=GRAY, lw=1, ls="--")
            for yy, x in zip(y, v):
                ax.text(x + .005, yy, f"{x:.2f}", va="center", fontsize=7, color=MUTED)
            ax.set_yticks(y, names)
            ax.set_title(f"{ds}, {h} s ahead", fontsize=9)
            ax.set_xlim(0, 0.37)
    fig.supxlabel("Mean per-participant average precision (higher is better)", fontsize=9, color=MUTED)
    fig.suptitle("No attempted improvement beat the existing models (grey)", x=.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_attempts.png")
    plt.close(fig)


def fig_events():
    """sensitivity vs false alarms per hour, existing models, same rules as richer_features curve()"""
    rich = pd.read_csv(R / "richer_features_20261214_predictions.csv")
    rates = np.array([1, 2, 5, 10, 20, 30, 60, 120])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, ds in zip(axes, ("Daphnet", "FoG-STAR")):
        for h, col in zip((1, 3), (BLUE, AQUA)):
            c = rich[(rich.dataset == ds) & (rich.horizon_s == h)]
            groups = []
            for rec, g in c.groupby("rec"):
                g = g.sort_values("t")
                t = g.t.to_numpy()
                if ds == "Daphnet":
                    on = np.array([e["onset_ms"] / 1000 for e in raw_events(rec)])
                else:
                    f = pd.read_csv(R / f"fogstar_h{h}s_continuous_candidates_20261128.csv")
                    key = f.subjectID.astype(str) + "-" + f.sessionID.astype(str) + "-" + f.taskID.astype(str)
                    on = np.unique(f.loc[(key == rec) & (f.label == 1), "future_fog_onset_timestamp"].dropna())
                on = np.array([o for o in on if np.any((t <= o) & (t >= o - h))])
                groups.append((t, g.old.to_numpy(), on))
            E = sum(len(o) for *_, o in groups)
            pts = []
            for thr in np.unique(np.quantile(c.old, 1 - np.logspace(-4, 0, 160))):
                det = fa = 0
                for t, s, on in groups:
                    idx = np.flatnonzero(s >= thr)
                    if not len(idx):
                        continue
                    starts = t[idx][np.r_[True, np.diff(t[idx]) > 3.0]]
                    used = np.zeros(len(starts), bool)
                    for o in on:
                        k = np.flatnonzero(~used & (starts >= o - h) & (starts <= o))
                        if len(k):
                            used[k[-1]] = True
                            det += 1
                    fa += (~used).sum()
                pts.append((fa / (len(c) / 3600), det / E))
            v = [max([s for f_, s in pts if f_ <= r], default=0) * 100 for r in rates]
            ax.plot(rates, v, "-o", color=col, lw=2, ms=5, label=f"{h} s ahead ({E} events)")
        ax.set_xscale("log")
        ax.set_xticks(rates, rates)
        ax.set_title(ds, fontsize=9)
        ax.set_xlabel("False alarms per hour allowed")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", color="#e6e5de", lw=.6)
    axes[0].set_ylabel("Freezes warned of (%)")
    axes[0].set_ylim(0, 100)
    fig.suptitle("Few freezes are warned of at tolerable false-alarm rates", x=.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_events.png")
    plt.close(fig)


def fig_risk():
    d = pd.read_csv(R / "risk_score_20261215_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, ds in zip(axes, ("Daphnet", "FoG-STAR")):
        x = np.arange(3)
        for off, col, color, name in ((-.19, "movement", GRAY, "Movement only"), (.19, "model", BLUE, "Model")):
            per = [per_subject_ap(d[(d.dataset == ds) & (d.W == w)], col) for w in (10, 20, 30)]
            ax.bar(x + off, [p.mean() for p in per], .36, color=color, label=name)
            for i, p in enumerate(per):
                ax.scatter(np.full(len(p), i + off), p, s=8, color=INK, alpha=.35, zorder=3)
        ax.set_xticks(x, [f"within {w} s" for w in (10, 20, 30)])
        ax.set_title(ds, fontsize=9)
        ax.set_ylim(0, 1.04)
    axes[0].set_ylabel("Average precision per participant")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Risk-period target: a Daphnet-only signal, not confirmed (dots are participants)", x=.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_risk.png")
    plt.close(fig)


def fig_abstention():
    s = pd.read_csv(R / "uncertainty_abstention_task_20261214_selective.csv")
    s = s[s.coverage == .8].groupby(["dataset", "rule"]).positives_kept.mean() * 100
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(2)
    for off, rule, color, name in ((-.26, "confidence", BLUE, "Drop least confident"),
                                   (0, "disagreement", AQUA, "Drop where models disagree"),
                                   (.26, "random", GRAY, "Drop at random")):
        v = [s.loc[(ds, rule)] for ds in ("Daphnet", "FoG-STAR")]
        ax.bar(x + off, v, .24, color=color, label=name)
        for i, val in enumerate(v):
            ax.text(i + off, val + 1.5, f"{val:.0f}%", ha="center", fontsize=8, color=MUTED)
    ax.set_xticks(x, ["Daphnet", "FoG-STAR"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Pre-freeze windows kept (%)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    ax.set_title("Abstaining on 20% of windows loses many pre-freeze windows (mean of 3 horizons)",
                 loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_abstention.png")
    plt.close(fig)


def demo():
    d = pd.read_csv(R / "risk_score_20261215_predictions.csv")
    d = d[(d.dataset == "Daphnet") & (d.W == 10)]
    ap = per_subject_ap(d, "model").sort_values()
    sub = ap.index[len(ap) // 2]
    onsets = {r: np.array([e["onset_ms"] / 1000 for e in raw_events(r)]) for r in d.rec.unique()}
    rec = max(d[d.subjectID == sub].rec.unique(), key=lambda r: len(onsets[r]))

    def alarms(g, thr):
        t = g.t.to_numpy()[g.model.to_numpy() >= thr]
        return t[np.r_[True, np.diff(t) > 3.0]] if len(t) else t

    for thr in np.unique(np.quantile(d.model, np.linspace(.5, 1, 301))):  # ascending: first within the cap
        fa = sum(sum(not np.any((onsets[r] >= a) & (onsets[r] <= a + 10)) for a in alarms(g.sort_values("t"), thr))
                 for r, g in d.groupby("rec"))
        if fa / (len(d) / 3600) <= 10:
            break
    g = d[d.rec == rec].sort_values("t")
    raw = np.loadtxt(RAW / f"{rec}.txt")
    T = raw[:, 0] / 1000
    acc = np.linalg.norm(raw[:, 7:10], axis=1) / 1000
    al = alarms(g, thr)
    ev = onsets[rec][(onsets[rec] >= g.t.min()) & (onsets[rec] <= g.t.max() + 10)]
    hit = [np.any((al <= o) & (al >= o - 10)) for o in ev]
    true_al = [np.any((ev >= a) & (ev <= a + 10)) for a in al]
    t0 = g.t.min()
    dur = g.t.max() - t0

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, height_ratios=[1, 1.4], dpi=100)
    fig.suptitle(f"Replay of a recorded participant (Daphnet {sub}, not used in training this model)",
                 x=.01, ha="left", fontsize=10)

    def frame(i):
        now = t0 + dur * i / 119
        lo, hi = now - 100, now + 20
        for ax in (a1, a2):
            ax.clear()
            for o in ev[ev <= now]:
                ax.axvline(o, color=RED, lw=1.5)
        m = (T >= lo) & (T <= now)
        a1.plot(T[m][::4], acc[m][::4], color=GRAY, lw=.6)
        a1.set_ylim(0, 3)
        a1.set_ylabel("Trunk accel. (g)")
        s = g[(g.t >= lo) & (g.t <= now)]
        gap = np.r_[False, np.diff(s.t.to_numpy()) > 1.5]     # no windows during/after freezes: break the line
        a2.plot(np.insert(s.t.to_numpy(), np.flatnonzero(gap), np.nan), np.insert(s.model.to_numpy(), np.flatnonzero(gap), np.nan),
                color=BLUE, lw=1.8, marker=".", ms=3)
        a2.axhline(thr, color=MUTED, lw=.8, ls="--")
        for a, ok in zip(al, true_al):
            if a <= now:
                a2.plot(a, thr, "^", ms=9, color=AQUA if ok else "#eda100")
        a2.set_ylim(0, 1)
        a2.set_xlim(lo, hi)
        a2.set_ylabel("Risk score (10 s)")
        a2.set_xlabel("Time (s)")
        done = sum(h for o, h in zip(ev, hit) if o <= now)
        n = int((ev <= now).sum())
        false = sum(not ok for a, ok in zip(al, true_al) if a <= now)
        a1.set_title(f"freezes so far: {n}   warned in advance: {done}   missed: {n - done}   false alarms: {false}",
                     loc="left", fontsize=9)
        a2.text(.005, .97, "red line: freeze starts   green triangle: correct alarm   yellow: false alarm",
                transform=a2.transAxes, va="top", fontsize=7.5, color=MUTED)

    fig.tight_layout()
    anim = FuncAnimation(fig, frame, frames=120)
    anim.save(DEMO / "neurostride_replay.gif", writer=PillowWriter(fps=6), dpi=90)
    frame(119)
    fig.savefig(DEMO / "neurostride_replay_last_frame.png", dpi=110)
    info = (f"participant {sub}, recording {rec}, per-participant AUPRC {ap[sub]:.3f} (median of {len(ap)}), "
            f"threshold {thr:.3f}; freezes {len(ev)}, warned {sum(hit)}, alarms {len(al)}, "
            f"false {len(al) - sum(true_al)}, minutes {dur / 60:.1f}")
    print(info)
    (DEMO / "README.md").write_text(
        "# Demo: replay on a recorded participant\n\n![replay](neurostride_replay.gif)\n\n"
        "This is a **replay of recorded data**, not a live device and not a clinical tool. The risk score comes from "
        "a model that never saw this participant (leave-one-subject-out). It predicts \"a freeze starts within 10 s\". "
        "That result is **not confirmed** (see `reports/risk_score_checks_20261218.md`).\n\n"
        "Selection rule, fixed before drawing: the participant with the median score, not the best one. The alarm "
        "threshold (10 false alarms per hour over Daphnet) was set using test labels, so it is illustrative.\n\n"
        f"Details: {info}.\n\nGaps in the score line are stretches with no prediction window (during and just after freezes).\n\nRegenerate: `python scripts/make_figures_demo.py`\n", encoding="utf-8")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    DEMO.mkdir(exist_ok=True)
    for part in sys.argv[1:] or ["fig_attempts", "fig_events", "fig_risk", "fig_abstention", "demo"]:
        globals()[part]()
