"""Graphical abstract (assets/graphical_abstract.{png,svg,pdf}). Bar values are read from reports/."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
INK, MUTED, BLUE, GRAY, RED, AMBER, LINE, PANEL = (
    "#0f1b2d", "#4a5670", "#2a78d6", "#a7a9b0", "#d64545", "#c77f0a", "#d3dbe9", "#f5f7fb")
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "svg.fonttype": "path", "pdf.fonttype": 42})

fig = plt.figure(figsize=(16, 9), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1600)
ax.set_ylim(900, 0)
ax.axis("off")


def text(x, y, s, size=15, color=INK, weight="normal", ha="left"):
    ax.text(x, y, s, fontsize=size * .72, color=color, fontweight=weight, ha=ha, va="baseline")


def box(x, y, w, h, fc=PANEL, ec=LINE, r=12, lw=1.2):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw))


def arrow(a, b, color=BLUE):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=18, color=color, lw=2.2, shrinkA=0, shrinkB=0))


def rect(x, y, w, h, fc):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="none"))


def step(x, y, n, title):
    ax.add_patch(Circle((x + 30, y + 30), 15, fc=BLUE, ec="none"))
    text(x + 30, y + 36, str(n), 17, "white", "bold", "center")
    text(x + 54, y + 37, title, 19, INK, "bold")


# ---------------- title
text(30, 50, "NeuroStride: can a wearable sensor warn of a freezing-of-gait episode before it starts?", 32, INK, "bold")
text(30, 86, "Parkinson's disease  |  prediction tested on people the model never saw  |  retrospective analysis of public recordings, not a device or clinical trial", 17, MUTED)

# ---------------- 1 question
Y, H = 108, 372
box(30, Y, 370, H)
step(30, Y, 1, "The prediction task")
base = 232
xs = [52 + i * 6 for i in range(50)]
ax.plot(xs, [base - (20 if i % 6 == 2 else -12 if i % 6 == 3 else 0) for i in range(50)], color=INK, lw=1.6)
rect(164, 196, 102, 68, "#2a78d633")
rect(266, 196, 78, 68, "#c77f0a33")
ax.plot([344, 344], [186, 272], color=RED, lw=3)
ax.plot([344, 384], [base, base], color=RED, lw=2.5)
text(215, 286, "3 s of sensor", 14, BLUE, "bold", "center")
text(215, 303, "signal (input)", 14, BLUE, "bold", "center")
text(305, 286, "1, 2 or 3 s", 14, AMBER, "bold", "center")
text(305, 303, "ahead", 14, AMBER, "bold", "center")
text(350, 184, "freeze starts", 14, RED, "bold", "right")
text(52, 340, "Freezing of gait: the person suddenly", 15)
text(52, 362, "cannot step forward.", 15)
text(52, 398, "Question: does a freeze start within the", 15, INK, "bold")
text(52, 420, "next 1 to 3 s? A warning could trigger", 15, INK, "bold")
text(52, 442, "a cue (not tested here).", 15, INK, "bold")

# ---------------- 2 data
box(430, Y, 370, H)
step(430, Y, 2, "Two datasets, never merged")


def person(cx, top, dots):
    ax.add_patch(Circle((cx, top + 12), 11, fc="none", ec=MUTED, lw=2))
    for seg in (((0, 23), (0, 82)), ((0, 36), (-24, 74)), ((0, 36), (24, 74)), ((0, 82), (-18, 146)), ((0, 82), (18, 146))):
        ax.plot([cx + seg[0][0], cx + seg[1][0]], [top + seg[0][1], top + seg[1][1]], color=MUTED, lw=2)
    for dx, dy in dots:
        ax.add_patch(Circle((cx + dx, top + dy), 6.5, fc=BLUE, ec="white", lw=1.2, zorder=5))


person(520, 168, [(0, 62), (-8, 105), (-16, 138)])          # trunk, thigh, ankle
person(710, 168, [(0, 52), (-21, 69), (-16, 138), (16, 138)])  # back, wrist, both ankles
for cx, name, n, lines in ((520, "Daphnet", "10 people", ("trunk, thigh, ankle", "accelerometers")),
                           (710, "FoG-STAR", "22 people", ("back, wrist, both ankles", "accelerometer + gyroscope"))):
    text(cx, 342, name, 17, INK, "bold", "center")
    text(cx, 364, n, 15, INK, "normal", "center")
    text(cx, 387, lines[0], 13.5, MUTED, "normal", "center")
    text(cx, 405, lines[1], 13.5, MUTED, "normal", "center")
ax.plot([615, 615], [180, 410], color=LINE, lw=1.5, ls="--")
text(615, 440, "Blue dots: sensor positions", 13.5, MUTED, ha="center")
text(615, 460, "Each dataset is trained and tested separately", 13.5, MUTED, ha="center")

# ---------------- 3 models
box(830, Y, 340, H)
step(830, Y, 3, "Models")
text(850, 180, "Original models", 16, INK, "bold")
text(850, 204, "Daphnet: 7 (logistic regression, random", 14)
text(850, 223, "forest, two gradient-boosting, 1D-CNN,", 14)
text(850, 242, "LSTM, CNN-LSTM)", 14)
text(850, 264, "FoG-STAR: 3 (logistic regression, random", 14)
text(850, 283, "forest, gradient boosting)", 14)
text(850, 322, "Four upgrades tried on both", 16, INK, "bold")
for i, s in enumerate(("Richer gait features", "Longer signal history", "Movement context", "1-D ConvNeXt, lower-back signal")):
    text(862, 346 + i * 21, "• " + s, 14)
box(850, 428, 300, 40, "white", BLUE, 8)
text(1000, 445, "Kaggle lower-back data: used only to", 12.5, BLUE, ha="center")
text(1000, 461, "pretrain one version of the ConvNeXt", 12.5, BLUE, ha="center")

# ---------------- 4 test
box(1200, Y, 370, H, "#eaf2fd", "#b7d0f0")
step(1200, Y, 4, "The strict test")
for i, (a, b) in enumerate((("Unseen person", "leave one participant out"),
                            ("Count freezes, not just windows", "warned before onset"),
                            ("Limit false alarms", "target: 1 per hour"),
                            ("Beat chance", "vs random or time-shifted alarms"),
                            ("Not just movement", "compare similar movement levels"))):
    y = 182 + i * 56
    ax.plot([1222, 1228, 1240], [y - 5, y + 2, y - 12], color=BLUE, lw=3)
    text(1252, y, a, 16, INK, "bold")
    text(1252, y + 21, b, 14, MUTED)

for x in (400, 800, 1170):
    arrow((x + 2, 294), (x + 28, 294))

# ---------------- findings
text(30, 524, "What we found", 24, INK, "bold")
P, PH, PW = 540, 262, 370
titles = (("Scores look better than chance", "Window-level average precision, 3 s ahead"),
          ("…but freezes are not warned", "At the 1 false alarm per hour target"),
          ("“Skip if unsure” backfires", "Pre-freeze windows kept, skipping 20% (mean)"),
          ("A longer horizon: unconfirmed", "New target: freeze within 10–30 s (Daphnet)"))
for i, (a, b) in enumerate(titles):
    x = 30 + i * 390
    box(x, P, PW, PH, "white")
    text(x + 18, P + 32, a, 18, INK, "bold")
    text(x + 18, P + 54, b, 13.5, MUTED)

# A: best model AUPRC vs prevalence, 3 s (reports/daphnet_consolidation, fogstar_v4_results)
for j, (name, model, prev) in enumerate((("Daphnet", .187, .054), ("FoG-STAR", .270, .125))):
    y = P + 82 + j * 70
    text(48, y + 14, name, 14, INK, "bold")
    for k, (v, c, lab) in enumerate(((model, BLUE, "best model"), (prev, GRAY, "chance level"))):
        rect(135, y + k * 26, v * 500, 20, c)
        text(141 + v * 500, y + 15 + k * 26, f"{v:.2f} {lab}", 13, MUTED)
text(48, P + 243, "Movement explains part of the score rise.", 14, AMBER, "bold")

# B: events
x = 420
for j, (name, num, total, note) in enumerate((("Daphnet", "≤ 2", "of 197 freezes", "best of 7 models, any horizon"),
                                              ("FoG-STAR", "≤ 1", "of 89–92 freezes", "best of 3 models, any horizon"))):
    y = P + 108 + j * 72
    text(x + 18, y, num, 40, RED, "bold")
    text(x + 100, y - 14, total, 17, INK, "bold")
    text(x + 100, y + 8, f"{name}, {note}", 13, MUTED)
text(x + 18, P + 243, "No result beat chance after correction.", 14, RED, "bold")

# C: abstention, mean over horizons
s = pd.read_csv(R / "uncertainty_abstention_task_20261214_selective.csv")
s = s[s.coverage == .8].groupby(["dataset", "rule"]).positives_kept.mean()
x = 810
for j, name in enumerate(("Daphnet", "FoG-STAR")):
    y = P + 82 + j * 70
    text(x + 18, y + 14, name, 14, INK, "bold")
    for k, (rule, c, lab) in enumerate((("confidence", AMBER, "skip least sure"), ("random", GRAY, "skip at random"))):
        v = s.loc[(name, rule)]
        rect(x + 105, y + k * 26, v * 130, 20, c)
        text(x + 111 + v * 130, y + 15 + k * 26, f"{v:.0%}  {lab}", 13, MUTED)
text(x + 18, P + 243, "It drops many of the windows that matter.", 14, AMBER, "bold")

# D: risk target
d = pd.read_csv(R / "risk_score_20261215_predictions.csv")
d = d[d.dataset == "Daphnet"]
x = 1200
base = P + 174
for i, w in enumerate((10, 20, 30)):
    for k, (col, c) in enumerate((("movement", GRAY), ("model", BLUE))):
        v = pd.Series([average_precision_score(g.label, g[col]) for _, g in d[d.W == w].groupby("subjectID") if g.label.any()]).mean()
        bx = x + 35 + i * 108 + k * 40
        rect(bx, base - v * 140, 36, v * 140, c)
        text(bx + 18, base - v * 140 - 5, f"{v:.2f}", 12.5, MUTED, ha="center")
    text(x + 73 + i * 108, base + 18, f"{w} s", 13, INK, ha="center")
rect(x + 18, P + 199, 12, 12, BLUE)
text(x + 36, P + 210, "model", 13, MUTED)
rect(x + 92, P + 199, 12, 12, GRAY)
text(x + 110, P + 210, "movement only (average precision)", 13, MUTED)
text(x + 18, P + 232, "Failed the pre-set significance rule (8 people);", 13, RED, "bold")
text(x + 18, P + 250, "no benefit on FoG-STAR.", 13, RED, "bold")

# ---------------- conclusion
box(30, 818, 1540, 66, INK, INK)
text(800, 846, "Main finding: detecting a freeze as it starts is more promising than predicting it; neither is yet reliable enough for use.", 19, "white", "bold", "center")
text(800, 872, "Follow-up detector, unseen people: window AUROC 0.91 / 0.87; 32% / 30% of freezes caught within 2 s (freeze index 7% / 6%; target 70%).", 16, "#c9d6ea", ha="center")

(ROOT / "assets").mkdir(exist_ok=True)
for ext in ("png", "svg", "pdf"):
    fig.savefig(ROOT / f"assets/graphical_abstract.{ext}", dpi=200 if ext == "png" else 100)
