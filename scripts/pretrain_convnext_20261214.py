"""1-D ConvNeXt for FoG onset prediction from the lower-back accelerometer, with and without pretraining.

FIXED BEFORE ANY TRAINING
  Input: 3 s at 64 Hz, channels = vertical-1, horizontal magnitude, total magnitude-1 (g).
  Arms: "scratch" = fit on the target dataset only; "pretrained" = same network and schedule, started
        from weights fitted to the Kaggle tlvmc FoG data (same label: onset within H, no FoG in window).
  Target evaluation: leave-one-subject-out on Daphnet and FoG-STAR, existing candidate windows,
        negatives 3:1, 3 seeds averaged, fixed epochs (no tuning on any test subject).
        CHANGE before any result: laptop CPU instead of GPU server, so 1 seed (--seeds 1).
  PRIMARY: per-subject AUPRC, pretrained minus the existing all-sensor baseline (paired bootstrap).
        "Better" only if the interval is above 0. pretrained minus scratch shows what pretraining adds.
  Known handicap: these arms use one sensor; the baselines use all sensors.
  Vertical axis is found from each recording's median (unlabelled, uses the whole recording).

MODES
  bundle    (laptop)      write targets.npz from the local raw data
  train     (GPU server)  --targets targets.npz --kaggle <folder with train/tdcsfog, train/defog> --out <dir>
                          add --smoke for a two-minute check
  evaluate  (laptop)      --predictions <dir>/predictions.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HZ, N = 64, 192
ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 3)


def channels(acc):
    """acc: (samples, 3) in g, one recording. Returns (3, samples)."""
    acc = pd.DataFrame(acc).interpolate(limit_direction="both").fillna(0.0).to_numpy()
    med = np.median(acc, axis=0)
    v = int(np.abs(med).argmax())
    vert = acc[:, v] * (1.0 if med[v] >= 0 else -1.0)
    horiz = np.linalg.norm(np.delete(acc, v, axis=1), axis=1)
    return np.stack([vert - 1, horiz, np.linalg.norm(acc, axis=1) - 1]).astype(np.float32)


def resample(c):
    x = np.linspace(0, 1, c.shape[1])
    return np.stack([np.interp(np.linspace(0, 1, N), x, row) for row in c]).astype(np.float32)


def bundle(out):
    r = ROOT / "reports"
    data = {}

    def add(name, h, c, X, key):
        tag = f"{name}|{h}"
        data[f"{tag}|X"] = np.stack(X)
        data[f"{tag}|y"] = c.label.to_numpy(np.int8)
        data[f"{tag}|subject"] = c.subjectID.astype(str).to_numpy(str)
        data[f"{tag}|key"] = key.astype(str).to_numpy(str)
        print(tag, len(c), "windows,", int(c.label.sum()), "positive", flush=True)

    raw = {}
    for h in (1, 2, 3):
        c = pd.read_csv(r / f"daphnet_h{h}s_continuous_candidates_20261129_095454.csv")
        X = []
        for row in c.itertuples():
            if row.recording not in raw:
                a = np.loadtxt(ROOT / f"data/raw/daphnet/dataset_fog_release/dataset/{row.recording}.txt")
                raw[row.recording] = channels(a[:, 7:10] / 1000.0)
            X.append(resample(raw[row.recording][:, row.source_start_row:row.source_end_row + 1]))
        add("Daphnet", h, c, X, c.candidate_id)

    src = pd.read_csv(ROOT / "data/raw/fogstar/sensor_data.csv")
    full = np.zeros((3, len(src)), np.float32)
    for _, idx in src.groupby(["subjectID", "sessionID", "taskID"]).indices.items():
        full[:, idx] = channels(src[["back_acc_x", "back_acc_y", "back_acc_z"]].to_numpy(float)[idx])
    for h in (1, 2, 3):
        c = pd.read_csv(r / f"fogstar_h{h}s_continuous_candidates_20261128.csv")
        X = [resample(full[:, a:b + 1]) for a, b in zip(c.source_start_row, c.source_end_row)]
        add("FoG-STAR", h, c, X, c.source_start_row.astype(str) + ":" + c.source_end_row.astype(str))
    np.savez_compressed(out, **data)
    print("wrote", out, round(Path(out).stat().st_size / 1e6, 1), "MB")


def kaggle_windows(folder, limit=None):
    """Onset-prediction windows from the Kaggle training files, one stride per second."""
    X = {h: [] for h in (1, 2, 3)}
    y = {h: [] for h in (1, 2, 3)}
    for sub, hz, scale in (("tdcsfog", 128, 1 / 9.80665), ("defog", 100, 1.0)):
        files = sorted((Path(folder) / "train" / sub).glob("*.csv"))[:limit]
        if not files:
            raise SystemExit(f"No files in {Path(folder) / 'train' / sub}")
        for f in files:
            d = pd.read_csv(f)
            sig = channels(d[["AccV", "AccML", "AccAP"]].to_numpy(float) * scale)
            fog = d[["StartHesitation", "Turn", "Walking"]].to_numpy().any(axis=1)
            ok = (d.Valid & d.Task).to_numpy(bool) if "Valid" in d else np.ones(len(d), bool)
            onset = np.flatnonzero(fog & ~np.r_[False, fog[:-1]])
            bad = np.r_[0, np.cumsum(~ok)]
            infog = np.r_[0, np.cumsum(fog)]
            win = 3 * hz
            for end in range(win, len(d), hz):
                start = end - win
                if infog[end] - infog[start]:
                    continue
                window = None
                for h in (1, 2, 3):
                    stop = end + h * hz
                    if stop > len(d) or bad[stop] - bad[start]:
                        continue
                    if window is None:
                        window = resample(sig[:, start:end])
                    X[h].append(window)
                    y[h].append(int(np.any((onset >= end) & (onset < stop))))
    return {h: (np.stack(X[h]), np.array(y[h], np.int8)) for h in (1, 2, 3)}


def network():
    from torch import nn

    class Norm(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.n = nn.LayerNorm(c)

        def forward(self, x):
            return self.n(x.transpose(1, 2)).transpose(1, 2)

    class Block(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.f = nn.Sequential(nn.Conv1d(c, c, 7, padding=3, groups=c), Norm(c),
                                   nn.Conv1d(c, 4 * c, 1), nn.GELU(), nn.Conv1d(4 * c, c, 1))

        def forward(self, x):
            return x + self.f(x)

    layers = [nn.Conv1d(3, 32, 4, stride=4), Norm(32), Block(32), Block(32),
              Norm(32), nn.Conv1d(32, 64, 2, stride=2), Block(64), Block(64),
              Norm(64), nn.Conv1d(64, 128, 2, stride=2), Block(128), Block(128),
              nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.LayerNorm(128), nn.Dropout(0.3), nn.Linear(128, 1)]
    return nn.Sequential(*layers)


def fit(X, y, seed, epochs, lr, device, start=None):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.concatenate([pos, rng.choice(neg, min(len(neg), 3 * len(pos)), replace=False)])
    Xt = torch.from_numpy(X[idx]).to(device)
    yt = torch.from_numpy(y[idx].astype(np.float32)).to(device)
    model = network().to(device)
    if start is not None:
        model.load_state_dict(start)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    loss = torch.nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for b in torch.randperm(len(idx), device=device).split(256):
            x = Xt[b] * (0.9 + 0.2 * torch.rand(len(b), 1, 1, device=device))
            opt.zero_grad()
            loss(model(x + 0.01 * torch.randn_like(x)).squeeze(1), yt[b]).backward()
            opt.step()
    return model.eval()


def predict(model, X, device):
    import torch
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(torch.from_numpy(X[i:i + 1024]).to(device))).cpu().numpy()[:, 0]
                               for i in range(0, len(X), 1024)])


def train(args):
    import torch
    out = Path(args.out)
    if (out / "predictions.csv").exists():
        raise SystemExit("Refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds, ep_pre, ep = ((1,), 1, 1) if args.smoke else (SEEDS[:args.seeds], 15, 20)
    parts = out / "parts"       # finished folds are reused if the run is restarted
    parts.mkdir(exist_ok=True)
    print("device", device, flush=True)
    data = np.load(args.targets)
    source = kaggle_windows(args.kaggle, 5 if args.smoke else None)
    rows = []
    for h in (1, 2, 3):
        Xs, ys = source[h]
        print(f"H{h} Kaggle: {len(ys)} windows, {int(ys.sum())} positive", flush=True)
        weights = {}
        for s in seeds:
            f = out / f"pretrained_h{h}_seed{s}.pt"
            if f.exists():
                weights[s] = torch.load(f, map_location=device)
            else:
                weights[s] = fit(Xs, ys, s, ep_pre, 1e-3, device).state_dict()
                torch.save(weights[s], f)
            print(f"H{h} pretraining seed {s} done", flush=True)
        for name in ("Daphnet", "FoG-STAR"):
            X, y = data[f"{name}|{h}|X"], data[f"{name}|{h}|y"]
            subj, key = data[f"{name}|{h}|subject"], data[f"{name}|{h}|key"]
            for held in (np.unique(subj)[:2] if args.smoke else np.unique(subj)):
                te = subj == held
                part = parts / f"h{h}_{name}_{held}.csv"
                if part.exists():
                    rows.append(pd.read_csv(part, dtype={"key": str, "subject": str}))
                    continue
                fold = []
                for arm in ("scratch", "pretrained"):
                    p = np.mean([predict(fit(X[~te], y[~te], s, ep, 5e-4, device,
                                             weights[s] if arm == "pretrained" else None), X[te], device)
                                 for s in seeds], axis=0)
                    fold.append(pd.DataFrame(dict(dataset=name, horizon_s=h, arm=arm, subject=held,
                                                  key=key[te], label=y[te], p=p)))
                rows.append(pd.concat(fold))
                rows[-1].to_csv(part, index=False)
                print(f"H{h} {name} subject {held} done", flush=True)
    pd.concat(rows).to_csv(out / ("predictions_smoke.csv" if args.smoke else "predictions.csv"), index=False)
    print("finished", flush=True)


def evaluate(args):
    from sklearn.metrics import average_precision_score
    report = ROOT / "reports/pretrain_convnext_20261214.md"
    if report.exists():
        raise SystemExit("Refusing to overwrite")
    d = pd.read_csv(args.predictions, dtype={"key": str, "subject": str})
    a = pd.read_csv(ROOT / "server_frozen/outer_test_predictions.csv").groupby(
        ["horizon_s", "candidate_id"]).calibrated_probability.mean()
    b = pd.read_csv(ROOT / "outputs/fogstar_v4_fa_capped_20261212T181340/outer_predictions.csv").groupby(
        ["horizon_s", "key"]).probability.mean()
    base = {"Daphnet": a, "FoG-STAR": b}
    rng = np.random.default_rng(20261214)
    lines = ["# Lower-back ConvNeXt, with and without Kaggle pretraining", "",
             "Plan fixed in the docstring of `scripts/pretrain_convnext_20261214.py`.", "",
             "| dataset | H | subjects | baseline | scratch | pretrained | pretrained - baseline (95%) | pretrained - scratch (95%) |",
             "|---|---|---|---|---|---|---|---|"]
    for (name, h), g in d.groupby(["dataset", "horizon_s"]):
        w = g.pivot_table(index=["subject", "key", "label"], columns="arm", values="p").reset_index()
        ref = base[name].loc[h]
        w["baseline"] = ref.loc[w.key.astype(ref.index.dtype)].to_numpy()
        m = np.array([[average_precision_score(q.label, q[c]) for c in ("baseline", "scratch", "pretrained")]
                      for _, q in w.groupby("subject") if 0 < q.label.sum() < len(q)])
        boot = rng.integers(0, len(m), (4000, len(m)))

        def ci(x):
            lo, hi = np.quantile(x[boot].mean(1), [.025, .975])
            return f"{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        lines.append(f"| {name} | {h} | {len(m)} | " + " | ".join(f"{v:.3f}" for v in m.mean(0)) +
                     f" | {ci(m[:, 2] - m[:, 0])} | {ci(m[:, 2] - m[:, 1])} |")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bundle", "train", "evaluate"])
    ap.add_argument("--targets", default=str(ROOT / "outputs/convnext_targets_20261214.npz"))
    ap.add_argument("--kaggle")
    ap.add_argument("--out")
    ap.add_argument("--predictions")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    if args.mode == "bundle":
        if Path(args.targets).exists():
            raise SystemExit("Refusing to overwrite")
        bundle(args.targets)
    elif args.mode == "train":
        train(args)
    else:
        evaluate(args)
