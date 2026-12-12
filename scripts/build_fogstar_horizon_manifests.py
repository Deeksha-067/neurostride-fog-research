from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\deeks\parkinsons-fog-research")
SRC = ROOT / "data/raw/fogstar/sensor_data.csv"
OUT = ROOT / "reports"
STAMP = "20261128"
HORIZONS = (1, 2, 3)
OBS_SECONDS = 3.0
STRIDE_SECONDS = 1.0
POST_EVENT_GUARD_SECONDS = 3.0
RATIO = 3
SEED = 20261128

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

if not SRC.exists():
    raise FileNotFoundError(SRC)

df = pd.read_csv(SRC)
required = {"timestamp", "fog", "subjectID", "sessionID", "taskID"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

sensor_cols = [c for c in df.columns if any(
    c.startswith(p) for p in ("ankleL_", "ankleR_", "back_", "wrist_")
)]
if len(sensor_cols) != 24:
    raise ValueError(f"Expected 24 IMU channels; found {len(sensor_cols)}")

df["_row_id"] = np.arange(len(df), dtype=np.int64)
df["fog"] = pd.to_numeric(df["fog"], errors="raise").astype(int)
if not set(df["fog"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected FoG label values")

all_rows = []
group_cols = ["subjectID", "sessionID", "taskID"]

for keys, g in df.groupby(group_cols, sort=True):
    g = g.sort_values("timestamp").reset_index(drop=True)
    t = g["timestamp"].to_numpy(dtype=float)
    y = g["fog"].to_numpy(dtype=int)
    if len(g) < 2:
        continue

    dt = np.diff(t)
    med_dt = float(np.median(dt[dt > 0]))
    if not np.isfinite(med_dt) or med_dt <= 0:
        continue

    # Identify the end of the most recent FoG-labelled sample.
    fog_positions = np.flatnonzero(y == 1)
    last_fog_ptr = 0
    last_fog_time = -np.inf

    anchor_times = np.arange(
        t[0] + OBS_SECONDS,
        t[-1] - max(HORIZONS) + 1e-9,
        STRIDE_SECONDS
    )

    for anchor in anchor_times:
        end = int(np.searchsorted(t, anchor, side="right") - 1)
        if end < 0:
            continue
        end_time = t[end]

        while (last_fog_ptr < len(fog_positions)
               and fog_positions[last_fog_ptr] <= end):
            last_fog_time = t[fog_positions[last_fog_ptr]]
            last_fog_ptr += 1

        # Avoid post-event recovery/transition windows.
        if end_time - last_fog_time <= POST_EVENT_GUARD_SECONDS:
            continue

        start = int(np.searchsorted(t, end_time - OBS_SECONDS, side="left"))
        if start >= end or t[end] - t[start] < OBS_SECONDS - 1.5 * med_dt:
            continue

        obs_y = y[start:end + 1]
        if np.any(obs_y != 0):
            continue

        # Require a continuous observation interval.
        obs_t = t[start:end + 1]
        if len(obs_t) < 2 or np.max(np.diff(obs_t)) > 1.5 * med_dt:
            continue

        for h in HORIZONS:
            future_end = end_time + h
            stop = int(np.searchsorted(t, future_end, side="right") - 1)
            if stop <= end or t[stop] < future_end - 1.5 * med_dt:
                continue

            segment_t = t[end:stop + 1]
            if len(segment_t) < 2 or np.max(np.diff(segment_t)) > 1.5 * med_dt:
                continue

            future_y = y[end + 1:stop + 1]
            label = int(np.any(future_y == 1))
            onset_time = None
            if label:
                onset_pos = end + 1 + int(np.flatnonzero(future_y == 1)[0])
                onset_time = float(t[onset_pos])

            obs_sensor = g.loc[start:end, sensor_cols]
            missing_pct = float(obs_sensor.isna().to_numpy().mean() * 100.0)

            all_rows.append({
                "horizon_s": h,
                "subjectID": keys[0],
                "sessionID": keys[1],
                "taskID": keys[2],
                "label": label,
                "anchor_timestamp": float(end_time),
                "future_fog_onset_timestamp": onset_time,
                "source_start_row": int(g.loc[start, "_row_id"]),
                "source_end_row": int(g.loc[end, "_row_id"]),
                "observation_missing_pct": missing_pct,
            })

if not all_rows:
    raise RuntimeError("No eligible windows generated")

cand = pd.DataFrame(all_rows)
rng = np.random.default_rng(SEED)
summary = []

for h in HORIZONS:
    part = cand[cand.horizon_s == h].copy().reset_index(drop=True)
    candidate_path = OUT / f"fogstar_h{h}s_continuous_candidates_{STAMP}.csv"
    part.to_csv(candidate_path, index=False)

    fold_rows = []
    for fold, heldout in enumerate(sorted(df["subjectID"].unique()), start=1):
        train = part[part.subjectID != heldout]
        test = part[part.subjectID == heldout]

        pos = train[train.label == 1].copy()
        neg = train[train.label == 0].copy()
        max_neg = RATIO * len(pos)

        # Deterministic stratified negative sampling by subject/task.
        chosen_parts = []
        if max_neg > 0 and len(neg):
            strata = list(neg.groupby(["subjectID", "taskID"], sort=True))
            weights = np.array([len(x) for _, x in strata], dtype=float)
            quotas = np.floor(max_neg * weights / weights.sum()).astype(int)
            remainder = max_neg - int(quotas.sum())
            for i in np.argsort(-(max_neg * weights / weights.sum() - quotas))[:remainder]:
                quotas[i] += 1
            for (key, group), quota in zip(strata, quotas):
                if quota > 0:
                    chosen_parts.append(group.sample(
                        n=min(int(quota), len(group)),
                        random_state=SEED + fold + h
                    ))
        sampled_neg = (
            pd.concat(chosen_parts, ignore_index=True)
            if chosen_parts else neg.iloc[0:0].copy()
        )

        train_part = pd.concat([pos, sampled_neg], ignore_index=True)
        train_part["fold"] = fold
        train_part["heldout_subject"] = heldout
        train_part["partition"] = "TRAIN"
        train_part["negative_sampled"] = train_part.label.eq(0)

        test_part = test.copy()
        test_part["fold"] = fold
        test_part["heldout_subject"] = heldout
        test_part["partition"] = "TEST"
        test_part["negative_sampled"] = False

        fold_rows.extend([train_part, test_part])

    manifest = pd.concat(fold_rows, ignore_index=True)
    manifest_path = OUT / f"fogstar_h{h}s_loso_manifest_{STAMP}.csv"
    manifest.to_csv(manifest_path, index=False)

    test_counts = manifest[manifest.partition == "TEST"].groupby("label").size().to_dict()
    train_counts = manifest[manifest.partition == "TRAIN"].groupby("label").size().to_dict()
    summary.append({
        "horizon_s": h,
        "candidate_windows": len(part),
        "positive_candidates": int((part.label == 1).sum()),
        "negative_candidates": int((part.label == 0).sum()),
        "folds": int(manifest.fold.nunique()),
        "test_rows_all_folds": int((manifest.partition == "TEST").sum()),
        "train_positive_rows_all_folds": int(train_counts.get(1, 0)),
        "train_negative_rows_all_folds": int(train_counts.get(0, 0)),
        "test_positive_rows_all_folds": int(test_counts.get(1, 0)),
        "test_negative_rows_all_folds": int(test_counts.get(0, 0)),
        "candidate_sha256": sha(candidate_path),
        "manifest_sha256": sha(manifest_path),
    })

report = OUT / f"fogstar_horizon_manifest_summary_{STAMP}.json"
report.write_text(json.dumps({
    "observation_seconds": OBS_SECONDS,
    "stride_seconds": STRIDE_SECONDS,
    "post_event_guard_seconds": POST_EVENT_GUARD_SECONDS,
    "training_negative_positive_max_ratio": RATIO,
    "test_stream": "complete; no negative downsampling",
    "horizons": summary
}, indent=2), encoding="utf-8")

ledger = OUT / f"fogstar_horizon_manifest_sha256_{STAMP}.txt"
files = [SRC, Path(__file__), report]
for h in HORIZONS:
    files += [
        OUT / f"fogstar_h{h}s_continuous_candidates_{STAMP}.csv",
        OUT / f"fogstar_h{h}s_loso_manifest_{STAMP}.csv"
    ]
ledger.write_text(
    "\n".join(f"{sha(p)}  {p}" for p in files) + "\n",
    encoding="utf-8"
)

for x in summary:
    print(
        f"H{x['horizon_s']}: CANDIDATES={x['candidate_windows']} "
        f"POS={x['positive_candidates']} NEG={x['negative_candidates']} "
        f"FOLDS={x['folds']} | TEST_FULL=YES"
    )
print("MANIFESTS=CREATED | SHA256=RECORDED")
