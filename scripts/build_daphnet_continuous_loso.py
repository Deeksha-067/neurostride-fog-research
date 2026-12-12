from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "daphnet" / "dataset_fog_release" / "dataset"
OUT = ROOT / "reports"
HORIZONS = (1, 2, 3)
OBS_MS = 3000.0
STRIDE_MS = 1000.0
GUARD_MS = 3000.0
RATIO = 3
SEED = 20261128
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 10)]

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read_recording(path):
    a = np.loadtxt(path, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim != 2 or a.shape[1] != 11:
        raise ValueError(f"{path.name}: expected 11 columns, got {a.shape}")
    if len(a) < 2 or not np.isfinite(a[:, 0]).all():
        raise ValueError(f"{path.name}: insufficient rows or invalid timestamps")
    t = a[:, 0]
    y_float = a[:, 10]
    if not np.isfinite(a[:, 1:]).all():
        raise ValueError(f"{path.name}: non-finite sensor or label values")
    if not np.all(np.isclose(y_float, np.round(y_float))):
        raise ValueError(f"{path.name}: non-integer annotation")
    y = np.round(y_float).astype(int)
    if not set(np.unique(y)).issubset({0, 1, 2}):
        raise ValueError(f"{path.name}: unexpected annotation values")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError(f"{path.name}: timestamps are not strictly increasing")
    med_dt = float(np.median(dt))
    if not np.isfinite(med_dt) or med_dt <= 0:
        raise ValueError(f"{path.name}: invalid median sampling interval")
    return t, a[:, 1:10], y, med_dt

def build_candidates(files):
    rows = []
    rejection = Counter()
    recording_audit = []
    for path in files:
        subject = path.stem[:3]
        recording = path.stem
        t, sensors, y, med_dt = read_recording(path)
        recording_audit.append({
            "recording": recording, "subject": subject, "samples": len(t),
            "median_interval_ms": med_dt,
            "annotation_0": int((y == 0).sum()),
            "annotation_1": int((y == 1).sum()),
            "annotation_2": int((y == 2).sum())
        })

        fog_pos = np.flatnonzero(y == 2)
        last_fog_ptr = -1
        last_fog_time = -np.inf
        anchors = np.arange(
            t[0] + OBS_MS,
            t[-1] - max(HORIZONS) * 1000.0 + 1e-9,
            STRIDE_MS
        )

        for anchor in anchors:
            end = int(np.searchsorted(t, anchor, side="right") - 1)
            if end < 1:
                rejection["invalid_anchor"] += 1
                continue
            end_time = float(t[end])

            while (last_fog_ptr + 1 < len(fog_pos)
                   and fog_pos[last_fog_ptr + 1] <= end):
                last_fog_ptr += 1
                last_fog_time = float(t[fog_pos[last_fog_ptr]])

            if end_time - last_fog_time <= GUARD_MS:
                rejection["post_event_guard"] += 1
                continue

            start = int(np.searchsorted(t, end_time - OBS_MS, side="left"))
            if start >= end or t[end] - t[start] < OBS_MS - 1.5 * med_dt:
                rejection["short_observation"] += 1
                continue

            obs_y = y[start:end + 1]
            if np.any(obs_y != 1):
                rejection["observation_annotation"] += 1
                continue

            accepted = True
            for h in HORIZONS:
                future_end = end_time + h * 1000.0
                stop = int(np.searchsorted(t, future_end, side="right") - 1)
                if stop <= end or t[stop] < future_end - 1.5 * med_dt:
                    rejection[f"H{h}_future_incomplete"] += 1
                    continue

                # Check continuity across the observation/future boundary too.
                segment_t = t[start:stop + 1]
                if len(segment_t) < 2 or np.max(np.diff(segment_t)) > 1.5 * med_dt:
                    rejection[f"H{h}_temporal_gap"] += 1
                    continue

                future_y = y[end + 1:stop + 1]
                if len(future_y) == 0:
                    rejection[f"H{h}_empty_future"] += 1
                    continue
                if np.any(future_y == 0):
                    rejection[f"H{h}_outside_experiment"] += 1
                    continue
                if not np.all(np.isin(future_y, [1, 2])):
                    rejection[f"H{h}_invalid_future_annotation"] += 1
                    continue

                label = int(np.any(future_y == 2))
                onset_time = None
                if label:
                    onset_idx = end + 1 + int(np.flatnonzero(future_y == 2)[0])
                    onset_time = float(t[onset_idx])

                obs_sensor = sensors[start:end + 1]
                rows.append({
                    "candidate_id": f"{recording}:{int(round(end_time))}:H{h}",
                    "recording": recording,
                    "subjectID": subject,
                    "horizon_s": h,
                    "label": label,
                    "anchor_timestamp_ms": end_time,
                    "future_end_timestamp_ms": future_end,
                    "future_fog_onset_timestamp_ms": onset_time,
                    "observation_start_timestamp_ms": float(t[start]),
                    "observation_end_timestamp_ms": end_time,
                    "source_start_row": start,
                    "source_end_row": end,
                    "observation_samples": end - start + 1,
                    "future_samples": len(future_y),
                    "observation_missing_pct": float(
                        np.isnan(obs_sensor).mean() * 100.0
                    )
                })

    return pd.DataFrame(rows), rejection, recording_audit

def allocate_negatives(neg, max_neg, fold, horizon):
    if max_neg <= 0 or len(neg) == 0:
        return neg.iloc[0:0].copy()

    strata = list(neg.groupby("recording", sort=True))
    weights = np.array([len(g) for _, g in strata], dtype=float)
    target = min(int(max_neg), len(neg))
    raw = target * weights / weights.sum()
    quotas = np.floor(raw).astype(int)
    remainder = target - int(quotas.sum())

    for i in np.argsort(-(raw - quotas))[:remainder]:
        quotas[i] += 1

    chosen = []
    for (recording, group), quota in zip(strata, quotas):
        n = min(int(quota), len(group))
        if n:
            chosen.append(group.sample(
                n=n, random_state=SEED + fold + horizon
            ))
    return pd.concat(chosen, ignore_index=True) if chosen else neg.iloc[0:0].copy()

def main():
    if not RAW.is_dir():
        raise FileNotFoundError(f"Daphnet raw directory missing: {RAW}")
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW.glob("S??R??.txt"))
    if len(files) != 17:
        raise RuntimeError(f"Expected 17 recordings; found {len(files)}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidates, rejection, recording_audit = build_candidates(files)
    if candidates.empty:
        raise RuntimeError("No eligible candidates generated.")
    if candidates.duplicated(["candidate_id"]).any():
        raise RuntimeError("Duplicate candidate IDs detected.")

    subjects = sorted(candidates.subjectID.unique())
    if len(subjects) != 10:
        raise RuntimeError(f"Expected 10 subjects; found {len(subjects)}")

    summary = []
    output_files = []
    for h in HORIZONS:
        part = candidates[candidates.horizon_s == h].copy().reset_index(drop=True)
        if part.empty:
            raise RuntimeError(f"No candidates for horizon {h}")
        candidate_path = OUT / f"daphnet_h{h}s_continuous_candidates_{stamp}.csv"
        manifest_path = OUT / f"daphnet_h{h}s_loso_manifest_{stamp}.csv"
        if candidate_path.exists() or manifest_path.exists():
            raise FileExistsError("Refusing to overwrite an existing output.")

        fold_parts = []
        for fold, heldout in enumerate(subjects, start=1):
            train = part[part.subjectID != heldout]
            test = part[part.subjectID == heldout]
            pos = train[train.label == 1].copy()
            neg = train[train.label == 0].copy()
            sampled_neg = allocate_negatives(neg, RATIO * len(pos), fold, h)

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
            fold_parts.extend([train_part, test_part])

        manifest = pd.concat(fold_parts, ignore_index=True)
        test = manifest[manifest.partition == "TEST"]
        if len(test) != len(part):
            raise RuntimeError(f"H{h}: test stream is not complete.")
        if test.candidate_id.nunique() != len(part):
            raise RuntimeError(f"H{h}: duplicate or missing held-out test candidates.")
        if not (test.subjectID == test.heldout_subject).all():
            raise RuntimeError(f"H{h}: subject leakage in test folds.")
        if manifest.loc[manifest.partition == "TEST", "negative_sampled"].any():
            raise RuntimeError(f"H{h}: test negatives were sampled.")
        train = manifest[manifest.partition == "TRAIN"]
        if len(train) and (train["subjectID"] == train["heldout_subject"]).any():
            raise RuntimeError(f"H{h}: held-out subject leaked into training.")

        part.to_csv(candidate_path, index=False)
        manifest.to_csv(manifest_path, index=False)
        output_files += [candidate_path, manifest_path]

        train_pos = int((train.label == 1).sum())
        train_neg = int((train.label == 0).sum())
        summary.append({
            "horizon_s": h,
            "candidates": len(part),
            "positive": int((part.label == 1).sum()),
            "negative": int((part.label == 0).sum()),
            "subjects": len(subjects),
            "folds": int(manifest.fold.nunique()),
            "test_rows_all_folds": len(test),
            "train_positive_rows_all_folds": train_pos,
            "train_negative_rows_all_folds": train_neg,
            "test_stream_complete": True,
            "test_negative_sampling": False,
            "candidate_sha256": sha(candidate_path),
            "manifest_sha256": sha(manifest_path)
        })

    report_path = OUT / f"daphnet_continuous_loso_summary_{stamp}.json"
    report = {
        "dataset": "Daphnet",
        "raw_data_read_only": True,
        "recordings": recording_audit,
        "protocol": {
            "observation_seconds": 3,
            "stride_seconds": 1,
            "horizons_seconds": list(HORIZONS),
            "post_event_guard_seconds": 3,
            "observation_annotation": "all samples must be label 1",
            "future_positive": "any label 2 in the future horizon",
            "future_negative": "all future samples label 1",
            "annotation_0": "excluded; never treated as negative",
            "temporal_gap_tolerance": "1.5 times recording median sample interval",
            "split": "subject-level LOSO; all recordings of each subject held together",
            "training_negative_cap": "maximum 3:1 relative to positives, stratified by recording",
            "test_stream": "complete; no negative downsampling"
        },
        "rejection_counts": dict(rejection),
        "horizons": summary
    }
    if report_path.exists():
        raise FileExistsError("Refusing to overwrite report.")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output_files.append(report_path)

    ledger_path = OUT / f"daphnet_continuous_loso_sha256_{stamp}.txt"
    if ledger_path.exists():
        raise FileExistsError("Refusing to overwrite SHA256 ledger.")
    ledger_lines = [f"{sha(Path(__file__))}  {Path(__file__).name}"]
    ledger_lines += [f"{sha(p)}  {p.name}" for p in output_files]
    ledger_lines.append(f"Raw recordings: {len(files)} (read-only; not copied or modified)")
    ledger_path.write_text("\n".join(ledger_lines) + "\n", encoding="utf-8")

    print(f"RECORDINGS={len(files)} SUBJECTS={len(subjects)}")
    for x in summary:
        print(
            f"H{x['horizon_s']}: N={x['candidates']} POS={x['positive']} "
            f"NEG={x['negative']} FOLDS={x['folds']} TEST_FULL=YES"
        )
    print("TEST_STREAM_INTEGRITY=PASS")
    print("ANNOTATION_0_AS_NEGATIVE=NO")
    print("RAW_DATA_MODIFIED=NO")
    print("REPORT_AND_SHA256=CREATED")

if __name__ == "__main__":
    main()
