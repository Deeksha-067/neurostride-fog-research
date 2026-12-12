from pathlib import Path
import pandas as pd
import numpy as np
import hashlib

ROOT=Path(r"C:\Users\deeks\parkinsons-fog-research")
SOURCE=ROOT/"data/raw/fogstar/sensor_data.csv"
REPORT=ROOT/"reports"/"fogstar_window_pipeline_20261128.md"
FOLDS=ROOT/"reports"/"fogstar_loso_22_fold_plan_20261128.csv"
LEDGER=ROOT/"reports"/"window_pipeline_sha256_20261128.txt"

assert SOURCE.exists()
for p in [REPORT,FOLDS,LEDGER]:
    assert not p.exists(), f"Refusing to overwrite {p.name}"

d=pd.read_csv(SOURCE)
required=["subjectID","sessionID","taskID","timestamp","fog","fog_severity"]
assert all(c in d.columns for c in required), "Unexpected FoG-STAR schema"
assert set(d.fog.unique()).issubset({0,1}), "Unexpected FoG labels"

sensor_cols=[c for c in d.columns if c.startswith(
    ("ankleL_","ankleR_","back_","wrist_"))]
assert len(sensor_cols)==24, f"Expected 24 sensor channels, got {len(sensor_cols)}"

d["source_row"]=np.arange(len(d))
keys=["subjectID","sessionID","taskID"]
obs=3.0
horizons=[1.0,2.0,3.0]
manifests={h:[] for h in horizons}
rejections={h:{"short":0,"fog_in_observation":0,"gap":0,"timestamp":0} for h in horizons}
event_count=0

for key,g in d.groupby(keys,sort=False):
    g=g.sort_values("timestamp").reset_index(drop=True)
    t=g.timestamp.to_numpy(float)
    y=g.fog.to_numpy()
    source_rows=g.source_row.to_numpy()
    if len(t)<2 or np.any(np.diff(t)<=0):
        for h in horizons: rejections[h]["timestamp"]+=1
        continue

    dif=np.diff(t)
    step=float(np.median(dif[dif>0]))
    if not np.isfinite(step) or step<=0: continue

    pos=(y==1)
    starts=np.where(pos & ~np.r_[False,pos[:-1]])[0]
    for event_no,a in enumerate(starts,1):
        event_count+=1
        onset=float(t[a])
        for h in horizons:
            end=onset-h
            start=end-obs
            ix=np.where((t>=start-1e-9)&(t<end-1e-9))[0]
            if len(ix)<2 or (t[ix[-1]]-t[ix[0]]+step)<obs-1.5*step:
                rejections[h]["short"]+=1
                continue
            if np.any(y[ix]!=0):
                rejections[h]["fog_in_observation"]+=1
                continue
            if np.max(np.diff(t[ix]))>1.5*step:
                rejections[h]["gap"]+=1
                continue

            missing=float(g.loc[ix,sensor_cols].isna().mean().mean()*100)
            manifests[h].append({
                "subjectID":key[0],"sessionID":key[1],"taskID":key[2],
                "event_number_in_group":event_no,
                "event_onset_timestamp":onset,
                "observation_start":float(t[ix[0]]),
                "observation_end":float(t[ix[-1]]),
                "horizon_seconds":h,
                "observation_seconds":obs,
                "samples":len(ix),
                "source_first_row":int(source_rows[ix[0]]),
                "source_last_row":int(source_rows[ix[-1]]),
                "sensor_missing_percent":round(missing,4)
            })

# Save one event-aligned positive manifest per horizon
outputs=[]
for h,rows in manifests.items():
    p=ROOT/"reports"/f"fogstar_positive_windows_h{int(h)}s_20261128.csv"
    assert not p.exists(), f"Refusing to overwrite {p.name}"
    pd.DataFrame(rows).to_csv(p,index=False)
    outputs.append(p)

# 22-fold LOSO plan: each subject appears only in its own test fold
subjects=sorted(d.subjectID.unique().tolist())
fold_rows=[]
for test in subjects:
    train=[x for x in subjects if x!=test]
    fold_rows.append({
        "test_subject":test,
        "train_subjects":";".join(map(str,train)),
        "train_subject_count":len(train)
    })
pd.DataFrame(fold_rows).to_csv(FOLDS,index=False)

# Report
lines=[
"# FoG-STAR Window and LOSO Manifest Validation",
"Date: 2026-11-28",
"- Raw data read-only; no imputation, scaling, model fitting or training.",
f"- Subjects: {len(subjects)} | LOSO folds: {len(fold_rows)}",
f"- FoG event onsets examined: {event_count}",
"- Observation window: 3 seconds",
"- Positive target: an event onset at the specified future horizon.",
"- Observation windows must contain only non-FoG labels and have continuous timestamps.",
"- Missing sensor values are recorded, not imputed or used to exclude windows.",
"",
"## Eligible positive event-aligned windows"
]
for h in horizons:
    lines.append(f"- Horizon {int(h)}s: {len(manifests[h])} windows; rejected={rejections[h]}")
lines += [
"",
"## Methodological limitations",
"- These are positive event-aligned candidates, not a balanced training dataset.",
"- No negative-window sampling policy has been applied.",
"- Windows from a subject must remain in that subject's held-out fold.",
"- Any learned preprocessing, feature selection, calibration and thresholds must be fitted on training subjects only.",
"- Event-level evaluation and false-alarm matching rules must be defined before model evaluation.",
"- The manifests contain source row references; raw CSV files are unchanged."
]
REPORT.write_text("\n".join(lines)+"\n",encoding="utf-8")

# Hash source, code and generated outputs
hash_files=[SOURCE,Path(__file__),REPORT,FOLDS]+outputs
ledger=[]
for p in hash_files:
    ledger.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}")
LEDGER.write_text("\n".join(ledger)+"\n",encoding="utf-8")

print("LOSO_FOLDS:",len(fold_rows),"| SUBJECTS:",len(subjects))
for h in horizons:
    print(f"POSITIVE_WINDOWS_H{int(h)}S:",len(manifests[h]))
print("SOURCE_ROWS_PRESERVED:",len(d))
print("REPORT_AND_SHA256_LEDGER=CREATED")
