from pathlib import Path
import pandas as pd
import numpy as np
import hashlib

ROOT=Path(r"C:\Users\deeks\parkinsons-fog-research")
REPORT=ROOT/"reports"/"event_alignment_validation_20261128.md"
assert not REPORT.exists(), "Refusing to overwrite report"

lines=[]
def out(x=""): lines.append(str(x))

# FoG-STAR: label runs within subject/session/task
p=ROOT/"data/raw/fogstar/sensor_data.csv"
s=pd.read_csv(p)
keys=["subjectID","sessionID","taskID"]
required=keys+["timestamp","fog","fog_severity"]
assert all(c in s.columns for c in required), "FoG-STAR schema mismatch"

fog_events=[]
bad_groups=0
for key,g in s.groupby(keys,sort=False):
    g=g.sort_values("timestamp")
    t=g.timestamp.to_numpy(dtype=float)
    y=g.fog.to_numpy()
    if np.any(np.diff(t)<=0):
        bad_groups+=1
    pos=(y==1)
    starts=np.where(pos & ~np.r_[False,pos[:-1]])[0]
    ends=np.where(pos & ~np.r_[pos[1:],False])[0]
    for a,b in zip(starts,ends):
        fog_events.append({
            "subjectID":key[0],"sessionID":key[1],"taskID":key[2],
            "start_timestamp":t[a],"end_timestamp":t[b],
            "duration_seconds":t[b]-t[a]+np.median(np.diff(t)),
            "start_row_in_group":int(a),"end_row_in_group":int(b),
            "samples":int(b-a+1)
        })

fm=pd.DataFrame(fog_events)
fm.to_csv(ROOT/"reports"/"fogstar_event_manifest.csv",index=False)
out("# Event Alignment and Prediction-Opportunity Validation")
out("Date: 2026-11-28")
out("Read-only raw-data validation; no model training.")
out("\n## FoG-STAR")
out(f"- Labelled runs detected: {len(fm)}")
out(f"- Published/audited expected episodes: 101")
out(f"- Event count matches: {len(fm)==101}")
out(f"- Subject/session/task groups with non-increasing timestamps: {bad_groups}")
out(f"- Event subjects: {fm.subjectID.nunique() if len(fm) else 0}")
if len(fm):
    out(f"- Event duration seconds: min={fm.duration_seconds.min():.3f}, median={fm.duration_seconds.median():.3f}, max={fm.duration_seconds.max():.3f}")
    out(f"- Events with duration <= 0: {int((fm.duration_seconds<=0).sum())}")

# Candidate onset prediction opportunities. These are counts, not training windows.
out("\n### Candidate prediction opportunities")
obs=3.0
for horizon in [1.0,2.0,3.0]:
    eligible=0
    for key,g in s.groupby(keys,sort=False):
        g=g.sort_values("timestamp")
        t=g.timestamp.to_numpy(dtype=float)
        y=g.fog.to_numpy()
        pos=(y==1)
        starts=np.where(pos & ~np.r_[False,pos[:-1]])[0]
        if len(t)<2: continue
        step=float(np.median(np.diff(t)))
        for a in starts:
            onset=t[a]
            # Require a complete 3-s non-FoG observation period ending
            # at least horizon seconds before the onset.
            end_time=onset-horizon
            start_time=end_time-obs
            mask=(t>=start_time)&(t<end_time)
            if mask.sum()<2: continue
            if np.all(y[mask]==0) and (t[mask][-1]-t[mask][0]+step)>=obs-step*1.5:
                eligible+=1
    out(f"- Horizon {horizon:.0f}s, observation {obs:.0f}s: eligible event onsets={eligible}")

# Daphnet: 11 columns; annotation in final column.
dp=ROOT/"data/raw/daphnet/dataset_fog_release/dataset"
files=sorted(dp.glob("S??R??.txt"))
assert len(files)==17, f"Expected 17 Daphnet recordings, found {len(files)}"
de=[]
for f in files:
    d=pd.read_csv(f,sep=r"\s+",header=None)
    assert d.shape[1]==11, f"Unexpected Daphnet columns in {f.name}"
    t=d.iloc[:,0].to_numpy(dtype=float)
    y=d.iloc[:,10].to_numpy()
    pos=(y==2)
    starts=np.where(pos & ~np.r_[False,pos[:-1]])[0]
    ends=np.where(pos & ~np.r_[pos[1:],False])[0]
    step=float(np.median(np.diff(t)))
    for a,b in zip(starts,ends):
        de.append({"recording":f.name,"start_timestamp_ms":t[a],
                   "end_timestamp_ms":t[b],"duration_seconds":(t[b]-t[a]+step)/1000,
                   "samples":int(b-a+1)})
dm=pd.DataFrame(de)
dm.to_csv(ROOT/"reports"/"daphnet_event_manifest.csv",index=False)
out("\n## Daphnet")
out(f"- Recordings: {len(files)}")
out(f"- Labelled FoG bouts detected: {len(dm)}")
out(f"- Previously audited expected bouts: 237")
out(f"- Event count matches: {len(dm)==237}")
if len(dm):
    out(f"- Event duration seconds: min={dm.duration_seconds.min():.3f}, median={dm.duration_seconds.median():.3f}, max={dm.duration_seconds.max():.3f}")

out("\n## Interpretation and limitations")
out("- Matching event counts is a consistency check, not independent boundary validation.")
out("- Candidate onset counts are not independent samples and are not model-ready windows.")
out("- Label 0 in Daphnet is outside-experiment data, not ordinary non-FoG activity.")
out("- Subject-independent splits and event-matching rules remain to be specified.")
out("- No imputation, window export, preprocessing, or training performed.")

REPORT.write_text("\n".join(lines)+"\n",encoding="utf-8")
digest=hashlib.sha256(REPORT.read_bytes()).hexdigest()
REPORT.with_suffix(".sha256").write_text(f"{digest}  {REPORT.name}\n")
print("FOGSTAR_EVENT_COUNT:",len(fm),"| MATCH_101:",len(fm)==101)
print("DAPHNET_EVENT_COUNT:",len(dm),"| MATCH_237:",len(dm)==237)
print("PREDICTION_OPPORTUNITIES: RECORDED")
print("REPORT=CREATED | SHA256=RECORDED")
