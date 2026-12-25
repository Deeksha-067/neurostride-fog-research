"""Self-contained replay page (demo/detector_demo.html) for the freeze detector. No retraining.

SELECTION RULE (fixed before looking): Daphnet participant with the median catch rate among those with
freezes (lower median if even), then that participant's recording with the most freezes.
The alarm setting is the pre-registered one chosen on the other participants.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fog_detector_20261225 as F

d = pd.read_csv(F.OUT / "Daphnet_predictions.csv", dtype={"subject": str})
info = {}
for sub, rec, hz, sig, fog, valid, back in F.recordings("Daphnet"):
    on = np.flatnonzero(fog & np.r_[True, ~fog[:-1]])
    off = np.flatnonzero(fog & np.r_[~fog[1:], True])
    info[rec] = dict(sub=sub, hz=hz, acc=sig[back], ev=[(a / hz, (b + 1) / hz) for a, b in zip(on, off)])

rows = []
for rec, g in d.groupby("rec"):
    delays, false = F.outcome(g.t.to_numpy(), g.model.to_numpy(), g.thr_model.iloc[0], info[rec]["ev"])
    rows.append((info[rec]["sub"], rec, len(delays), int(np.isfinite(delays).sum())))
r = pd.DataFrame(rows, columns=["sub", "rec", "n", "hit"])
by = r.groupby("sub")[["n", "hit"]].sum()
by = by[by.n > 0]
rate = (by.hit / by.n).sort_values(kind="stable")
sub = rate.index[(len(rate) - 1) // 2]
rec = r[r["sub"] == sub].sort_values(["n", "rec"], ascending=[False, True]).rec.iloc[0]

g = d[d.rec == rec].sort_values("t")
t, s, thr, ev = g.t.to_numpy(), g.model.to_numpy(), float(g.thr_model.iloc[0]), info[rec]["ev"]
delays, n_false = F.outcome(t, s, thr, ev)
starts, _ = F.alarms(t, s, thr)
acc, hz = info[rec]["acc"], info[rec]["hz"]
env = [[round(float(i / hz), 2), round(float(acc[i]), 2)] for i in range(0, len(acc), 2)]     # 32 Hz
data = dict(sub=sub, rec=rec, thr=thr, end=float(t[-1]), start=float(t[0]), env=env,
            score=[[round(float(a), 2), round(float(b), 3)] for a, b in zip(t, s)],
            freezes=[[round(a, 2), round(b, 2), bool(np.isfinite(x))] for (a, b), x in zip(ev, delays)],
            alarms=[[round(float(a), 2), bool(any(on - 1 <= a <= off for on, off in ev))] for a in starts])

res = pd.read_csv(ROOT / "reports/fog_detector_20261225_Daphnet.csv")
m = res[res.method == "model"].iloc[0]

HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroStride freeze detector replay</title>
<style>
body{margin:0;padding:20px;font:15px/1.45 "Segoe UI",Arial,sans-serif;background:#f5f7fb;color:#0f1b2d}
main{max-width:980px;margin:auto}h1{margin:0 0 6px;font-size:24px}
.warn{background:#fdecec;border:1px solid #e3a4a4;border-radius:10px;padding:10px 14px;margin:10px 0}
canvas{width:100%;background:#fff;border:1px solid #d3dbe9;border-radius:10px}
button,select{font:inherit;padding:7px 14px;border-radius:8px;border:1px solid #2a78d6;background:#2a78d6;color:#fff;cursor:pointer}
select{background:#fff;color:#0f1b2d}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:10px 0}
.stat{background:#fff;border:1px solid #d3dbe9;border-radius:10px;padding:8px 14px}.stat b{display:block;font-size:22px}
#cue{padding:10px 18px;border-radius:10px;font-weight:700;background:#e8ecf4;color:#4a5670;min-width:190px;text-align:center}
#cue.on{background:#c77f0a;color:#fff}
</style></head><body><main>
<h1>NeuroStride: freeze detector replay</h1>
<div class="warn"><b>This detector did not pass its own test.</b> Across Daphnet it caught __SENS__ of freezes within 2 s
(70% was required), with __FA__ false alarms per hour. Recorded data, not live. Not a medical device.</div>
<div class="row">
<button id="play">Play</button>
<button id="next">Skip to next freeze</button>
<label>Speed <select id="speed"><option value="1">1x</option><option value="4" selected>4x</option><option value="10">10x</option></select></label>
<label><input type="checkbox" id="snd" checked> sound cue</label>
<div id="cue">no freeze detected</div>
</div>
<canvas id="c" width="1960" height="760"></canvas>
<div class="row">
<div class="stat">freezes so far<b id="n">0</b></div>
<div class="stat">caught within 2 s<b id="hit">0</b></div>
<div class="stat">missed<b id="miss">0</b></div>
<div class="stat">false alarms<b id="fa">0</b></div>
<div class="stat">time<b id="time">0:00</b></div>
</div>
<p>Participant __SUB__, chosen because their catch rate is the median (not the best). The model was trained on the other
participants only. Red bands: freezes marked by the dataset's annotators. Orange marks: the detector's cues. A cue that comes more than 2 s after a freeze has started is late: that freeze counts as missed, though the cue is not a false alarm.</p>
<p>Data: Daphnet Freezing of Gait (Roggen, Plotnik and Hausdorff, 2010, UCI, CC BY 4.0), downsampled for display.</p>
</main><script>
const D=__DATA__;
const $=i=>document.getElementById(i),c=$("c"),x=c.getContext("2d");
let now=D.start,playing=false,last=null,ac=null,cued=-1;
function beep(){if(!$("snd").checked||!ac)return;const o=ac.createOscillator(),g=ac.createGain();
o.frequency.value=880;g.gain.setValueAtTime(.25,ac.currentTime);g.gain.exponentialRampToValueAtTime(.001,ac.currentTime+.35);
o.connect(g).connect(ac.destination);o.start();o.stop(ac.currentTime+.36)}
function draw(){const W=c.width,lo=now-45,hi=now+5,X=t=>(t-lo)/(hi-lo)*W;x.clearRect(0,0,W,760);
for(const [a,b] of D.freezes){if(a<=now&&b>=lo){x.fillStyle="rgba(214,69,69,.18)";x.fillRect(X(a),0,X(Math.min(b,now))-X(a),760)}}
x.fillStyle="#0f1b2d";x.font="26px Segoe UI";x.fillText("Trunk acceleration (g)",20,36);x.fillText("Detector score (dashed line: alarm setting)",20,420);
x.strokeStyle="#7b849a";x.lineWidth=1.5;x.beginPath();
for(const [t,a] of D.env){if(t<lo||t>now)continue;x.lineTo(X(t),360-(Math.max(.4,Math.min(a,1.8))-.4)*210)}x.stroke();
const Y=v=>730-v*280;x.setLineDash([10,8]);x.strokeStyle="#4a5670";x.beginPath();x.moveTo(0,Y(D.thr));x.lineTo(W,Y(D.thr));x.stroke();x.setLineDash([]);
x.strokeStyle="#2a78d6";x.lineWidth=4;x.beginPath();let prev=null;
for(const [t,v] of D.score){if(t<lo||t>now)continue;if(prev===null||t-prev>1)x.moveTo(X(t),Y(v));else x.lineTo(X(t),Y(v));prev=t}x.stroke();
for(const [a] of D.alarms){if(a<=now&&a>=lo){x.fillStyle="#c77f0a";x.fillRect(X(a)-3,440,6,290);x.fillText("cue",X(a)+8,470)}}
const done=D.freezes.filter(f=>f[0]+2<=now),h=done.filter(f=>f[2]).length;
$("n").textContent=done.length;$("hit").textContent=h;$("miss").textContent=done.length-h;
$("fa").textContent=D.alarms.filter(a=>a[0]<=now&&!a[1]).length;
$("time").textContent=Math.floor(now/60)+":"+String(Math.floor(now%60)).padStart(2,"0");
const on=D.score.some(p=>p[0]<=now&&p[0]>now-3&&p[1]>=D.thr);
$("cue").className=on?"on":"";$("cue").textContent=on?"FREEZE CUE":"no freeze detected"}
function tick(ts){if(!playing)return;if(last!==null){const prev=now;now=Math.min(D.end,now+(ts-last)/1000*+$("speed").value);
for(const [a] of D.alarms)if(a>prev&&a<=now)beep();}last=ts;draw();
if(now>=D.end){playing=false;$("play").textContent="Replay";return}requestAnimationFrame(tick)}
$("play").onclick=()=>{ac=ac||new (window.AudioContext||window.webkitAudioContext)();ac.resume();
if(now>=D.end)now=D.start;playing=!playing;last=null;$("play").textContent=playing?"Pause":"Play";if(playing)requestAnimationFrame(tick)};
$("next").onclick=()=>{const f=D.freezes.find(f=>f[0]-8>now+.5);if(f){now=f[0]-8;draw()}};
draw();
</script></body></html>
"""
page = (HTML.replace("__DATA__", json.dumps(data, separators=(",", ":"))).replace("__SUB__", sub)
        .replace("__SENS__", f"{m.sensitivity:.0%}").replace("__FA__", f"{m.fa_per_h:.0f}"))
(ROOT / "demo/detector_demo.html").write_text(page, encoding="utf-8")
print(f"{sub} {rec}: freezes {len(ev)}, caught {int(np.isfinite(delays).sum())}, false alarms {n_false}, "
      f"cues {len(starts)}, participant catch rate {rate[sub]:.0%}, {len(page) // 1024} KB")
