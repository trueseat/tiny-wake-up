"""Enrol one real recording, then see what fires. python experiments/one_take.py FILE START END"""
import sys; sys.path.insert(0,"experiments")
import numpy as np,torch,bench as B
from pathlib import Path
from scipy.signal import resample
from student import *; from tinywake.match import unit,nearest
from tinywake.evaluate import read_audio; from tinywake.augment import Room,augment,rms
torch.set_num_threads(1)
a=read_audio(sys.argv[1]); s,e=(int(float(v)*16000) for v in sys.argv[2:4]); ph=a[s:e]
r=np.random.default_rng(0); room=Room(Path("data/audio/rirs_noises/RIRS_NOISES"),"test")
hiss=lambda x: x+r.normal(0,1e-4,len(x)).astype("f4")
pad=lambda c: np.pad(c,(24000,8000))
z=np.load("data/bench/wave.npz",allow_pickle=True); y,v,t=z["y"],z["v"],z["t"]; Z=z["clean"]
nz=lambda snr:[augment(pad(ph),room,r,speech_level=rms(ph),echo=1,noisy=1,snr=(snr,snr)) for _ in range(40)]
sets={"your take, 20 dB noise":nz(20),"your take, 10 dB noise":nz(10),"your take, 5 dB noise":nz(5),
 "your take, 15% faster/slower":[hiss(pad(resample(ph,int(len(ph)*k)).astype("f4"))) for k in(.85,.92,1.08,1.15)],
 "synthetic Polish voice":[Z[i] for i in np.flatnonzero((v=="pl_PL-darkman-medium")&(y==1))],
 "other synthetic voices":[Z[i] for i in np.random.default_rng(2).permutation(np.flatnonzero((v!="pl_PL-darkman-medium")&(y==1)))[:100]],
 "similar phrases (should be 0)":[Z[i] for i in np.random.default_rng(2).permutation(np.flatnonzero(y==0))[:150]]}
def mf(x):
    x=B.mfcc(x); return x[:len(x)//2*2].reshape(-1,2,13).mean(1)
def net(f):
    w,d,sd=torch.load(f); m=Student(w,d); m.load_state_dict(sd); return embedder(m.eval())
mel=np.load("data/bench/neg_mel.npy"); short=Path("data/distill/short")
s64,s128=net(short/"s64.pt"),net(short/"s128.pt")
M={"plain":(mf,0,25,mf(z["neg"])),"google":(B.teacher,.76,12.5,np.load("data/bench/neg_teacher.npy")),
 "copy107k":(s128,.76,12.5,s128(None,mel)),"copy33k":(s64,.76,12.5,s64(None,mel))}
R={}
for k,(f,lead,hz,neg) in M.items():
    mu,sd=neg.mean(0),neg.std(0)+1e-6; N=lambda x: unit((x-mu)/sd)
    x=N(f(hiss(pad(ph)))); take=x[max(0,int((1.5-lead+.25*(lead>0))*hz)):int((1.5+len(ph)/16000+.05-lead)*hz)+1]
    d=nearest([take],N(neg)); q=d.copy(); g=int(1.5*hz); pk=[]
    for _ in range(4): j=q.argmin(); pk.append(q[j]); q[max(0,j-g):j+g]=9
    R[k]=(pk[-1],len(take),{n:np.array([nearest([take],N(f(c))).min() for c in S]) for n,S in sets.items()})
print(f"{'% that fire at 0.5 false/h':32s}"+"".join(f"{k:>10s}" for k in R)); print(f"{'threshold':32s}"+"".join(f"{R[k][0]:10.3f}" for k in R)); print(f"{'take length in steps':32s}"+"".join(f"{R[k][1]:10d}" for k in R))
for n in sets: print(f"{n:32s}"+"".join(f"{100*(R[k][2][n]<R[k][0]).mean():10.0f}" for k in R))
from collections import Counter
ids=np.random.default_rng(2).permutation(np.flatnonzero(y==0))[:150]; R_=R["copy33k"]; hit=R_[2]["similar phrases (should be 0)"]<R_[0]
al=Counter(t[ids]); print("copy33k wrongly fires on:",[(str(k),f"{c}/{al[k]}") for k,c in Counter(t[ids][hit]).most_common()])
