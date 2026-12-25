"""Do more enrolled takes help? Same test recordings for every count. python experiments/more_takes.py"""
import sys; sys.path.insert(0,"experiments")
import numpy as np,multiprocessing as mp
from collections import defaultdict
from pathlib import Path
import soundfile as sf,tinywake.tiny as T
from tinywake.match import distances
from tinywake.tts import trim_silence
from tinywake.augment import Room,augment,rms
R=Path("data/audio/speech_commands"); COUNTS=(1,2,3,5); N=5; G={}
def people():
    """per person, the two words recorded most often"""
    d=defaultdict(dict)
    for w in sorted(p for p in R.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for q in sorted(w.glob("*.wav")): d[q.name.split("_")[0]].setdefault(w.name,[]).append(q)
    out=[]
    for s in sorted(d):
        a,b=(sorted(d[s].values(),key=len)[-2:]+[[],[]])[:2]
        if min(len(a),len(b))>=N+1: out.append((a,b))
    return [out[i] for i in np.random.default_rng(0).permutation(len(out))[:100]]
def one(i):
    r=np.random.default_rng(i); rd=lambda q:trim_silence(sf.read(q,dtype="float32")[0],-30); A,B=G["p"][i]
    w=[np.concatenate([rd(x),np.zeros(640,"f4"),rd(y)]) for x,y in zip(r.permutation(A),r.permutation(B))]; pad=lambda c:np.pad(c,(24000,8000))
    clean=[pad(c) for c in w[N:N+4]]; noisy=[augment(pad(c),G["room"],r,speech_level=rms(c),echo=1,noisy=1,snr=(10,10)) for c in w[N:N+4] for _ in range(2)]
    E=[[T.embed(T.mel(x)) for x in S] for S in(clean,noisy)]; o=[]
    for n in COUNTS:
        p=T.enroll(w[:n]); d=distances(p.template,G["neg"]).copy(); f=0
        while (j:=int(d.argmin()),d[j]<p.threshold)[1]: f+=1; d[max(0,j-37):j+37]=9
        o.append([*(np.mean([distances(p.template,e).min()>=p.threshold for e in S]) for S in E),f])
    return o
if __name__=="__main__":
    G["p"]=people(); G["room"]=Room(Path("data/audio/rirs_noises/RIRS_NOISES"),"test"); G["neg"]=T.embed(T.mel(np.load("data/bench/wave.npz",allow_pickle=True)["neg"])); H=len(G["neg"])/25/3600; T._bank()
    with mp.get_context("fork").Pool(4) as p: X=np.array(p.map(one,range(min(len(G["p"]),100))))
    print(len(X),"people"); se=lambda x:x.std(0)/len(x)**.5
    for k,n in enumerate(COUNTS): print(f"{n} takes: missed clean {100*X[:,k,0].mean():.1f} noisy {100*X[:,k,1].mean():.1f}; false triggers per hour {X[:,k,2].mean()/H:.2f}; noisy misses against 3 takes {100*(X[:,k,1]-X[:,2,1]).mean():+.1f} (se {100*se(X[:,k,1]-X[:,2,1]):.1f}), clean {100*(X[:,k,0]-X[:,2,0]).mean():+.1f} (se {100*se(X[:,k,0]-X[:,2,0]):.1f})")
