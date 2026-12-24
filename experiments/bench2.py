"""Real people: phrase = two words by the same person. 3 takes enrolled, the rest tested."""
import sys,time,os,pickle,numpy as np,multiprocessing as mp
sys.path.insert(0,"experiments")
from pathlib import Path; from collections import defaultdict
import soundfile as sf
from tinywake.match import unit,nearest
R=Path("data/audio/speech_commands"); P=[("seven","backward"),("visual","zero"),("follow","learn"),("forward","zero"),("backward","visual")]
C=Path("data/bench")
def build():
    p=C/"real.pkl"
    if p.exists(): return pickle.load(open(p,"rb"))
    from tinywake.tts import trim_silence; from tinywake.augment import Room,augment,rms
    room=Room(Path("data/audio/rirs_noises/RIRS_NOISES"),"test"); rng=np.random.default_rng(0)
    def takes(w):
        d=defaultdict(list)
        for q in sorted((R/w).glob("*.wav")): d[q.name.split("_")[0]].append(q)
        return d
    T={w:takes(w) for w in {w for p_ in P for w in p_}}
    rd=lambda q: trim_silence(sf.read(q,dtype="float32")[0],-30)
    def wav(a,b):
        c=np.concatenate([rd(a),np.zeros(640,"f4"),rd(b)]); return np.pad(c,(24000,8000)),len(c),rms(c)
    out=[]; used=set()
    for a,b in P:
        sp=[s for s in T[a] if len(T[a][s])>=5 and len(T[b].get(s,[]))>=5 and s not in used]
        sp=[sp[i] for i in rng.permutation(len(sp))[:20]]; used|=set(sp)
        for s in sp:
            A=[T[a][s][i] for i in rng.permutation(len(T[a][s]))]; B=[T[b][s][i] for i in rng.permutation(len(T[b][s]))]
            ph=[wav(x,y) for x,y in zip(A,B)]
            tests=ph[3:6]
            noisy=[augment(w,room,rng,speech_level=l,echo=1,noisy=1,snr=(10,10)) for w,_,l in tests for _ in range(2)]
            near=[wav(y,x)[0] for x,y in zip(A[3:5],B[3:5])]  # same words, wrong order
            out.append(dict(phrase=(a,b),speaker=s,enrol=[(w,n) for w,n,_ in ph[:3]],clean=[t[0] for t in tests],noisy=noisy,near=near))
    pickle.dump(out,open(p,"wb")); return out
def tts_trials():
    import bench as B
    z=B.main_data(); y,v,L=z["y"],z["v"],z["lens"]; c,n=z["clean"],z["noisy"]
    return [dict(phrase="ada",speaker=nm,enrol=[(c[i],L[i]) for i in en],clean=[c[i] for i in same],noisy=[n[i] for i in same],near=[]) for nm,en,same,_ in B.trials(v,y,L)]
_G={}
def one(a):
    k,en,cl,no,nr,ot=a; neg,hz,events=_G["a"]
    d=nearest(en,neg); q=d.copy(); g=int(1.5*hz); pk=[]
    for _ in range(events+1):
        j=q.argmin(); pk.append(q[j]); q[max(0,j-g):j+g]=9
    th=pk[-1]; miss=lambda S:[nearest(en,s).min()>=th for s in S]
    return k,miss(cl),miss(no),[not m for m in miss(nr)],miss(ot)
def run(name,f,lead,hz,events=3,quiet=False,negcache=None,tts=True):
    from bench import main_data
    t0=time.time(); neg=f(np.load(C/"wave.npz",allow_pickle=True)["neg"]) if negcache is None else negcache
    mu,sd=neg.mean(0),neg.std(0)+1e-6; N=lambda x:unit((x-mu)/sd); neg=N(neg)
    tr=build(); E=[]
    al=tr+(tts_trials() if tts else [])
    for t in al:
        en=[]
        for w,n in t["enrol"]:
            s=max(0,int((1.5-lead+.25*(lead>0))*hz)); e=int((1.5+n/16000+.05-lead)*hz)
            en.append(N(f(w))[s:e+1])
        E.append([en,[N(f(w)) for w in t["clean"]],[N(f(w)) for w in t["noisy"]],[N(f(w)) for w in t["near"]]])
    jobs=[]
    for i,(t,x) in enumerate(zip(al,E)):
        ot=[E[j][1][0] for j,u in enumerate(al) if u["phrase"]==t["phrase"] and u["speaker"]!=t["speaker"]]
        jobs.append(("ada" if t["phrase"]=="ada" else "real",*x,ot))
    _G["a"]=(neg,hz,events)
    with mp.get_context("fork").Pool(4) as p: rs=p.map(one,jobs)
    s=f"{name:26s}"; r={}
    for k in("real","ada"):
        c=lambda i: 100*np.mean([v for q in rs if q[0]==k for v in q[i]] or [np.nan])
        r[k]=[c(1),c(2),c(3),c(4)]; s+=f" | {k}: clean {c(1):5.1f} noisy {c(2):5.1f} swapped-fires {c(3):4.1f} other-people {c(4):5.1f}"
        if not tts: break
    print(s,f" [{time.time()-t0:.0f}s]",flush=True); return r
if __name__=="__main__":
    import bench as B
    print("% missed at 0.5 false triggers/hour; trials",len(build()))
    def mf(a):
        x=B.mfcc(a); return x[:len(x)//2*2].reshape(-1,2,13).mean(1)
    run("pattern match, 0 params",mf,0,25)
    p=C/"neg_teacher.npy"
    if not p.exists(): np.save(p,B.teacher(np.load(C/"wave.npz",allow_pickle=True)["neg"]))
    run("google 328k",B.teacher,.76,12.5,negcache=np.load(p))
