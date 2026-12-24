"""Shared bench for the shrinking experiments.

Everything works on log-mel arrays: (frames, 32), one frame per 10 ms (bench.mel32).
A model is any function: mel (frames, 32) float32 -> (steps, size), one step every
`hop` frames, the first step having seen the first `see` frames.

evaluate() uses VALIDATION data only. The final test (bench2.py, one_take.py and
anything saying "Ada") must not be used to choose between experiments.
"""
import json,pickle,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,"experiments")
from tinywake.match import distances,unit
D=Path("data"); L=D/"lab"
LEAD,TAIL=150,50        # frames of quiet around every validation clip
T_LEAD,T_FRAMES=76,240  # training clips: phrase starts at frame 76, cut or padded to 240
PAIRS=[("nine","stop"),("eight","down"),("left","six"),("right","no"),("five","go"),("three","off")]

def _aug(a,seed,split,snr,p=1.0):
    from tinywake.augment import Room,augment,rms
    global _R
    if "_R" not in globals(): _R={}
    if split not in _R: _R[split]=Room(D/"audio/rirs_noises/RIRS_NOISES",split)
    loud=a[np.abs(a)>1e-4]; return augment(a,_R[split],np.random.default_rng(seed),speech_level=rms(loud if len(loud) else a),echo=.7 if p<1 else 1,noisy=p,snr=snr)
def _noise(n,seed):
    r=np.random.default_rng(seed); _aug(np.ones(1600,"f4")*.1,0,"val",(0,0)); x=_R["val"].noise(n,r); return np.clip(x*(10**(r.uniform(-40,-14)/20)/(np.sqrt((x**2).mean())+1e-6)),-1,1).astype("f4")
def _hiss(a,seed): return (a+np.random.default_rng(seed).normal(0,1e-4,len(a))).astype("f4")
def _train_shard(h):
    import bench as B
    z=np.load(D/f"speech/families/{h}.npz"); c=np.split(z["audio"].astype("f4"),z["ends"][:-1]); n=len(c)
    out=np.lib.format.open_memmap(L/f"train{h}.npy","w+","f2",(n,3,T_FRAMES,32)); S=T_FRAMES*160+352
    for i,a in enumerate(c):
        w=np.zeros(S,"f4"); a=a[:S-T_LEAD*160]; w[T_LEAD*160:T_LEAD*160+len(a)]=a
        out[i,0]=B.mel32(_hiss(w,i))
        for k in(1,2): out[i,k]=B.mel32(_aug(w,(i,k,h),"train",(0,20),.9))
    np.savez(L/f"train{h}-info.npz",ids=z["ids"],voice=z["voice"],speaker=z["speaker"],frames=np.array([min(len(a)//160,T_FRAMES-T_LEAD) for a in c]))
    return h
def _val_real(_):
    import bench as B,soundfile as sf
    from tinywake.tts import trim_silence
    R=D/"audio/speech_commands"; test={t["speaker"] for t in pickle.load(open(D/"bench/real.pkl","rb"))}; r=np.random.default_rng(5); used=set(test); out=[]
    def takes(w):
        d=defaultdict(list)
        for q in sorted((R/w).glob("*.wav")): d[q.name.split("_")[0]].append(q)
        return d
    rd=lambda q: trim_silence(sf.read(q,dtype="float32")[0],-30)
    for p in PAIRS:
        A,Z=takes(p[0]),takes(p[1]); sp=[s for s in A if len(A[s])>=5 and len(Z.get(s,[]))>=5 and s not in used]; sp=[sp[i] for i in r.permutation(len(sp))[:12]]; used|=set(sp)
        for s in sp:
            a,b=[[t[s][i] for i in r.permutation(len(t[s]))[:5]] for t in(A,Z)]
            join=lambda x,y: np.concatenate([rd(x),np.zeros(640,"f4"),rd(y)]); w=[join(x,y) for x,y in zip(a,b)]
            pad=lambda c: np.pad(c,(LEAD*160,TAIL*160)); m=lambda c: (B.mel32(_hiss(pad(c),1)),len(c)//160)
            out.append(dict(kind="real",phrase=p,take=[m(c) for c in w[:3]],clean=[m(c)[0] for c in w[3:]],
                noisy=[B.mel32(_aug(pad(c),(len(out),j,k),"val",(10,10))) for j,c in enumerate(w[3:]) for k in range(2)],
                near=[m(join(y,x))[0] for x,y in zip(a[3:],b[3:])]))
    return out
def _val_family(_):
    import bench as B
    z=[np.load(D/f"speech/families/{h}.npz") for h in range(4)]; out=[]
    for h,q in enumerate(z):
        c=np.split(q["audio"].astype("f4"),q["ends"][:-1]); ids=q["ids"]
        for f in sorted(set(ids[:,0].tolist())):
            if f%11: continue
            g=[np.flatnonzero((ids[:,0]==f)&(ids[:,1]==k)) for k in range(4)]; g=[[i for i in x if 40<=len(c[i])//160<=160] for x in g]
            if min(len(x) for x in g)<5: continue
            pad=lambda a: np.pad(a,(LEAD*160,TAIL*160)); m=lambda i: (B.mel32(_hiss(pad(c[i]),i)),len(c[i])//160)
            out.append(dict(kind="family",phrase=f,take=[m(i) for i in g[0][:3]],clean=[m(i)[0] for i in g[0][3:]],noisy=[B.mel32(_aug(pad(c[i]),(i,3),"val",(10,10))) for i in g[0][3:]],near=[m(i)[0] for k in(1,2,3) for i in g[k][:3]]))
    return out
def _neg(_):
    import bench as B
    from tinywake.data import read_speech,speech_files
    a=[]
    for l in("pl","en"):
        fs=speech_files(D,"val",l); n=0
        for i in np.random.default_rng(6).permutation(len(fs)):
            x=read_speech(fs[i]); u=(i*7919)%12
            # of 12 files: 7 as recorded, 4 with echo and noise, 1 replaced by noise alone
            if u<4: x=_aug(x,(int(i),8),"val",(0,15))
            elif u==4: x=_noise(len(x),(int(i),9))
            a.append(B.mel32(x)); n+=len(x)
            if n>3*3600*16000: break
    return np.concatenate(a)
def prepare():
    import multiprocessing as mp
    L.mkdir(exist_ok=True); t=time.time()
    with mp.get_context("spawn").Pool(4) as p:
        s=[p.apply_async(_train_shard,(h,)) for h in range(4)]; v=[p.apply_async(f,(0,)) for f in(_val_real,_val_family,_neg)]
        real,fam,neg=[x.get() for x in v]; [x.get() for x in s]
    pickle.dump(real+fam,open(L/"val.pkl","wb")); np.save(L/"val-neg.npy",neg)
    print(len(real),"real speakers",len(fam),"families",len(neg)/360000,"h speech",round(time.time()-t),"s")

def training_clips():
    """x: memory-mapped (clip, version, 240, 32), version 0 clean, 1-2 noisy. Validation families removed.
    Returns a list of shards: dict(x, family, variant, frames, voice, speaker, rows); use only `rows`.
    variant 0 is the phrase, 1 one sound changed, 2 one word changed, 3 words swapped."""
    out=[]
    for h in range(4):
        i=np.load(L/f"train{h}-info.npz"); f=i["ids"][:,0]
        out.append(dict(x=np.load(L/f"train{h}.npy",mmap_mode="r"),family=f,variant=i["ids"][:,1],frames=i["frames"],voice=i["voice"],speaker=i["speaker"],rows=np.flatnonzero((f%11!=0)&(i["frames"]>=30))))
    return out
def background(split="train"):
    """Real speech for negatives: {language: (clean, noisy)} mel streams, about 12 h each."""
    if split=="train": return {l:tuple(np.load(L/f"bg-{l}-{k}.npy",mmap_mode="r") for k in("clean","n0")) for l in("pl","en")}  # flat.py
    return {l:tuple(np.load(D/f"distill/{split}-{l}.npz")[k] for k in("clean","n0")) for l in("pl","en")}

def evaluate(name,model,see=76,hop=8,size_note="",match=distances,normalise=True,per_hour=.5,save=True,before=0):
    """Percent missed / wrongly fired when 6 h of validation sound (speech, noisy speech, noise) gives 3 false triggers.
    match(take, stream) -> distance per step (both unit vectors if normalise). Lower is better everywhere;
    score is the mean of real_noisy, real_other, family_noisy and the mean of the two near_*;
    plus_minus is one standard error of it over speakers and families.
    before=600 puts 6 s of other speech right up to 0.3 s before each test phrase, instead of quiet; takes stay
    in quiet. Models that adapt to earlier sound must also pass this."""
    t0=time.time(); val=pickle.load(open(L/"val.pkl","rb")); neg=model(np.load(L/"val-neg.npy")); hz=100/hop
    if normalise: mu,sd=neg.mean(0),neg.std(0)+1e-6; N=lambda x: unit((x-mu)/sd)
    else: N=lambda x: x
    neg=N(neg); K=round(len(neg)/hz/3600*per_hour); g=int(1.5*hz); res=defaultdict(list); who=[]
    raw=np.load(L/"val-neg.npy",mmap_mode="r"); q0=np.random.default_rng(12)
    def put(m):
        if not before: return m
        j=int(q0.integers(len(raw)-before)); return np.concatenate([raw[j:j+before],m[LEAD-30:]])
    skip=max(0,int(np.ceil((before+30-see)/hop))) if before else 0  # triggers during the earlier speech do not count
    for t in val:
        for k in("clean","noisy","near"): t["e"+k]=[N(model(put(m))) for m in t[k]]
        t["et"]=[N(model(m))[max(0,int(np.ceil((LEAD+min(25,see//3)-see)/hop))):int((LEAD+n+5-see)/hop)+1] for m,n in t["take"]]
    for t in val:
        n0={k:len(v) for k,v in res.items()}; near=lambda s: np.min([match(q,s) for q in t["et"]],axis=0)
        d=near(neg).copy(); pk=[]
        for _ in range(K+1): j=int(d.argmin()); pk.append(d[j]); d[max(0,j-g):j+g]=np.inf
        th=pk[-1]; miss=lambda S:[near(s)[skip:].min()>=th for s in S]; k=t["kind"]
        res[k+"_clean"]+=miss(t["eclean"]); res[k+"_noisy"]+=miss(t["enoisy"]); res["near_"+k]+=[not m for m in miss(t["enear"])]
        if k=="real": res["real_other"]+=miss([u["eclean"][0] for u in val if u["kind"]=="real" and u["phrase"]==t["phrase"] and u is not t])
        who+=[{k:(len(v)-n0.get(k,0),float(np.sum(v[n0.get(k,0):]))) for k,v in res.items() if len(v)>n0.get(k,0)}]
    r={k:round(100*float(np.mean(v)),1) for k,v in res.items()}
    sc=lambda q:(q["real_noisy"]+q["real_other"]+q["family_noisy"]+(q["near_real"]+q["near_family"])/2)/4
    b=np.random.default_rng(0); boot=[]
    for _ in range(300):  # resample speakers and families, not single clips
        q=defaultdict(lambda:[0,0.])
        for i in b.integers(len(who),size=len(who)):
            for k,(n,x) in who[i].items(): q[k][0]+=n; q[k][1]+=x
        boot.append(sc({k:100*x/n for k,(n,x) in q.items()}))
    r["score"]=round(sc(r),1); r["plus_minus"]=round(float(np.std(boot)),1)
    r=dict(name=name,size=size_note,**r,seconds=round(time.time()-t0)); print(json.dumps(r),flush=True)
    if save: open(L/"results.jsonl","a").write(json.dumps(r)+"\n")
    return r
if __name__=="__main__": prepare()
