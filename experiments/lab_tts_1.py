"""tts-1: real recordings as positives in the metric goal, not only as negatives.
python experiments/lab_tts_1.py prepare
python experiments/lab_tts_1.py NAME MINUTES PARTS START.pt [SEED] [nosave]     PARTS: words+windows | words | windows
Control: recipe.py tts-1-control 16 15 0 1 .15 data/lab/r-copy.pt (synthetic positives only)."""
import pickle,sys,time; sys.path.insert(0,"experiments")
from collections import defaultdict
import numpy as np,torch
from torch.nn import functional as F
import lab
from metric import Batches,aligned,fit,runner
from student import Student,nparam
WORDS="bed bird cat dog four happy house marvin on one sheila tree two up wow yes".split()
SC=lab.D/"audio/speech_commands"; N=24
PAIRS=[(a,b) for a in range(16) for b in range(16) if a!=b]; ID={p:i for i,p in enumerate(PAIRS)}

def takes(w):
    d=defaultdict(list)
    for q in sorted((SC/w).glob("*.wav")): d[q.name.split("_")[0]].append(q)
    return d
def held_out():
    """Speakers of the final test and of lab._val_real (same random draws, no audio); also the validation takes, to check the draws"""
    used={t["speaker"] for t in pickle.load(open(lab.D/"bench/real.pkl","rb"))}; r=np.random.default_rng(5); first=[]
    for p in lab.PAIRS:
        A,Z=takes(p[0]),takes(p[1]); sp=[s for s in A if len(A[s])>=5 and len(Z.get(s,[]))>=5 and s not in used]; sp=[sp[i] for i in r.permutation(len(sp))[:12]]; used|=set(sp)
        for s in sp: a,b=[[t[s][i] for i in r.permutation(len(t[s]))[:5]] for t in(A,Z)]; first.append((a[0],b[0]))
    return used,first
def prepare():
    import bench as B,soundfile as sf
    from tinywake.tts import trim_silence
    rd=lambda q: trim_silence(sf.read(q,dtype="float32")[0],-30); t0=time.time(); used,first=held_out()
    val=[t["take"][0][1] for t in pickle.load(open(lab.L/"val.pkl","rb")) if t["kind"]=="real"]
    assert val==[(len(rd(a))+640+len(rd(b)))//160 for a,b in first],"validation speakers not reproduced"
    print(len(first),"validation speakers reproduced;",len(used),"speakers held out",flush=True)
    T=[{s:v for s,v in takes(w).items() if s not in used} for w in WORDS]; r=np.random.default_rng(11); S=lab.T_FRAMES*160+352; n=len(PAIRS)*N
    out=np.lib.format.open_memmap(lab.L/"tts-1-real.npy","w+","f2",(n,3,lab.T_FRAMES,32)); frames=np.zeros(n,int); who=[]
    for i in range(n):
        a,b=PAIRS[i//N]
        if i%N==0: both=sorted(set(T[a])&set(T[b])); sp=[both[j] for j in r.permutation(len(both))[:N]]; assert len(sp)==N
        s=sp[i%N]; x,y=[rd(T[k][s][r.integers(len(T[k][s]))]) for k in(a,b)]
        c=np.concatenate([x,np.zeros(int(r.integers(0,1921)),"f4"),y])[:S-lab.T_LEAD*160]; w=np.zeros(S,"f4"); w[lab.T_LEAD*160:][:len(c)]=c
        out[i,0]=B.mel32(lab._hiss(w,i))
        for k in(1,2): out[i,k]=B.mel32(lab._aug(w,(i,k,77),"train",(0,20),.9))
        frames[i]=min(len(c)//160,lab.T_FRAMES-lab.T_LEAD); who.append(s)
        if i%500==0: print(i,round(time.time()-t0),"s",flush=True)
    out.flush(); np.savez(lab.L/"tts-1-real-info.npz",frames=frames,speaker=np.array(who))
    print(n,"clips",len(set(who)),"speakers, frames",np.percentile(frames,[0,5,50,95,100]),round(time.time()-t0),"s")

class Words:
    """Real families: AB, BA, AC, DB from different speakers. No phrase is in two families of one batch."""
    def __init__(s,seed=2): s.x=np.load(lab.L/"tts-1-real.npy",mmap_mode="r"); s.n=np.load(lab.L/"tts-1-real-info.npz")["frames"]; s.r=np.random.default_rng(seed)
    def __call__(s,families=6,clips=4):
        P=[]
        while len(P)<4*families:
            a,b,c,d=s.r.choice(16,4,replace=False); g=[ID[a,b],ID[b,a],ID[a,c],ID[d,b]]
            if not set(g)&set(P): P+=g
        j=np.concatenate([p*N+s.r.choice(N,clips,replace=False) for p in P]); k=s.r.integers(3,size=len(j))
        return torch.from_numpy(np.stack([s.x[a,b] for a,b in zip(j,k)]).astype("f4")),torch.tensor(s.n[j]),torch.arange(len(P)).repeat_interleave(clips)

class Windows:
    """Two differently warped views (clean, noisy) of the same moment of real speech"""
    def __init__(s,bg,seed=3): s.bg,s.r=bg,np.random.default_rng(seed)
    def warp(s,x,k,n):
        """x (300,32) with the phrase at frame 92 -> (240,32) with it at 76"""
        r=s.r; at=92+(np.arange(240)-lab.T_LEAD)/k; lo=at.astype(int); w=(at-lo)[:,None]; y=x[lo]*(1-w)+x[lo+1]*w
        y=y[:,np.clip(np.arange(32)+r.integers(-1,2),0,31)]; tilt=np.interp(np.arange(32),np.linspace(0,31,4),r.uniform(-.3,.3,4))  # log10 power: .3 is 3 dB
        return (y+tilt).astype("f4"),n*k
    def __call__(s,b=32):
        X,n,y=[],[],[]
        for i in range(b):
            z=s.bg[("pl","en")[i%2]]; j=s.r.integers(len(z[0])-300); f=s.r.integers(50,121)
            for v in(0,1): a,m=s.warp(z[v][j:j+300].astype("f4"),s.r.uniform(.85,1.15),f); X.append(a); n.append(m); y.append(i)
        return torch.from_numpy(np.stack(X)),torch.tensor(np.array(n)),torch.tensor(y)

def anchors(z,y,extra,t):
    """metric.supcon, one value per anchor"""
    a=z.flatten(1)/z.shape[1]**.5; b=extra.flatten(1)/z.shape[1]**.5; s=a@torch.cat([a,b]).T/t; eye=torch.eye(len(a),len(a)+len(b),dtype=torch.bool); s=s.masked_fill(eye,-1e9)
    pos=(y[:,None]==torch.cat([y,-torch.ones(len(b),dtype=y.dtype)])[None])&~eye
    return -((s-s.logsumexp(1,keepdim=True))*pos).sum(1).div(pos.sum(1))
def build(path):
    w,d,q=torch.load(path); m=Student(w,d); m.load_state_dict(q); m.eval(); return runner(m)

if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="prepare": prepare(); sys.exit()
    name,mins,parts,start=sys.argv[1],float(sys.argv[2]),sys.argv[3].split("+"),sys.argv[4]; seed=int(sys.argv[5]) if len(sys.argv)>5 else 0; save="nosave" not in sys.argv
    torch.manual_seed(seed); w,d,q=torch.load(start); m=Student(w,d); m.load_state_dict(q); T=.15
    B=Batches(families=12,seed=seed); src=[(B,.5)]
    if "words" in parts: src.append((Words(seed+2),.35))
    if "windows" in parts: src.append((Windows(B.bg,seed+3),.15))
    total=sum(k for _,k in src); steps=0; seen=np.zeros(len(src))
    def loss():
        global steps,seen
        q=[f() for f,_ in src]; s=B.speech(); e=m(torch.cat([a[0] for a in q]+[s])); y=torch.cat([a[2]+1000*i for i,a in enumerate(q)]); k=len(y)
        l=anchors(aligned(e[:k],torch.cat([a[1].float() for a in q])),y,aligned(e[k:],torch.randint(50,120,(len(s),))),T).split([len(a[2]) for a in q])
        steps+=1; seen=seen*.98+.02*np.array([float(v.detach().mean()) for v in l])
        if steps%1000==0: print("loss per source",np.round(seen,3),flush=True)
        return sum(v.mean()*c/total for v,(_,c) in zip(l,src))
    fit(m,mins,loss); print(steps,"steps",flush=True); p=lab.L/f"{name}.pt"; torch.save((w,d,m.state_dict()),p)
    lab.evaluate(name,build(p),size_note=f"{nparam(m)} parameters",save=save)
