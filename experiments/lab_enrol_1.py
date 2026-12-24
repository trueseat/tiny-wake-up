"""enrol-1: enrolment with simulated noisy copies of the takes and one merged multi-sample template. No training.
python experiments/lab_enrol_1.py copies            noisy copies of the validation takes -> data/lab/enrol-1-copies.pkl
python experiments/lab_enrol_1.py WEIGHTS.pt TAG [VARIANTS] [LIMIT]
A 3 clean takes (baseline)   B 9 separate takes (each clean, 15 dB, 5 dB)   C the 9 merged, cost = minimum per step
D 3 clean merged             E the 9 averaged per step                      F C cut to 4 medoids per step
G A + running mean           H C + running mean                             """
import sys; sys.path.insert(0,"experiments")
import itertools,json,pickle,time
from collections import defaultdict
import numpy as np
import lab
from lab import L,LEAD,TAIL
from tinywake.match import distances,unit
SNR=(15,5); COPIES=L/"enrol-1-copies.pkl"

def build(path):
    import torch
    from student import Student
    from metric import runner
    torch.set_num_threads(1); w,d,s=torch.load(path); m=Student(w,d); m.load_state_dict(s); m.eval(); return runner(m)

def make_copies():
    """Echo from a training room plus training noise, made from the same waves lab.py used for its takes"""
    import bench as B
    from tinywake.augment import Room,augment,rms
    mel=B.mel32; val=pickle.load(open(L/"val.pkl","rb")); room=Room(lab.D/"audio/rirs_noises/RIRS_NOISES","train")
    B.mel32=lambda a:a; lab._aug=lambda *a,**k:np.zeros(1,"f4")   # keep waves, skip the test clips
    i=0; out=[]; worst=0
    for part in(lab._val_real,lab._val_family):
        for t in part(0):
            row=[]
            for j,(a,n) in enumerate(t["take"]):
                m,n0=val[i]["take"][j]; worst=max(worst,float(np.abs(mel(a)-m).max())) if n==n0 and mel(a).shape==m.shape else np.inf
                level=rms(a[LEAD*160:(LEAD+n)*160])
                row.append([mel(augment(a,room,np.random.default_rng((77,i,j,k)),speech_level=level,echo=1,noisy=1,snr=(s,s))) for k,s in enumerate(SNR)])
            out.append(row); i+=1
    print(i,"of",len(val),"phrases; largest difference between rebuilt and stored clean takes",worst,flush=True); assert i==len(val) and worst<1e-3
    pickle.dump(out,open(COPIES,"wb"))

def align(r,q):
    """Pairs (step of r, step of q) on the best warp, whole against whole, up to twice as fast or slow, and its cost per step of r"""
    c=1-r@q.T; M,N=c.shape
    for steps in([(1,1),(1,2),(2,1)],[(1,1),(1,2),(2,1),(1,0),(0,1)]):  # the free steps only if lengths differ more than twofold
        d=np.full((M,N),np.inf); d[0,0]=c[0,0]; b={}
        for i in range(M):
            for j in range(N):
                for a,e in steps:
                    if i>=a and j>=e:
                        v=d[i-a,j-e]+c[i,j]+(c[i-1,j] if a==2 else 0)
                        if v<d[i,j]: d[i,j]=v; b[i,j]=(a,e)
        if np.isfinite(d[-1,-1]): break
    i,j=M-1,N-1; p=[(i,j)]
    while (i,j)!=(0,0):
        a,e=b[i,j]
        if a==2: p.append((i-1,j))
        if e==2: p.append((i,j-1))
        i,j=i-a,j-e; p.append((i,j))
    return p,d[-1,-1]/M

def merge(clean,copies=None):
    """clean: list of takes; copies: for each take a list of copies of equal length. Returns (samples, steps, size)"""
    n=len(clean); A=[[align(r,q) for q in clean] for r in clean]; r=int(np.argmin([sum(A[i][j][1] for j in range(n)) for i in range(n)])); M=len(clean[r]); T=[]
    for j in range(n):
        for v in [clean[j]]+(list(copies[j]) if copies else []):
            if j==r: T.append(v); continue
            s=np.zeros((M,v.shape[1]),"f4")
            for a,b in A[r][j][0]: s[a]+=v[b]
            T.append(unit(s))
    return np.stack(T)
def medoids(T,k=4):
    """the k samples of every step that leave the smallest total distance (all subsets tried)"""
    S=np.array(list(itertools.combinations(range(len(T)),k))); out=[]
    for t in T.transpose(1,0,2): c=1-t@t.T; out.append(t[S[c[:,S].min(-1).sum(0).argmin()]])
    return np.stack(out,1)
def evaluate(tag,model,variants="ABCDEFGH",limit=None,size_note="",save=True,per_hour=.5):
    """lab.evaluate with the enrolment swapped; variant A must give lab.evaluate's numbers"""
    val=pickle.load(open(L/"val.pkl","rb")); C=pickle.load(open(COPIES,"rb"))
    if limit: val=val[::limit]; C=C[::limit]
    raw=model(np.load(L/"val-neg.npy")); hz=12.5; mu,sd=raw.mean(0),raw.std(0)+1e-6; K=round(len(raw)/hz/3600*per_hour); g=int(1.5*hz)
    first=max(0,int(np.ceil((LEAD+25-76)/8))); crop=lambda e,n:e[first:int((LEAD+n+5-76)/8)+1]
    plain=lambda e:unit((e-mu)/sd)
    def running(e,quiet=first):
        """half of a 10 s running mean taken off; it starts from the sound before the phrase"""
        from scipy.signal import lfilter
        a=1/125; m0=e[:quiet].mean(0); m=lfilter([a],[1,a-1],e,axis=0,zi=((1-a)*m0)[None])[0]; return unit((e-(mu+.5*(m-mu)))/sd).astype("f4")
    E=[{k:[model(m) for m in t[k]] for k in("clean","noisy","near")}|{"take":[(model(m),n) for m,n in t["take"]],"copy":[[model(m) for m in x] for x in c]} for t,c in zip(val,C)]
    result={}; base=None
    for v in variants:
        t0=time.time(); N=running if v in "GH" else plain; neg=running(raw,125) if v in "GH" else plain(raw); res=defaultdict(list); who=[]
        S=[{k:[N(e) for e in t[k]] for k in("clean","noisy","near")} for t in E]; steps=[]; store=[]
        for i,(t,e,s) in enumerate(zip(val,E,S)):
            clean=[crop(N(x),n) for x,n in e["take"]]; copy=[[crop(N(x),n) for x in c] for c,(_,n) in zip(e["copy"],e["take"])]
            if v in "AG": Q=clean
            elif v=="B": Q=clean+[x for c in copy for x in c]
            else:
                T=merge(clean,None if v=="D" else copy)
                if v=="E": Q=[unit(T.mean(0))]
                else: Q=[T if v!="F" else medoids(T)]
            store.append(sum(q.size for q in Q)); near=(lambda s:np.min([distances(q if q.ndim==2 else Merged(q),s) for q in Q],axis=0))
            d=near(neg).copy(); pk=[]
            for _ in range(K+1): j=int(d.argmin()); pk.append(d[j]); d[max(0,j-g):j+g]=np.inf
            th=pk[-1]; miss=lambda X:[near(x).min()>=th for x in X]; k=t["kind"]; r={k+"_clean":miss(s["clean"]),k+"_noisy":miss(s["noisy"]),"near_"+k:[not m for m in miss(s["near"])]}
            if k=="real": r["real_other"]=miss([S[u]["clean"][0] for u in range(len(val)) if val[u]["kind"]=="real" and val[u]["phrase"]==t["phrase"] and u!=i])
            for a,b in r.items(): res[a]+=b
            who.append({a:(len(b),float(np.sum(b))) for a,b in r.items() if len(b)}); steps.append(th)
        r={k:round(100*float(np.mean(x)),1) for k,x in res.items()}
        sc=lambda q:(q["real_noisy"]+q["real_other"]+q["family_noisy"]+(q["near_real"]+q["near_family"])/2)/4
        def boot(who):
            b=np.random.default_rng(0); out=[]
            for _ in range(300):
                q=defaultdict(lambda:[0,0.])
                for i in b.integers(len(who),size=len(who)):
                    for k,(n,x) in who[i].items(): q[k][0]+=n; q[k][1]+=x
                q={k:100*x/n for k,(n,x) in q.items()}; out.append([sc(q),q["real_noisy"],q["real_other"],q["family_noisy"]])
            return np.array(out)
        bt=boot(who); r["score"]=round(sc(r),1); r["plus_minus"]=round(float(bt[:,0].std()),1); base=bt if base is None else base
        # same people drawn in both, so this is the standard error of the difference
        r["paired_vs_"+variants[0]]=dict(zip(("score","real_noisy","real_other","family_noisy"),[f"{x:+.1f} se {y:.1f}" for x,y in zip((bt-base).mean(0),(bt-base).std(0))]))
        r=dict(name=f"enrol-1 {tag} {v}",size=size_note,**r,threshold=round(float(np.mean(steps)),3),template_numbers=round(float(np.mean(store))),seconds=round(time.time()-t0)); print(json.dumps(r),flush=True); result[v]=r
        if save: open(L/"results.jsonl","a").write(json.dumps(r)+"\n")
    return result
class Merged:
    """(samples, steps, size): match.distances only needs `take @ stream.T`, so the best sample per step goes there"""
    def __init__(s,T): s.T=T
    def __matmul__(s,x): c,m,d=s.T.shape; return (s.T.reshape(-1,d)@x).reshape(c,m,-1).max(0)

if __name__=="__main__":
    if sys.argv[1]=="copies": make_copies()
    else:
        import torch
        lim=int(sys.argv[4]) if len(sys.argv)>4 else None; n=sum(p.numel() for k,p in torch.load(sys.argv[1])[2].items() if "running" not in k and "num_b" not in k)
        evaluate(sys.argv[2],build(sys.argv[1]),sys.argv[3] if len(sys.argv)>3 else "ABCDEFGH",lim,f"{n} parameters",save=lim is None)
