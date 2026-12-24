"""matcher-1: score = (1-beta)*mean + beta*(worst 1/parts of the take) along the warping path; `gap` charges
skipped stream steps. No training.   python experiments/lab_matcher_1.py check | run s64 | run r-copy   (s64 first: it picks the settings)
build(path) returns the model callable for lab.evaluate; matcher(beta,gap,parts) returns the match= function."""
import sys,json,hashlib; sys.path.insert(0,"experiments")
import numpy as np
from collections import defaultdict

def matcher(beta=0.,gap=0.,parts=3):
    def back(a,k):
        o=np.full_like(a,1e3); n=a.shape[-1]
        if k<n: o[...,k:]=a[...,:n-k]
        return o
    def f(take,stream):
        cost=(1-take@stream.T).astype("f4"); m,n=cost.shape
        P=np.zeros_like(cost); P[0]=cost[0]; Q=P.copy(); tot=cost[0]; old=np.full(n,1e3,"f4")
        for i in range(1,m):
            sk=gap*back(cost[i],1) if gap else np.zeros(n,"f4")
            c=np.stack([back(tot,1)+cost[i],back(tot,2)+cost[i]+sk,back(old,1)+cost[i-1]+cost[i]]); w=c.argmin(0); N=np.zeros_like(P)
            # rows before i come from the path being extended; rows i-1 and i are set below
            N[:i]=np.where(w==0,back(P[:i],1),np.where(w==1,back(P[:i],2),back(Q[:i],1)))
            N[i]=cost[i]+(w==1)*sk; N[i-1]=np.where(w==2,cost[i-1],N[i-1])
            Q,P=P,N; old,tot=tot,c.min(0)
        s=P.mean(0)
        if beta:
            L=min(m,max(2,int(np.ceil(m/parts)))); W=np.max([P[j:j+L].mean(0) for j in range(m-L+1)],axis=0); s=(1-beta)*s+beta*W
        return s
    return f

def build(path):
    import torch
    from metric import runner
    from student import Student
    w,d,s=torch.load(path); m=Student(w,d); m.load_state_dict(s); m.eval(); return runner(m)

def cached(model):
    C={}
    def f(x):
        k=hashlib.sha1(np.ascontiguousarray(x)).digest()
        if k not in C: C[k]=model(x)
        return C[k]
    return f

def evaluate(name,model,match,val,note):
    """lab.evaluate itself, listening in on its match calls to recover each trial."""
    import lab
    calls=[]; big=len(model(np.load(lab.L/"val-neg.npy"))); K=round(big/12.5/3600*.5); g=int(1.5*12.5)
    def spy(q,s):
        d=match(q,s); calls.append(d if len(s)==big else float(d.min())); return d
        # three takes in a row for every stream
    r=lab.evaluate(name,model,match=spy,size_note=note,save=f'"name": "{name}"' not in open(lab.L/'results.jsonl').read())
    it=iter(calls); nxt=lambda: np.min([next(it) for _ in range(3)],axis=0); units=[]
    for t in val:
        i=len(units); buf=[next(it)]  # negatives
        d=np.min([buf[0],next(it),next(it)],axis=0); pk=[]
        for _ in range(K+1): j=int(d.argmin()); pk.append(d[j]); d[max(0,j-g):j+g]=np.inf
        th=pk[-1]; k=t["kind"]; u={}
        u[k+"_clean"]=[nxt()>=th for _ in t["clean"]]; u[k+"_noisy"]=[nxt()>=th for _ in t["noisy"]]; n=[nxt()<th for _ in t["near"]]; u["near_"+k]=n
        if k=="real": u["real_other"]=[nxt()>=th for v in val if v["kind"]=="real" and v["phrase"]==t["phrase"] and v is not t]
        else:
            for q,l in enumerate(("sound","word","swap")): u["fam_"+l]=n[3*q:3*q+3]
        units.append({k:(len(v),float(sum(v))) for k,v in u.items()})
    assert next(it,None) is None
    a=total(units,range(len(units)))
    for k in a:
        if k in r: assert abs(a[k]-r[k])<.12,(k,a[k],r[k])
    print("   split",{k:round(a[k],1) for k in("fam_sound","fam_word","fam_swap","near_real")},flush=True); return r,units
def total(units,idx):
    q=defaultdict(lambda:[0,0.])
    for i in idx:
        for k,(n,x) in units[i].items(): q[k][0]+=n; q[k][1]+=x
    a={k:100*x/n for k,(n,x) in q.items()}
    a["near"]=(a["near_real"]+a["near_family"])/2; a["score"]=(a["real_noisy"]+a["real_other"]+a["family_noisy"]+a["near"])/4; return a
def paired(A,B):
    """B minus A with a standard error over the same resampled speakers and families"""
    r=np.random.default_rng(0); n=len(A); a,b=total(A,range(n)),total(B,range(n)); S=[]
    for _ in range(500): i=r.integers(n,size=n); x,y=total(A,i),total(B,i); S.append({k:y[k]-x[k] for k in x})
    return {k:f"{b[k]-a[k]:+.1f}+-{np.std([s[k] for s in S]):.1f}" for k in("score","real_clean","real_noisy","real_other","family_noisy","near_real","near_family","fam_sound","fam_word","fam_swap")}

if __name__=="__main__":
    if sys.argv[1]=="check":
        from tinywake.match import distances,unit
        r=np.random.default_rng(0)
        for m in(3,10,17):
            q,s=unit(r.normal(size=(m,32)).astype("f4")),unit(r.normal(size=(4000,32)).astype("f4"))
            print(m,np.abs(matcher()(q,s)-distances(q,s))[2*m:].max(),(matcher(.5)(q,s)>=matcher()(q,s)-1e-5).all(),(matcher(0,1)(q,s)>=matcher()(q,s)-1e-5).all())
            s[100:100+m]=q; print("  copy in stream:",matcher(.5,1,2)(q,s)[100+m-1])
    else:
        import lab,pickle,torch
        torch.set_num_threads(1); val=[{k:v for k,v in t.items()} for t in pickle.load(open(lab.L/"val.pkl","rb"))]
        J=lab.L/"matcher-1-trials.json"; out=json.load(open(J)) if J.exists() else {}; plan=[(0.,0.,3),(.25,0.,3),(.5,0.,3),(.75,0.,3)]
        for tag,path,note in(("s64","data/distill/s64.pt","33120 parameters"),("r-copy","data/lab/r-copy.pt","4464 parameters")):
            if tag!=sys.argv[2]: continue
            f=cached(build(path)); R={}
            def go(c):
                if c in R: return
                print(tag,"beta %s gap %s parts %s"%c,flush=True); R[c]=evaluate(f"matcher-1 {tag} b{c[0]} g{c[1]} p{c[2]}",f,matcher(*c),val,note)
                if c!=plan[0]: print("   change",json.dumps(paired(R[plan[0]][1],R[c][1])),flush=True)
            for c in plan: go(c)
            if tag=="s64":   # settings chosen on the large model only
                S=lambda c:R[c][0]["score"]; b=min(plan,key=S)[0]; bw=min(plan[1:],key=S)[0]
                extra=[(b,.5,3),(b,1.,3),(bw,0.,2)]
                if b: extra.append((0.,.5,3))
            else: extra=[eval(c) for c in out["s64"] if eval(c) not in plan]  # same settings as s64
            for c in extra: go(c)
            if tag=="s64": print("CHOSEN on s64:",min(R,key=S),flush=True)
            out[tag]={str(c):v[1] for c,v in R.items()}
        json.dump(out,open(J,"w"))
