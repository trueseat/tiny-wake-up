"""final-enrol: free add-ons at enrolment and matching time, scored after quiet AND after 6 s of other speech. No training.
    from final_enrol import final_score
    final_score("my-net", model, see=76, hop=8)      # model as for lab.evaluate: mel (frames,32) -> (steps,size)
returns {"after quiet":..., "after speech":..., "mean":...} with the recommended add-ons (RECOMMENDED below).
final_score(..., **OFF) gives exactly lab.evaluate(before=0) and lab.evaluate(before=600).
python experiments/final_enrol.py r-copy|s64|classic SETTING[,SETTING...]|final [smoke]      (final: through final_score)
Settings are letters, joined freely:  A nothing   E 3 takes and 6 noisy copies averaged into one   C the same 9, best per step
  S like E, plus the same 9 heard right after other speech (18 averaged)   R half of a 10 s running mean removed
  1 / 2 MFCC joined at weight .1 / .2.   So G of lab_enrol_1 is R here and H is CR."""
import sys; sys.path.insert(0,"experiments")
import json,pickle,time
from collections import defaultdict
import numpy as np
import lab
from lab import L,LEAD
from lab_enrol_1 import COPIES,Merged,merge
from lab_fusion_1 import DCT
from tinywake.match import distances,unit
OFF=dict(copies=None,running=0,mfcc=0)

def setting(s): return dict(copies="mean" if "E" in s else "speech" if "S" in s else "min" if "C" in s else None,running=.5 if "R" in s else 0,mfcc=.1 if "1" in s else .2 if "2" in s else 0)
def cepstra(x,T,see,hop):
    """lab_fusion_1.mfcc for any view and step: two 4-frame means ending 4 frames before the view does"""
    c=np.asarray(x,"f4")@DCT; s=np.concatenate([np.zeros((1,13)),np.cumsum(c,0,dtype="f8")]); i=np.arange(T)*hop+see-12
    return np.concatenate([(s[i+4]-s[i])/4,(s[i+8]-s[i+4])/4],1).astype("f4")

class Bench:
    """Everything the network has to compute, once per model; score() is then cheap"""
    def __init__(s,model,see=76,hop=8,limit=None):
        s.see,s.hop,s.hz=see,hop,100/hop; both=lambda x:(lambda e:(e,cepstra(x,len(e),see,hop)))(model(x))
        full=pickle.load(open(L/"val.pkl","rb")); C=pickle.load(open(COPIES,"rb")); raw=np.load(L/"val-neg.npy",mmap_mode="r")
        s.val=full[::limit]; C=C[::limit]; s.neg=both(np.load(L/"val-neg.npy")); s.stat=[(e.mean(0),e.std(0)+1e-6) for e in s.neg]
        s.first=max(0,int(np.ceil((LEAD+min(25,see//3)-see)/hop))); s.moved=480//hop  # quiet lead of 150 frames replaced by 600+30
        bg=[v[0] for v in lab.background().values()]; r=np.random.default_rng(31)      # training speech, never the test's
        def spoken(m): b=bg[int(r.integers(len(bg)))]; j=int(r.integers(len(b)-600)); return np.concatenate([np.asarray(b[j:j+600],"f4"),m[LEAD-30:]])
        s.take=[[(n,[both(x) for x in(m,*c)],[both(spoken(x)) for x in(m,*c)]) for (m,n),c in zip(t["take"],cs)] for t,cs in zip(s.val,C)]
        s.clips={}
        for before in(0,600):
            q0=np.random.default_rng(12)  # the same draws, in the same order, as lab.evaluate
            def put(m):
                if not before: return m
                j=int(q0.integers(len(raw)-before)); return np.concatenate([raw[j:j+before],m[LEAD-30:]])
            s.clips[before]=[{k:[both(put(m)) for m in t[k]] for k in("clean","noisy","near")} for t in s.val]
    def norm(s,p,running,mfcc,start=None):
        def one(e,st):
            mu,sd=st
            if not running: return unit((e-mu)/sd)
            from scipy.signal import lfilter
            a=s.hop/1000; m0=e[:start or s.first].mean(0); m=lfilter([a],[1,a-1],e,axis=0,zi=((1-a)*m0)[None])[0]; return unit((e-(mu+running*(m-mu)))/sd).astype("f4")
        x=one(p[0],s.stat[0])
        return np.concatenate([(1-mfcc)**.5*x,mfcc**.5*one(p[1],s.stat[1])],1).astype("f4") if mfcc else x
    def templates(s,takes,N,copies):
        crop=lambda p,n,o=0: N(p)[o+s.first:o+int((LEAD+n+5-s.see)/s.hop)+1]
        q=[[crop(p,n) for p in quiet] for n,quiet,_ in takes]
        if copies is None: return [x[0] for x in q]
        more=[x[1:]+([crop(p,n,s.moved) for p in spoken] if copies=="speech" else []) for x,(n,_,spoken) in zip(q,takes)]
        T=merge([x[0] for x in q],more); return [Merged(T)] if copies=="min" else [unit(T.mean(0))]
    def score(s,name,copies=None,running=0,mfcc=0,size_note="",save=True,per_hour=.5):
        t0=time.time(); N=lambda p,**k: s.norm(p,running,mfcc,**k); neg=N(s.neg,start=round(10*s.hz)); K=round(len(neg)/s.hz/3600*per_hour); g=int(1.5*s.hz)
        near=lambda Q,x: np.min([distances(q,x) for q in Q],axis=0); Q=[]; TH=[]
        for t in s.take:
            Q.append(s.templates(t,N,copies)); d=near(Q[-1],neg).copy()
            for _ in range(K+1): j=int(d.argmin()); th=d[j]; d[max(0,j-g):j+g]=np.inf
            TH.append(th)
        out={}; boots=[]
        for before,label in((0,"after quiet"),(600,"after speech")):
            skip=max(0,int(np.ceil((before+30-s.see)/s.hop))) if before else 0; E=[{k:[N(p) for p in c[k]] for k in c} for c in s.clips[before]]; res=defaultdict(list); who=[]
            for i,(t,e) in enumerate(zip(s.val,E)):
                miss=lambda X:[near(Q[i],x)[skip:].min()>=TH[i] for x in X]; k=t["kind"]
                r={k+"_clean":miss(e["clean"]),k+"_noisy":miss(e["noisy"]),"near_"+k:[not m for m in miss(e["near"])]}
                if k=="real": r["real_other"]=miss([E[u]["clean"][0] for u,v in enumerate(s.val) if v["kind"]=="real" and v["phrase"]==t["phrase"] and u!=i])
                for a,b in r.items(): res[a]+=b
                who.append({a:(len(b),float(np.sum(b))) for a,b in r.items() if len(b)})
            r={k:round(100*float(np.mean(v)),1) for k,v in res.items()}; b=boot(who); boots.append(b); r["score"]=round(points(r),1); r["plus_minus"]=round(float(b.std()),1); out[label]=r
        out["mean"]=round((out["after quiet"]["score"]+out["after speech"]["score"])/2,2); out["boot"]=np.mean(boots,0)
        rows=[dict(name=f"{name}, {l}",size=size_note,**out[l],seconds=round(time.time()-t0)) for l in("after quiet","after speech")]
        for r in rows:
            print(json.dumps(r),flush=True)
            if save: open(L/"results.jsonl","a").write(json.dumps(r)+"\n")
        print(f"{name}: quiet {out['after quiet']['score']} speech {out['after speech']['score']} MEAN {out['mean']} +- {out['boot'].std():.1f}",flush=True); return out
def points(q): return (q["real_noisy"]+q["real_other"]+q["family_noisy"]+(q["near_real"]+q["near_family"])/2)/4
def boot(who):
    """same draws as lab.evaluate, so two settings can be compared person by person"""
    b=np.random.default_rng(0); out=[]
    for _ in range(300):
        q=defaultdict(lambda:[0,0.])
        for i in b.integers(len(who),size=len(who)):
            for k,(n,x) in who[i].items(): q[k][0]+=n; q[k][1]+=x
        out.append(points({k:100*x/n for k,(n,x) in q.items()}))
    return np.array(out)

RECOMMENDED=setting("E2")  # 9 copies averaged and MFCC at .2; the running mean R only helps after quiet
def final_score(name,model,see=76,hop=8,size_note="",save=True,**change):
    """The full score of a model with the recommended add-ons, after quiet, after speech and their mean"""
    return Bench(model,see,hop).score(name,**(RECOMMENDED|change),size_note=size_note,save=save)

if __name__=="__main__":
    import torch; torch.set_num_threads(1)
    who,what=sys.argv[1],sys.argv[2].split(","); smoke=sys.argv[-1]=="smoke"
    if who=="classic": from lab_classic_1 import build; m,see,hop=build(L/"classic-1-warp12.pt"),13,4
    else:
        from lab_enrol_1 import build; see,hop=76,8; m=build("data/distill/s64.pt" if who=="s64" else L/"r-copy.pt")
    if what==["final"]:
        r=final_score(f"final-enrol {who} recommended",m,see,hop,save=not smoke); d=r["boot"]-pickle.load(open(L/f"final-enrol-{who}-boot.pkl","rb"))["A"]["boot"]
        print(f"   recommended against A, same people: {d.mean():+.1f} se {d.std():.1f}",flush=True); sys.exit()
    t0=time.time(); B=Bench(m,see,hop,3 if smoke else None); print("network done",round(time.time()-t0),"s",flush=True)
    keep=L/f"final-enrol-{who}-boot.pkl"; seen=pickle.load(open(keep,"rb")) if keep.exists() and not smoke else {}
    for w in what:
        r=B.score(f"final-enrol {who} {w}",**setting(w),save=not smoke); seen[w]=r
        if "A" in seen: d=r["boot"]-seen["A"]["boot"]; print(f"   {w} against A, same people: {d.mean():+.1f} se {d.std():.1f}",flush=True)
        if not smoke: pickle.dump(seen,open(keep,"wb"))
