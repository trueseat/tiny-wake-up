"""audit: distances of every validation trial, kept so that threshold rules can be compared.
python experiments/final_audit.py MODEL...     models: copy s64 classic hash softdtw; writes data/lab/final-audit-MODEL.pkl"""
import sys,time,pickle; sys.path.insert(0,"experiments")
import numpy as np,lab
from tinywake.match import distances,unit
def load(w):  # copied from after_speech.py, which runs its evaluations when imported
    import torch; torch.set_num_threads(1)
    if w=="classic": import lab_classic_1 as C; return C.build(lab.L/"classic-1-warp12.pt"),dict(see=13,hop=4)
    if w=="hash": import lab_hash_1 as H; return H.build(lab.L/"hash-1-pcen.npz"),dict(see=31,hop=4)
    from student import Student; from metric import runner
    a,d,s=torch.load("data/distill/s64.pt" if w=="s64" else "data/lab/r-copy.pt"); m=Student(a,d); m.load_state_dict(s); m.eval(); return runner(m),dict(see=76,hop=8)
LEAD=lab.LEAD
def model(w):
    if w=="softdtw": import lab_softdtw_1 as S; return S.build(lab.L/"softdtw-1-copy20.pt"),dict(see=76,hop=8)
    return load(w)
def level(m):  # log10 power of the loud frames
    e=(10.**m.astype("f8")).mean(1); return np.log10(np.sort(e)[-max(1,len(e)*3//10):].mean())
def main(w):
    t0=time.time(); f,k=model(w); see,hop=k["see"],k["hop"]; hz=100/hop; g=int(1.5*hz)
    val=pickle.load(open(lab.L/"val.pkl","rb")); raw=np.load(lab.L/"val-neg.npy"); e=f(raw); mu,sd=e.mean(0),e.std(0)+1e-6; N=lambda x:unit((x-mu)/sd); neg=N(e)
    tr=np.concatenate([f(np.asarray(z[len(z)//3:len(z)//3+120000],"f4")) for l in lab.background().values() for z in l]); mt,st=tr.mean(0),tr.std(0)+1e-6; M=lambda x:unit((x-mt)/st); negt=M(e)
    q0=np.random.default_rng(12); C=[]
    for t in val:
        c={}
        for s in("clean","noisy","near"):
            c[s]=[]
            for m in t[s]:
                j=int(q0.integers(len(raw)-600)); p=raw[j:j+600]; r=m[LEAD-30:]
                c[s].append([f(m),f(np.concatenate([p,r])),f(np.concatenate([np.maximum(p+(level(m[LEAD:-lab.TAIL])-level(p)),-8),r]))])
        c["take"]=[f(m) for m,_ in t["take"]]; C.append(c)
    skip=[0]+[int(np.ceil((630-see)/hop))]*2
    a=max(0,int(np.ceil((LEAD+min(25,see//3)-see)/hop))); out=[]
    for i,t in enumerate(val):
        cut=[(a,int((LEAD+n+5-see)/hop)+1) for _,n in t["take"]]
        q=[N(x)[u:v] for x,(u,v) in zip(C[i]["take"],cut)]; qt=[M(x)[u:v] for x,(u,v) in zip(C[i]["take"],cut)]
        near=lambda s:np.min([distances(x,s) for x in q],0); d=near(neg); pk=[]; y=d.copy()
        for _ in range(1000):
            j=int(y.argmin()); 
            if y[j]>=1e3: break
            pk.append((j,y[j])); y[max(0,j-g):j+g]=np.inf
        dt=np.min([distances(x,negt) for x in qt],0); y=dt.copy()
        for _ in range(4): j=int(y.argmin()); tht=y[j]; y[max(0,j-g):j+g]=np.inf
        tests={s:np.array([[near(N(x))[z:].min() for x,z in zip(v,skip)] for v in C[i][s]]) for s in("clean","noisy","near")}
        o=[C[j]["clean"][0] for j,u in enumerate(val) if u["kind"]=="real"==t["kind"] and u["phrase"]==t["phrase"] and j!=i]
        tests["other"]=np.array([[near(N(x))[z:].min() for x,z in zip(v,skip)] for v in o]).reshape(-1,3)
        nt=lambda x:np.min([distances(y,M(x)) for y in qt],0).min(); tr_miss={s:np.array([nt(v[0]) for v in C[i][s]])>=tht for s in("clean","noisy","near")}; tr_miss["other"]=np.array([nt(v[0]) for v in o])>=tht
        tt=np.array([[distances(q[b],N(C[i]["take"][c])).min() for c in range(3)] for b in range(3)])
        out.append(dict(kind=t["kind"],phrase=t["phrase"],peaks=np.array(pk),d=d.astype("f4"),tests=tests,train_norm=tr_miss,tt=tt,steps=[len(x) for x in q]))
    pickle.dump(dict(hz=hz,n=len(neg),trials=out),open(lab.L/f"final-audit-{w}.pkl","wb")); print(w,"done",round(time.time()-t0),"s",flush=True)
if __name__=="__main__":
    for w in sys.argv[1:]: main(w)
