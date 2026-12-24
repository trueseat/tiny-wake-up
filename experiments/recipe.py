"""Which training recipe works for a tiny network? Same size and time, different goals.
python experiments/recipe.py NAME WIDTH MINUTES COPY_WEIGHT METRIC_WEIGHT TEMPERATURE [START.pt]
The copy goal uses real Polish and English speech with Google's network as the example."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from torch.nn import functional as F
from metric import Batches,aligned,supcon,fit,runner
from student import Student,nparam,pca

class Copy:
    """(b,196,32) real speech and (b,16,d) reduced Google outputs"""
    def __init__(s,d=32,seed=1):
        s.r=np.random.default_rng(seed); s.D=[]
        for l in("pl","en"):
            z={k:np.load(lab.L/f"bg-{l}-{k}.npy",mmap_mode="r") for k in("clean","n0","n1","t","steps")}; s.D.append(dict(x=[z["clean"],z["n0"],z["n1"]],t=z["t"],n=np.array(z["steps"])))
        P=pca(np.concatenate([v["t"][::7] for v in s.D]),d)
        for v in s.D:
            u=(v["t"]-P[0])/P[1]; v["t"]=(u/np.linalg.norm(u,axis=1,keepdims=True)@P[2]).astype("f4")
            n=v["n"]; f0=np.r_[0,np.cumsum((n-1)*8+76)[:-1]]; t0=np.r_[0,np.cumsum(n)[:-1]]; ok=n>=16; v["at"]=(f0[ok],t0[ok],n[ok])
    def __call__(s,b=64):
        X,Y=[],[]
        for v in s.D:
            f0,t0,n=v["at"]; j=s.r.choice(len(n),b,p=n/n.sum()); o=(s.r.random(b)*(n[j]-15)).astype(int); fi=(f0[j]+o*8)[:,None]+np.arange(196); c=s.r.integers(3,size=b)
            for q in range(3):
                k=c==q; X.append(v["x"][q][fi[k]]); Y.append(v["t"][((t0[j]+o)[:,None]+np.arange(16))[k]])
        return torch.from_numpy(np.concatenate(X).astype("f4")),torch.from_numpy(np.concatenate(Y))

if __name__=="__main__":
    name,w,mins,wc,wm,t=sys.argv[1],int(sys.argv[2]),*map(float,sys.argv[3:7]); torch.set_num_threads(1); torch.manual_seed(0)
    m=Student(w)
    if len(sys.argv)>7: m.load_state_dict(torch.load(sys.argv[7])[2])
    B=Batches() if wm else None; C=Copy() if wc else None
    def loss():
        l=0.
        if wc: x,y=C(); l=l+wc*(1-F.cosine_similarity(m(x),y,-1).mean())
        if wm:
            x,n,y=B(); s=B.speech(); e=m(torch.cat([x,s])); k=len(x)
            l=l+wm*supcon(aligned(e[:k],n),y,aligned(e[k:],torch.randint(50,120,(len(s),))),t)
        return l
    if mins: fit(m,mins,loss); torch.save((w,32,m.state_dict()),lab.L/f"{name}.pt")
    lab.evaluate(name,runner(m),size_note=f"{nparam(m)} parameters")
