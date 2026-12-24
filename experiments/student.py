import sys,time,numpy as np,torch
from torch import nn
sys.path.insert(0,"experiments")
class Sep(nn.Module):
    def __init__(s,w,k,st=1):
        super().__init__(); s.k,s.st=k,st
        s.f=nn.Sequential(nn.Conv1d(w,w,k,stride=st,groups=w,bias=False),nn.Conv1d(w,w,1,bias=False),nn.BatchNorm1d(w),nn.ReLU())
    def forward(s,x):
        y=s.f(x); c=(s.k-1)//2
        return y+x[...,c:c+y.shape[-1]] if s.st==1 else y
class Student(nn.Module):
    """same input, hop and window as the Google model: 76 frames -> 1 vector, every 8 frames"""
    def __init__(s,w,d=32):
        super().__init__()
        s.net=nn.Sequential(nn.Conv1d(32,w,4,stride=2,bias=False),nn.BatchNorm1d(w),nn.ReLU(),Sep(w,5),Sep(w,5),Sep(w,3,2),Sep(w,5),Sep(w,3,2),Sep(w,4,1) if False else nn.Sequential(nn.Conv1d(w,w,4,groups=w,bias=False),nn.Conv1d(w,d,1)))
    def forward(s,x): return s.net(x.transpose(1,2)).transpose(1,2)
def nparam(m): return sum(p.numel() for p in m.parameters())
def pca(t,d):
    mu,sd=t.mean(0),t.std(0); u=(t-mu)/sd; u/=np.linalg.norm(u,axis=1,keepdims=True)
    l,V=np.linalg.eigh(u.T@u/len(u)); V=V[:,::-1][:,:d]; print("pca keeps",round(l[::-1][:d].sum()/l.sum(),3)); return (mu,sd,V)
def embedder(m):
    import bench as B
    def f(a,x=None):
        x=B.mel32(a) if x is None else x; T=(len(x)-76)//8+1
        if T<1: return np.zeros((0,32),"f4")
        with torch.no_grad(): return np.concatenate([m(torch.from_numpy(x[None,i*8:(min(i+20000,T)-1)*8+76]))[0].numpy() for i in range(0,T,20000)])
    return f
def train(w,mins,seed=0,d=32):
    torch.manual_seed(seed); r=np.random.default_rng(seed); D={}
    for s in("train","val"):
        for l in("pl","en"):
            z=np.load(f"data/distill/{s}-{l}.npz"); D[s,l]=dict(x=[z["clean"],z["n0"],z["n1"]],t=z["t"],n=z["steps"])
    P=pca(np.concatenate([D["train",l]["t"][::7] for l in("pl","en")]),d)
    for v in D.values():
        u=(v["t"]-P[0])/P[1]; v["t"]=(u/np.linalg.norm(u,axis=1,keepdims=True)@P[2]).astype("f4")
        fr=(v["n"]-1)*8+76; f0=np.r_[0,np.cumsum(fr)[:-1]]; t0=np.r_[0,np.cumsum(v["n"])[:-1]]; K=16
        ok=v["n"]>=K; v["idx"]=(f0[ok],t0[ok],v["n"][ok])
    def batch(s,b):
        X,Y=[],[]
        for l in("pl","en"):
            v=D[s,l]; f0,t0,n=v["idx"]; j=r.choice(len(n),b,p=n/n.sum()); o=(r.random(b)*(n[j]-15)).astype(int)
            fi=(f0[j]+o*8)[:,None]+np.arange(196); c=r.random(b)
            for q in range(3):
                k=(c*3).astype(int)==q; X.append(v["x"][q][fi[k]]); Y.append(v["t"][((t0[j]+o)[:,None]+np.arange(16))[k]])
        return torch.from_numpy(np.concatenate(X).astype("f4")),torch.from_numpy(np.concatenate(Y))
    m=Student(w,d); cos=lambda y,t: nn.functional.cosine_similarity(y,t,-1).mean()
    steps=None; t0=time.time(); opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-3); i=0
    while (p:=(time.time()-t0)/60/mins)<1:
        for g in opt.param_groups: g["lr"]=4e-3*min(1,p*20+.05)*(np.cos(np.pi*p)/2+.5)
        x,t=batch("train",64); loss=1-cos(m(x),t); opt.zero_grad(); loss.backward(); opt.step(); i+=1
    m.eval()
    with torch.no_grad(): v=np.mean([float(cos(m(x),t)) for x,t in(batch("val",128) for _ in range(20))])
    print(f"width {w}: {nparam(m)} params, {i} steps, val cosine to teacher {v:.3f}",flush=True)
    torch.save((w,d,m.state_dict()),f"data/distill/s{w}.pt"); return m
if __name__=="__main__":
    torch.set_num_threads(int(sys.argv[3])); train(int(sys.argv[1]),float(sys.argv[2]))
