"""final-linear: the 699-parameter linear model, repaired so that a phrase after speech matches takes made in quiet.
python experiments/final_linear.py train NAME FRONT RANK MINUTES [SEED]     scores with before=0 and before=600
python experiments/final_linear.py lda FRONT...                              closed-form screen of front ends (no gradient)
python experiments/final_linear.py eval NAME [8bit] [mfcc]
FRONT: log | band:S (PCEN, running mean per band with rate S) | broad:S (one running level over all bands)
build(path) returns the callable for lab.evaluate (see=13, hop=4)."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from torch.nn import functional as F
from scipy.linalg import eigh
from scipy.signal import lfilter
import lab_classic_1 as C
from lab_classic_1 import Linear,SEE,HOP
from metric import Batches,fit
HIST=160   # frames of earlier sound used only to start the running mean
def prep(x,front):
    x=np.asarray(x,"f4")
    if front=="log": return x
    kind,S=front.split(":"); S=float(S); E=10.**(x-2)
    if kind=="broad": E=E.mean(-1,keepdims=True)
    M=lfilter([S],[1,S-1],E,axis=-2,zi=(1-S)*E[...,:30,:].mean(-2,keepdims=True))[0]
    return np.concatenate([x,np.broadcast_to(np.log10(1e-6+M),x.shape)],-1).astype("f4")
def make(rank,front): return Linear(rank,"log" if front=="log" else "pcen")
class After(Batches):
    """Batches where half the clips follow real speech that stops 0-30 frames before the phrase (added to the clip's own
    quiet or noise). The running mean starts HIST frames earlier: speech for those, the clip's own lead for the others."""
    def __init__(s,front,seed=0): super().__init__(seed=seed); s.front=front; s.q=np.random.default_rng(seed+50)
    def crops(s,b,T):
        out=[]
        for l in("pl","en"):
            z=s.bg[l][s.q.integers(2)]; j=s.q.integers(len(z)-T,size=b//2+1); out.append(z[j[:,None]+np.arange(T)])
        return s.q.permutation(np.concatenate(out).astype("f4"))[:b]
    def get(s,neg=96):
        x,n,y=s(); x=x.numpy(); k=len(x); lead=lab.T_LEAD
        x=np.concatenate([x[np.arange(k)[:,None],s.q.integers(0,60,size=(k,HIST))],x],1)
        after=s.q.random(k)<.5; i=np.flatnonzero(after); g=s.q.integers(0,31,size=len(i)); sp=s.crops(len(i),HIST+lead)
        for a,gap,w in zip(i,g,sp): e=HIST+lead-gap; x[a,:e]=np.log10(10.**x[a,:e]+10.**w[:e])
        x=np.concatenate([x,s.crops(neg,HIST+lab.T_FRAMES)]); return torch.from_numpy(prep(x,s.front)[:,HIST:]),n,y,after
def path_cost(c,n):
    """match.distances minimum over the stream; the best path is found without gradient, then its costs are summed"""
    P,I,T=c.shape; q=c.detach(); pad=lambda r,k: F.pad(r[:,:-k],(k,0),value=1e3); before,last=None,q[:,0]; D=[last]; W=[None]
    with torch.no_grad():
        for i in range(1,I):
            a,b=pad(last,1),pad(last,2); best=torch.minimum(a,b); w=(b<a).long()
            if i>1: f=pad(before,1)+q[:,i-1]; w[f<best]=2; best=torch.minimum(best,f)
            before,last=last,best+q[:,i]; D.append(last); W.append(w)
        r=torch.arange(P); j=torch.stack(D,1)[r,n-1].argmin(1); i=n-1; mask=torch.zeros_like(q); W[0]=torch.zeros_like(W[1]); W=torch.stack(W,1)
        for _ in range(I):
            live=i>=0; mask[r[live],i[live],j[live]]=1
            w=W[r,i.clamp(min=0),j]; w[i<=0]=0; two=live&(w==2)
            mask[r[two],i[two]-1,j[two]]=1                            # "faster": two take steps on one stream step
            i=torch.where(w==2,i-2,i-1); j=(j-torch.where(w==1,2,1)).clamp(min=0)
    return (c*mask).sum((1,2))/n
def warp_loss(m,B,r,t=.05,anchors=160):
    """as lab_classic_1.warp_loss, but the takes (anchors) are always clips in quiet, as at enrolment"""
    z,n,y,after=B.get(); e=m(z); k=len(y); s=e[k:].flatten(0,1); e=F.normalize((e-s.mean(0))/(s.std(0)+1e-6),dim=-1); Y=y.numpy()
    A=np.flatnonzero(~after); A=r.choice(A,min(anchors,len(A)),replace=False); J=[]
    for a in A:
        f=Y[a]//4; v=[u for u in range(4*f,4*f+4) if u!=Y[a]]
        J.append(np.r_[r.choice([j for j in np.flatnonzero(Y==Y[a]) if j!=a]),[r.choice(np.flatnonzero(Y==u)) for u in v],r.choice(np.flatnonzero(Y//4!=f),6),k+r.integers(len(e)-k,size=4)])
    J=np.array(J); w=J.shape[1]; first=int(np.ceil((lab.T_LEAD+SEE//3-SEE)/HOP)); L=torch.clamp((lab.T_LEAD+n[A]+5-SEE)//HOP+1,max=e.shape[1])-first
    q=e[A,first:first+int(L.max())]; c=1-torch.matmul(q[:,None],e[J.ravel()].reshape(len(A),w,*e.shape[1:]).transpose(2,3))
    return F.cross_entropy(-path_cost(c.flatten(0,1),L.repeat_interleave(w)).reshape(len(A),w)/t,torch.zeros(len(A),dtype=torch.long))
def run(m,front):
    def f(x):
        T=(len(x)-SEE)//HOP+1
        if T<1: return np.zeros((0,2*m.rank),"f4")
        z=prep(x,front)
        with torch.no_grad(): return np.concatenate([m(torch.from_numpy(z[i*HOP:(min(i+20000,T)-1)*HOP+SEE])[None])[0].numpy() for i in range(0,T,20000)])
    return f
def load(path): q=torch.load(path); m=make(q["rank"],q["front"]); m.load_state_dict(q["state"]); return m.eval(),q["front"]
def build(path): return run(*load(path))
def both(name,f,note,save=True):
    s=[lab.evaluate(f"{name}, {w}",f,see=SEE,hop=HOP,size_note=note,before=b,save=save)["score"] for b,w in((0,"after quiet"),(600,"after speech"))]
    print("MEAN",name,round(sum(s)/2,2),flush=True)
def lda(front,batches=150,k=16):
    B=After(front); fr="log" if front=="log" else "pcen"; Sw=np.zeros((96,96)); M=[]
    for _ in range(batches):
        z,n,y,_a=B.get(2); z=z[:len(y)]; e=C.splice(z,fr); first=(lab.T_LEAD+SEE//3-SEE)/HOP; last=((lab.T_LEAD+n+5-SEE)/HOP).clamp(max=e.shape[1]-1).float()
        at=(first+(last-first)[:,None]*torch.linspace(0,1,12)[None]).round().long(); X=e[torch.arange(len(e))[:,None],at].double().numpy().reshape(80,4,12,96)
        m=X.mean(1); X=(X-m[:,None]).reshape(-1,96); Sw+=X.T@X/len(X)/batches; M.append(m.reshape(-1,96))
    V=eigh(np.cov(np.concatenate(M).T),Sw+1e-2*np.trace(Sw)/96*np.eye(96))[1][:,::-1][:,:k].astype("f4"); W=torch.from_numpy(V.copy())
    def f(x):
        T=(len(x)-SEE)//HOP+1
        if T<1: return np.zeros((0,k),"f4")
        z=prep(x,front); return np.concatenate([(C.splice(torch.from_numpy(z[i*HOP:(min(i+20000,T)-1)*HOP+SEE])[None],fr)[0]@W).numpy() for i in range(0,T,20000)])
    return f
def params(m): return f"{sum(p.numel() for p in m.parameters())} parameters"
if __name__=="__main__":
    torch.set_num_threads(1); a=sys.argv
    if a[1]=="test":
        import time; from tinywake.match import distances
        r=np.random.default_rng(0); c=torch.rand(40,17,50,requires_grad=True); n=torch.from_numpy(r.integers(5,18,size=40))
        o=C.warp(c,n).min(1).values; p=path_cost(c,n); g=[torch.autograd.grad(v.sum(),c)[0] for v in(o,p)]; print("cost diff",float((o-p).abs().max()),"grad diff",float((g[0]-g[1]).abs().max()))
        for fr in("log","band:.025","broad:.1"):
            B=After(fr); m=make(12,fr); R=np.random.default_rng(3); t=time.time()
            for _ in range(5): z=B.get(); 
            t1=time.time()
            for _ in range(5): warp_loss(m,B,R).backward()
            print(fr,"data",(t1-t)/5,"step",(time.time()-t1)/5,params(m),torch.isfinite(z[0]).all().item(),flush=True)
        x=np.load(lab.L/"val-neg.npy",mmap_mode="r")[:3000]; f=run(m,fr); print("causal",np.abs(f(x)[:300]-f(x[:1300])[:300]).max())
    elif a[1]=="lda":
        for fr in a[2:]: both(f"final-linear lda16 {fr}",lda(fr),"1536 parameters")
    elif a[1]=="eval":
        m,fr=load(lab.L/f"{a[2]}.pt"); 
        if "8bit" in a: C.eight_bits(m)
        both(" ".join(a[2:]),run(m,fr),params(m))
    elif a[1]=="train":
        name,front,rank,mins=a[2],a[3],int(a[4]),float(a[5]); seed=int(a[6]) if len(a)>6 else 0; torch.manual_seed(seed)
        m=make(rank,front); B=After(front,seed); R=np.random.default_rng(3+seed); n=0
        def loss(): global n; n+=1; return warp_loss(m,B,R)
        fit(m,mins,loss,lr=1e-2,wd=0.); print("steps",n,"a d r",m.q.exp().tolist() if front!="log" else "",flush=True)
        p=lab.L/f"{name}.pt"; torch.save(dict(rank=rank,front=front,state=m.state_dict()),p); both(name,build(p),params(m),save=mins>=5)
