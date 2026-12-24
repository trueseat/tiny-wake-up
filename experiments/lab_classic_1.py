"""classic-1: one linear projection (rank R frequency matrix x short time filters) after PCEN or the log; time warping does the rest.
python experiments/lab_classic_1.py smoke | check             (check: starting point and closed-form LDA, no gradient training)
python experiments/lab_classic_1.py NAME FRONT RANK MINUTES [SEED [warp]]      FRONT: pcen | log; warp: train through the real matcher
build(path) returns the callable for lab.evaluate (see=13, hop=4)."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from scipy.fft import dct
from scipy.linalg import eigh
from scipy.signal import lfilter
from metric import Batches,supcon,fit
SEE,HOP,PTS,S=13,4,24,.025
def prep(x):
    """(...,T,32) log-mel -> (...,T,64): log-mel and log10 of the running mean energy, started at the mean of 30 frames"""
    x=np.asarray(x,"f4"); out=np.empty((*x.shape[:-1],64),"f4"); out[...,:32]=x
    for b in range(32):
        E=10.**(x[...,b].astype("f8")-2); z=(1-S)*E[...,:30].mean(-1,keepdims=True); out[...,32+b]=np.log10(1e-6+lfilter([S],[1,S-1],E,axis=-1,zi=z)[0])
    return out
class Linear(nn.Module):
    def __init__(s,rank=12,front="pcen"):
        super().__init__(); s.front=front; s.rank=rank
        s.f=nn.Linear(32,rank,bias=False); s.t=nn.Conv1d(rank,2*rank,SEE,stride=HOP,groups=rank,bias=False)
        h=torch.hann_window(SEE+2,periodic=False)[1:-1]; h=h/h.norm(); g=(torch.arange(SEE)-SEE//2)*h; g=g/g.norm()
        with torch.no_grad(): s.f.weight.copy_(torch.from_numpy(dct(np.eye(32),axis=0,norm="ortho")[1:rank+1].copy()).float()); s.t.weight.copy_(torch.stack([h,g]).repeat(rank,1)[:,None])
        if front=="pcen": s.q=nn.Parameter(torch.tensor([.98,2.,.5]).log())
    def forward(s,z):
        x=z[...,:32]
        if s.front=="pcen": a,d,r=s.q.exp(); x=(torch.exp(2.302585*(x-2-a*z[...,32:]))+d)**r-d**r
        return s.t(s.f(x).transpose(1,2)).transpose(1,2)
def aligned(e,n,lead=lab.T_LEAD):
    first=(lead+SEE//3-SEE)/HOP; last=((lead+n+5-SEE)/HOP).clamp(max=e.shape[1]-1).float()
    at=first+(last-first)[:,None]*torch.linspace(0,1,PTS)[None]; lo=at.floor().long().clamp(0,e.shape[1]-2); w=(at-lo)[...,None]
    i=torch.arange(len(e))[:,None]; return F.normalize(e[i,lo]*(1-w)+e[i,lo+1]*w,dim=-1)
def run(m):
    def f(x):
        T=(len(x)-SEE)//HOP+1
        if T<1: return np.zeros((0,2*m.rank),"f4")
        z=prep(x)
        with torch.no_grad(): return np.concatenate([m(torch.from_numpy(z[i*HOP:(min(i+20000,T)-1)*HOP+SEE])[None])[0].numpy() for i in range(0,T,20000)])
    return f
def build(path):
    q=torch.load(path); m=Linear(q["rank"],q["front"]); m.load_state_dict(q["state"]); m.eval(); return run(m)
def eight_bits(m):
    """one scale per output row, in place"""
    with torch.no_grad():
        for w in(m.f.weight,m.t.weight): c=w.flatten(1).abs().max(1).values.view(-1,*[1]*(w.dim()-1))/127; w.copy_((w/c).round()*c)
    return m
def size(m): return f"{sum(p.numel() for p in m.parameters())} parameters"+(", 32 running means" if m.front=="pcen" else "")+f" + {4*m.rank} means/stds"
def batch(B):
    x,n,y=B(); s=B.speech(); return torch.from_numpy(prep(torch.cat([x,s]).numpy())),n,y
def loss_of(m,B):
    z,n,y=batch(B); e=m(z); k=len(y); r=e[k:].flatten(0,1)      # centring as evaluate does it: by real speech
    e=(e-r.mean(0))/(r.std(0)+1e-6); a=aligned(e[:k],n); bg=aligned(e[k:],torch.randint(50,120,(len(e)-k,)))
    c=a.flatten(1)@a.flatten(1).T/PTS; same=y[:,None]==y[None]; eye=torch.eye(k,dtype=torch.bool); fam=(y[:,None]//4==y[None]//4)&~same
    pos=(c*(same&~eye)).sum(1)/(same&~eye).sum(1); neg=c.masked_fill(~fam,-9).max(1).values
    return supcon(a,y,bg,.07)+F.relu(.1+neg-pos).mean()
def warp(cost,n):
    """match.distances for a batch: cost (p,take,stream), n take lengths -> (p,stream). The gradient runs along the best path."""
    pad=lambda r,k: F.pad(r[:,:-k],(k,0),value=1e3); before,last=None,cost[:,0]; out=[last]
    for i in range(1,cost.shape[1]):
        c=cost[:,i]; b=torch.minimum(pad(last,1),pad(last,2))+c
        if i>1: b=torch.minimum(b,pad(before,1)+cost[:,i-1]+c)
        before,last=last,b; out.append(b)
    return torch.stack(out,1)[torch.arange(len(n)),n-1]/n[:,None]
def warp_loss(m,B,r,t=.05,anchors=160):
    """each anchor is a take; streams: 1 same phrase, 3 family variants, 6 other phrases, 4 real speech crops; softmax over -distance"""
    z,n,y=batch(B); e=m(z); k=len(y); s=e[k:].flatten(0,1); e=F.normalize((e-s.mean(0))/(s.std(0)+1e-6),dim=-1); Y=y.numpy()
    A=r.choice(k,anchors,replace=False); J=[]
    for a in A:
        f=Y[a]//4; v=[u for u in range(4*f,4*f+4) if u!=Y[a]]
        J.append(np.r_[r.choice([j for j in np.flatnonzero(Y==Y[a]) if j!=a]),[r.choice(np.flatnonzero(Y==u)) for u in v],r.choice(np.flatnonzero(Y//4!=f),6),k+r.integers(len(e)-k,size=4)])
    J=np.array(J); w=J.shape[1]; first=int(np.ceil((lab.T_LEAD+SEE//3-SEE)/HOP)); L=torch.clamp((lab.T_LEAD+n[A]+5-SEE)//HOP+1,max=e.shape[1])-first
    q=e[A,first:first+int(L.max())]; c=1-torch.einsum("aid,awjd->awij",q,e[J.ravel()].reshape(anchors,w,*e.shape[1:]))
    d=warp(c.flatten(0,1),L.repeat_interleave(w)).min(1).values.reshape(anchors,w); return F.cross_entropy(-d/t,torch.zeros(anchors,dtype=torch.long))
# closed form: 3 time DCT bases x 32 bands, classes = (phrase, one of 12 positions)
TD=torch.from_numpy(dct(np.eye(SEE),axis=0,norm="ortho")[:3].copy()).float()
def splice(z,front):
    x=z[...,:32]
    if front=="pcen": x=(torch.exp(2.302585*(x-2-.98*z[...,32:]))+2)**.5-2**.5
    b=x.shape[0]; return F.conv1d(x.transpose(1,2).reshape(b*32,1,-1),TD[:,None],stride=HOP).reshape(b,96,-1).transpose(1,2)
def lda(front,families=None,k=16):
    Sw=np.zeros((96,96)); N=0; M=[]
    for q in lab.training_clips():
        fam,var=q["family"][q["rows"]],q["variant"][q["rows"]]
        for f in np.unique(fam)[:families]:
            for v in range(4):
                r=q["rows"][(fam==f)&(var==v)]
                if len(r)<4: continue
                e=splice(torch.from_numpy(prep(q["x"][r].reshape(-1,240,32))),front); n=torch.from_numpy(np.repeat(q["frames"][r],3))
                first=(lab.T_LEAD+SEE//3-SEE)/HOP; last=((lab.T_LEAD+n+5-SEE)/HOP).clamp(max=e.shape[1]-1).float()
                at=(first+(last-first)[:,None]*torch.linspace(0,1,12)[None]).round().long(); X=e[torch.arange(len(e))[:,None],at].double().numpy()
                m=X.mean(0); X=(X-m).reshape(-1,96); Sw+=X.T@X; N+=len(X); M.append(m)
    Sw/=N; l,V=eigh(np.cov(np.concatenate(M).T),Sw+1e-2*np.trace(Sw)/96*np.eye(96)); print(front,N,"frames; eigenvalues",l[::-1][:k].round(2).tolist(),flush=True)
    return V[:,::-1][:,:k].astype("f4")
def lda_model(W,front):
    W=torch.from_numpy(W.copy())
    def f(x):
        T=(len(x)-SEE)//HOP+1
        if T<1: return np.zeros((0,W.shape[1]),"f4")
        z=prep(x); return np.concatenate([(splice(torch.from_numpy(z[i*HOP:(min(i+20000,T)-1)*HOP+SEE])[None],front)[0]@W).numpy() for i in range(0,T,20000)])
    return f
if __name__=="__main__":
    torch.set_num_threads(1); ev=lambda n,m,note,**k: lab.evaluate(n,m,see=SEE,hop=HOP,size_note=note,**k)
    if sys.argv[1]=="smoke":
        for fr in("pcen","log"): print(size(Linear(12,fr)),lda_model(lda(fr,2),fr)(np.random.rand(500,32)).shape)
        m=Linear(); x=np.load(lab.L/"val-neg.npy",mmap_mode="r")[:3000]; a,b=run(m)(x),run(m)(x[:1500]); print(a.shape,"causal",np.abs(a[:len(b)]-b).max())
    elif sys.argv[1]=="check":
        for fr in("pcen","log"): m=Linear(12,fr).eval(); ev(f"classic-1 start {fr} (DCT, untrained)",run(m),"0 trained; "+size(m))
        for fr in("pcen","log"): W=lda(fr); np.savez(lab.L/f"classic-1-lda-{fr}.npz",W=W); ev(f"classic-1 lda16 {fr}",lda_model(W,fr),"1536 parameters, fixed 3x13 table + 32 means/stds")
    elif sys.argv[1]=="extra":
        q=torch.load(sys.argv[2]); m=Linear(q["rank"],q["front"]); m.load_state_dict(q["state"]); m.eval(); n=Path(sys.argv[2]).stem; f=run(m)
        lab.evaluate(n+" 80 ms step",lambda x: f(x)[::2],see=SEE,hop=8,size_note=size(m)); ev(n+" 8 bits",run(eight_bits(m)),size(m)+", 8-bit weights")
    else:
        name,front,rank,mins=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); torch.manual_seed(int(sys.argv[5]) if len(sys.argv)>5 else 0)
        m=Linear(rank,front); B=Batches(); n=[0]; warped=sys.argv[6:]==["warp"]; R=np.random.default_rng(3)
        def loss(): n[0]+=1; return warp_loss(m,B,R) if warped else loss_of(m,B)
        fit(m,mins,loss,lr=1e-2,wd=0.); print("steps",n[0],"a d r",m.q.exp().tolist() if front=="pcen" else "",flush=True)
        torch.save(dict(rank=rank,front=front,state=m.state_dict()),lab.L/f"{name}.pt"); ev(name,build(lab.L/f"{name}.pt"),size(m),save=mins>=5)
