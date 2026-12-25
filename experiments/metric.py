"""Baseline for the shrinking experiments: same phrase together, everything else apart.
python experiments/metric.py NAME WIDTH MINUTES THREADS [START.pt]"""
import sys,time; sys.path.insert(0,"experiments")
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
import lab
from student import Student,nparam

class Batches:
    """Families of 4 variants; several voices each; random clean/noisy version."""
    def __init__(s,families=20,clips=4,seed=0):
        s.S=lab.training_clips(); s.f,s.c,s.r=families,clips,np.random.default_rng(seed); s.at=[]
        for h,q in enumerate(s.S):
            for f in np.unique(q["family"][q["rows"]]):
                g=[q["rows"][(q["family"][q["rows"]]==f)&(q["variant"][q["rows"]]==v)] for v in range(4)]
                if min(len(x) for x in g)>=clips: s.at.append((h,g))
        s.bg=lab.background(); print(len(s.at),"families",flush=True)
    def __call__(s):
        """x (clips,240,32), number of phrase frames, label; clips of one label share the phrase, and
        labels 4k..4k+3 are one family"""
        X,n,y=[],[],[]
        for k,i in enumerate(s.r.choice(len(s.at),s.f,replace=False)):
            h,g=s.at[i]; q=s.S[h]
            for v in range(4):
                for j in s.r.choice(g[v],s.c,replace=False):
                    X.append(q["x"][j,s.r.integers(3)]); n.append(q["frames"][j]); y.append(4*k+v)
        return torch.from_numpy(np.stack(X).astype("f4")),torch.tensor(np.array(n)),torch.tensor(y)
    def speech(s,b=96):
        """(b,240,32) real Polish and English speech, for negatives"""
        out=[]
        for l in("pl","en"):
            z=s.bg[l][s.r.integers(2)]; j=s.r.integers(len(z)-240,size=b//2); out.append(z[j[:,None]+np.arange(240)])
        return torch.from_numpy(np.concatenate(out).astype("f4"))

def aligned(e,n,points=8,see=76,hop=8,lead=lab.T_LEAD):
    """Steps that cover the phrase, stretched to a fixed number of points: (clips, points, size), unit steps"""
    first=(lead+25-see)/hop; last=((lead+n+5-see)/hop).clamp(max=e.shape[1]-1).float()
    at=first+(last-first)[:,None]*torch.linspace(0,1,points)[None]; lo=at.floor().long().clamp(0,e.shape[1]-2); w=(at-lo)[...,None]
    i=torch.arange(len(e))[:,None]; return F.normalize(e[i,lo]*(1-w)+e[i,lo+1]*w,dim=-1)

def supcon(z,y,extra,t=.07):
    """z (n,points,size); extra: background clips, always negatives"""
    a=z.flatten(1)/z.shape[1]**.5; b=extra.flatten(1)/z.shape[1]**.5
    s=a@torch.cat([a,b]).T/t; eye=torch.eye(len(a),len(a)+len(b),dtype=torch.bool); s=s.masked_fill(eye,-1e9)
    pos=(y[:,None]==torch.cat([y,-torch.ones(len(b),dtype=y.dtype)])[None])&~eye
    return -((s-s.logsumexp(1,keepdim=True))*pos).sum(1).div(pos.sum(1)).mean()

def fit(m,minutes,step_loss,lr=3e-3,wd=1e-3):
    """step_loss() -> loss. Cosine schedule over wall-clock minutes."""
    o=torch.optim.AdamW(m.parameters(),lr,weight_decay=wd); t0=time.time(); i=0; a=None
    while (p:=(time.time()-t0)/60/minutes)<1:
        for g in o.param_groups: g["lr"]=lr*min(1,p*20+.05)*(np.cos(np.pi*p)/2+.5)
        l=step_loss(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),5.); o.step(); i+=1
        a=float(l) if a is None else a*.98+float(l)*.02
        if i%200==0: print(f"{(time.time()-t0)/60:.1f} min step {i} loss {a:.3f}",flush=True)
    m.eval(); return m

class Saver:
    """Saves a run every two minutes and picks it up again after a restart."""
    def __init__(s,path,**parts):
        s.path,s.parts,s.last,s.i=path,parts,time.time(),0; s.t0=time.time()
        if path.exists():
            q=torch.load(path,weights_only=False); s.i=q["i"]; s.t0-=q["spent"]; print(f"continuing from step {s.i}, {q['spent']/60:.1f} min",flush=True)
            for k,v in parts.items(): v.load_state_dict(q[k]) if hasattr(v,"load_state_dict") else v.__dict__.update(q[k])
    def __call__(s,i):
        if time.time()-s.last<120: return
        s.last=time.time(); q={k:v.state_dict() if hasattr(v,"state_dict") else v.__dict__ for k,v in s.parts.items()}
        t=s.path.with_suffix(".tmp"); torch.save(dict(q,i=i,spent=time.time()-s.t0),t); t.replace(s.path)

def runner(m,see=76,hop=8):
    """Model to the plain function lab.evaluate wants."""
    def f(x):
        T=(len(x)-see)//hop+1
        if T<1: return np.zeros((0,1),"f4")
        with torch.no_grad(): return np.concatenate([m(torch.from_numpy(np.asarray(x[i*hop:(min(i+20000,T)-1)*hop+see],"f4"))[None])[0].numpy() for i in range(0,T,20000)])
    return f

if __name__=="__main__":
    name,w,mins=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); torch.set_num_threads(int(sys.argv[4])); torch.manual_seed(0)
    m=Student(w)
    if len(sys.argv)>5: m.load_state_dict(torch.load(sys.argv[5])[2])
    B=Batches()
    def loss():
        x,n,y=B(); s=B.speech(); e=m(torch.cat([x,s])); k=len(x)
        return supcon(aligned(e[:k],n),y,aligned(e[k:],torch.randint(50,120,(len(s),))))
    fit(m,mins,loss); torch.save((w,32,m.state_dict()),lab.L/f"{name}.pt")
    lab.evaluate(name,runner(m),size_note=f"{nparam(m)} parameters")
