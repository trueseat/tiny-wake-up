"""softdtw-1: train through the matcher itself (match.py's moves), contrastive over phrases, near phrases and real speech.
python experiments/lab_softdtw_1.py NAME MINUTES START.pt [copy=0] [near=3] [bn=train|frozen] [seed=0] [nosave]
python experiments/lab_softdtw_1.py test        batch matcher against tinywake.match.distances
copy: weight of 'stay like Google's network on real speech' (recipe.Copy)."""
import sys,time; sys.path.insert(0,"experiments")
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
import lab
from metric import runner
from student import Student,nparam
FAR=1e3

def softmin(xs,g):
    """xs: list of equal shapes, entries >= FAR/2 are not allowed moves. g=0: plain minimum."""
    x=torch.stack(xs)
    if g==0: return x.amin(0)
    y=x.detach(); lo=y.amin(0); p=((lo-y)/g).clamp(min=-30).exp()*(y<FAR/2); z=p.sum(0).clamp(min=1); ok=(y<FAR/2).sum(0).clamp(min=1)
    out=lo-g*z.log()+g*ok.log(); soft=(x*(p/z)).sum(0)  # same gradient as -g*logsumexp(-x/g), cheaper
    return soft+(out-soft).detach()
def scores(q,n,s,g,gend):
    """q (Q,I,d) padded takes, n (Q,) their lengths, s (S,T,d): all unit -> (Q,S), match.distances(take,stream).min()"""
    C=(1-torch.einsum("qid,std->iqst",q,s)).unbind(0); sh=lambda r,k: F.pad(r[...,:-k],(k,0),value=FAR)
    D=[C[0]]
    for i in range(1,len(C)):
        a=sh(D[-1],1); m=[a+C[i],sh(D[-1],2)+C[i]]
        if i>1: m.append(sh(D[-2],1)+C[i-1]+C[i])
        D.append(softmin(m,g))
    D=torch.stack(D); e=D[n-1,torch.arange(len(n))]/n[:,None,None]  # (Q,S,T)
    return e.amin(-1) if gend==0 else -gend*torch.logsumexp(-e/gend,-1)

class Families:
    """24 families x (3 voices of the phrase + 1 clip each of its 3 near phrases); the first two are the takes"""
    def __init__(s,families=24,seed=0):
        s.S=lab.training_clips(); s.f,s.r=families,np.random.default_rng(seed); s.at=[]; names={}
        for h,q in enumerate(s.S):
            t=np.load(lab.D/f"speech/families/{h}.npz")["sounds"]; q["sound"]=np.array([names.setdefault(str(x).replace("x","h"),len(names)) for x in t])
            rows=q["rows"][q["frames"][q["rows"]]>=40]
            for f in np.unique(q["family"][rows]):
                g=[rows[(q["family"][rows]==f)&(q["variant"][rows]==v)] for v in range(4)]
                if len(g[0])>=3 and min(map(len,g))>=1: s.at.append((h,g))
        s.bg=lab.background(); print(len(s.at),"families",flush=True)
    def __call__(s,b=48):
        X,n,snd=[],[],[]
        for i in s.r.choice(len(s.at),s.f,replace=False):
            h,g=s.at[i]; q=s.S[h]; j=[*s.r.choice(g[0],3,replace=False),*[s.r.choice(x) for x in g[1:]]]
            for k,c in enumerate(j):
                v=0 if k<2 and s.r.random()<.7 else s.r.integers(3)
                X.append(q["x"][c,v]); n.append(q["frames"][c]); snd.append(q["sound"][c])
        for l in("pl","en"):
            for v in(0,1):
                z=s.bg[l][v]; X+=[z[j:j+240] for j in s.r.integers(len(z)-240,size=b//4)]
        return torch.from_numpy(np.stack(X).astype("f4")),torch.tensor(np.array(n)),torch.tensor(np.array(snd))

class Norm:
    """Mean and std per output on real speech, slowly followed, as lab.evaluate does over its 6 h"""
    def __init__(s): s.m=s.v=None
    def __call__(s,e,bg):
        b=bg.detach().flatten(0,1); m,v=b.mean(0),b.var(0)
        if s.m is None: s.m,s.v=m,v
        s.m=s.m*.95+m*.05; s.v=s.v*.95+v*.05
        return F.normalize((e-s.m)/(s.v.sqrt()+1e-6),dim=-1)

def goal(e,n,snd,fam,g,gend,near,t=.05):
    """e: unit steps of 6*fam clips then background. Returns loss and three mean distances to watch."""
    k=6*fam; qi=torch.tensor([6*f+j for f in range(fam) for j in(0,1)]); last=((n[qi]+5)//8).clamp(max=e.shape[1]-1); L=last-4+1
    at=(4+torch.arange(int(L.max())))[None].expand(len(qi),-1).clamp(max=e.shape[1]-1)
    S=scores(e[qi[:,None],at],L,e,g,gend); s=-S/t
    f=torch.arange(k)//6; v=torch.arange(k)%6; same=f[qi][:,None]==f[None]; pos=same&(v<3)[None]&(torch.arange(k)[None]!=qi[:,None])
    neg=torch.ones(len(qi),len(e),dtype=torch.bool); neg[:,:k]=(snd[qi][:,None]!=snd[None])&~(same&(v<3)[None])
    w=torch.ones(len(qi),len(e)); w[:,:k][same&(v>=3)[None]]=near
    N=(s+w.log()).masked_fill(~neg,-1e9).logsumexp(1,keepdim=True); P=s[:,:k]
    l=(torch.logaddexp(P,N)-P)[pos].mean(); nr=neg[:,:k]&same
    return l,[float(S[:,:k][pos].mean()),float(S[:,:k][nr].mean()),float(S.masked_fill(~neg,9).amin(1).mean())]

def build(path):
    w,d,q=torch.load(path); m=Student(w,d); m.load_state_dict(q); m.eval(); return runner(m)

def test():
    x=torch.randn(3,50,dtype=torch.double,requires_grad=True); a,=torch.autograd.grad(softmin(list(x),.1).pow(2).sum(),x); b,=torch.autograd.grad((-.1*torch.logsumexp(-x/.1,0)+.1*np.log(3)).pow(2).sum(),x); print("gradient check",float((a-b).abs().max()))
    from tinywake.match import distances
    torch.manual_seed(0); r=np.random.default_rng(0); q=F.normalize(torch.randn(6,9,8,dtype=torch.double),dim=-1); s=F.normalize(torch.randn(7,21,8,dtype=torch.double)+.5,dim=-1); n=torch.tensor([1,2,3,5,8,9])
    ref=np.array([[distances(q[i,:n[i]].numpy(),s[j].numpy()).min() for j in range(7)] for i in range(6)])
    for g in(0,1e-4,.02,.1): print("smoothing",g,"largest difference",float(abs(scores(q,n,s,g,g).numpy()-ref).max()))

if __name__=="__main__":
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    if sys.argv[1]=="test": test(); sys.exit()
    name,mins,start=sys.argv[1],float(sys.argv[2]),sys.argv[3]; o=dict(a.split("=") for a in sys.argv[4:] if "=" in a); wc,near,seed=float(o.get("copy",0)),float(o.get("near",3)),int(o.get("seed",0)); frozen=o.get("bn")=="frozen"
    torch.manual_seed(seed); w,d,q=torch.load(start); m=Student(w,d); m.load_state_dict(q); m.train(not frozen)
    B=Families(seed=seed); norm=Norm(); C=None
    if wc: from recipe import Copy; C=Copy(seed=seed+1)
    with torch.no_grad():
        for _ in range(20): x,_,_=B(); y=m(x[144:]); norm(y,y)
    if wc:  # how strong is each goal at the start
        for what in("match","copy"):
            m.zero_grad()
            if what=="match": x,n,snd=B(); e=m(x); l,_=goal(norm(e,e[144:]),n,snd,B.f,.1,.02,near)
            else: x,y=C(); l=1-F.cosine_similarity(m(x),y,-1).mean()
            l.backward(); print(what,"loss",round(float(l),3),"gradient",round(float(sum((p.grad**2).sum() for p in m.parameters())**.5),3),flush=True)
    opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-3); t0=time.time(); i=0; a=None
    while (p:=(time.time()-t0)/60/mins)<1:
        for z in opt.param_groups: z["lr"]=1e-5+(1e-3-1e-5)*min(1,p*20+.05)*(np.cos(np.pi*p)/2+.5)
        g,ge=(0,0) if p>.8 else (.1*(.2**min(1,p/.6)),.02)
        x,n,snd=B(); e=m(x); l,see=goal(norm(e,e[144:]),n,snd,B.f,g,ge,near); c=0.
        if wc: x,y=C(); c=1-F.cosine_similarity(m(x),y,-1).mean(); see.append(float(c)); 
        opt.zero_grad(); (l+wc*c).backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); i+=1
        r=np.array([float(l),*see]); a=r if a is None else a*.98+r*.02
        if i%200==0: print(f"{(time.time()-t0)/60:.1f} min step {i} smoothing {g:.3f} loss {a[0]:.3f} distance same {a[1]:.3f} near {a[2]:.3f} closest wrong {a[3]:.3f}",f"copy {a[4]:.3f}" if wc else "",flush=True)
    print(i,"steps",flush=True); p=lab.L/f"{name}.pt"; torch.save((w,d,m.state_dict()),p)
    lab.evaluate(name,build(p),size_note=f"{nparam(m)} parameters",save="nosave" not in sys.argv)
