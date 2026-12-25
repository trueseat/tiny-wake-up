"""compact-net: 12 bands every 20 ms, a 40-frame (400 ms) view, one output every 40 ms; copy training, then the real matcher.
python experiments/final_compact.py copy NAME WIDTH MINUTES [seed=0] [noeval]
python experiments/final_compact.py tune NAME START.pt MINUTES [copy=20] [families=16] [seed=0] [noeval]
python experiments/final_compact.py eval START.pt [mfcc=0.2]     (mfcc joins 26 fixed cepstral values to each step, no parameters)
build(path) -> (callable, see 40, hop 4) for lab.evaluate. Sizes: width 16 2688 parameters, width 22 4344."""
import sys,time; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from torch import nn
from torch.nn import functional as F
from metric import fit,runner,Saver
from student import Sep,nparam
from recipe import Copy
SEE,HOP,LAG=40,4,6

class Compact(nn.Module):
    def __init__(s,w,bands=12,d=32):
        super().__init__(); s.w=w
        s.net=nn.Sequential(nn.Conv1d(bands,w,2,bias=False),nn.BatchNorm1d(w),nn.ReLU(),Sep(w,3),Sep(w,3),Sep(w,3,2),Sep(w,3),Sep(w,3),nn.Sequential(nn.Conv1d(w,w,3,groups=w,bias=False),nn.Conv1d(w,d,1)))
        i=torch.arange(32.)[:,None]; c=torch.linspace(0,31,bands)[None]; s.register_buffer("G",(1-(i-c).abs()/(31/(bands-1))).clamp(min=0))
    def forward(s,x):
        with torch.no_grad():
            b=torch.exp((x-2)*2.302585093)@s.G; T=b.shape[1]//2; b=((b[:,:2*T:2]+b[:,1:2*T:2])/2).clamp(min=1e-10).log10()+2
        return s.net(b.transpose(1,2)).transpose(1,2)
def load(path):
    w,q=torch.load(path); m=Compact(w); m.load_state_dict(q); return m.eval()
def build(path): return runner(load(path),SEE,HOP),SEE,HOP
def copy_loss(m,C):
    x,y=C(); a=76-LAG-SEE; e=m(x[:,a:a+SEE+120])[:,::2]; assert e.shape==y.shape; return 1-F.cosine_similarity(e,y,-1).mean()

def goal(e,n,snd,fam,g,gend,near=3.,t=.05):
    """lab_softdtw_1.goal for this view and step; the take is cut as lab.evaluate cuts it"""
    from lab_softdtw_1 import scores
    first=int(np.ceil((lab.T_LEAD+min(25,SEE//3)-SEE)/HOP)); top=e.shape[1]-1
    k=6*fam; qi=torch.tensor([6*f+j for f in range(fam) for j in(0,1)]); L=((lab.T_LEAD+n[qi]+5-SEE)//HOP).clamp(max=top)-first+1
    at=(first+torch.arange(int(L.max())))[None].expand(len(qi),-1).clamp(max=top)
    S=scores(e[qi[:,None],at],L,e,g,gend); s=-S/t
    f=torch.arange(k)//6; v=torch.arange(k)%6; same=f[qi][:,None]==f[None]; pos=same&(v<3)[None]&(torch.arange(k)[None]!=qi[:,None])
    neg=torch.ones(len(qi),len(e),dtype=torch.bool); neg[:,:k]=(snd[qi][:,None]!=snd[None])&~(same&(v<3)[None])
    w=torch.ones(len(qi),len(e)); w[:,:k][same&(v>=3)[None]]=near
    N=(s+w.log()).masked_fill(~neg,-1e9).logsumexp(1,keepdim=True); P=s[:,:k]; l=(torch.logaddexp(P,N)-P)[pos].mean()
    return l,[float(S[:,:k][pos].mean()),float(S[:,:k][neg[:,:k]&same].mean()),float(S.masked_fill(~neg,9).amin(1).mean())]
def tune(m,mins,wc,fam,seed,name="tune"):
    from lab_softdtw_1 import Families,Norm
    B=Families(families=fam,seed=seed); norm=Norm(); C=Copy(seed=seed+1); k=6*fam; m.train(); b=2*fam
    with torch.no_grad():
        for _ in range(20): x,_,_=B(b); y=m(x[k:]); norm(y,y)
    opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-3); a=None; keep=Saver(lab.L/f"{name}-resume.pt",m=m,opt=opt,norm=norm); t0,i=keep.t0,keep.i; B.r=np.random.default_rng((seed,i)); C.r=np.random.default_rng((seed,i,1))
    while (p:=(time.time()-t0)/60/mins)<1:
        for z in opt.param_groups: z["lr"]=1e-5+(1e-3-1e-5)*min(1,p*20+.05)*(np.cos(np.pi*p)/2+.5)
        g,ge=(0,0) if p>.8 else (.1*(.2**min(1,p/.6)),.02)
        x,n,snd=B(b); e=m(x); l,see=goal(norm(e,e[k:]),n,snd,fam,g,ge); c=copy_loss(m,C)
        opt.zero_grad(); (l+wc*c).backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); i+=1; keep(i)
        r=np.array([float(l),*see,float(c)]); a=r if a is None else a*.98+r*.02
        if i%100==0: print(f"{(time.time()-t0)/60:.1f} min step {i} smoothing {g:.3f} loss {a[0]:.3f} same {a[1]:.3f} near {a[2]:.3f} closest wrong {a[3]:.3f} copy {a[4]:.3f}",flush=True)
    print(i,"steps",flush=True); return m.eval()

def with_mfcc(f,a):
    """fusion-1's join at this view and step: two 4-frame cepstral means at the end of each view"""
    import lab_fusion_1 as fu
    def g(x):
        e=f(x); c=np.asarray(x,"f4")@fu.DCT; s=np.concatenate([np.zeros((1,13)),np.cumsum(c,0,dtype="f8")]); i=np.arange(len(e))*HOP+SEE-LAG-8
        return e,np.concatenate([(s[i+4]-s[i])/4,(s[i+8]-s[i+4])/4],1).astype("f4")
    return fu.join(g,fu.stats(g),a)
def both(name,f,note,**k):
    r=[lab.evaluate(name+(" after speech" if b else ""),f,see=SEE,hop=HOP,size_note=note,before=b,**k)["score"] for b in(0,600)]; print(name,"quiet",r[0],"speech",r[1],"mean",round(sum(r)/2,2),flush=True)

if __name__=="__main__":
    torch.set_num_threads(1); torch.set_flush_denormal(True); v=sys.argv; o=dict(a.split("=") for a in v if "=" in a); seed=int(o.get("seed",0)); torch.manual_seed(seed)
    if v[1]=="eval":
        f=build(v[2])[0]; a=float(o.get("mfcc",0)); n=f"{nparam(load(v[2]))} parameters"; name=v[2].split("/")[-1][:-3]
        both(name+(f" mfcc {a}" if a else ""),with_mfcc(f,a) if a else f,n,normalise=not a)
    else:
        name=v[2]
        if v[1]=="copy": m=Compact(int(v[3])); C=Copy(seed=1+seed); print(nparam(m),"parameters",flush=True); fit(m,float(v[4]),lambda: copy_loss(m,C))
        else: m=tune(load(v[3]),float(v[4]),float(o.get("copy",20)),int(o.get("families",16)),seed,name)
        p=lab.L/f"{name}.pt"; torch.save((m.w,m.state_dict()),p); f=build(p)[0]
        x=np.load(lab.L/"val-neg.npy",mmap_mode="r")[:3000]; print("causal check",f(x).shape,float(np.abs(f(x)[:300]-f(x[:1236])).max()),flush=True)
        if "noeval" not in v: both(name,f,f"{nparam(m)} parameters")
