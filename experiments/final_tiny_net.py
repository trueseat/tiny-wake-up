"""tiny-net: 12 bands every 20 ms -> 3 separable blocks -> D numbers every 40 ms, plain log input, 40-frame view, no running state.
python experiments/final_tiny_net.py test
python experiments/final_tiny_net.py train NAME WIDTH D COPY_MINUTES BOTH_MINUTES [start=X.pt] [aug=0] [seed=0] [copy=20] [near=3]
python experiments/final_tiny_net.py eval FILE.pt NAME [mfcc=.2] [bits=8]       scores before=0 and before=600
Stage 1 copies Google's network on real speech; stage 2 adds the real matcher's score (hard best path, found in C) at copy weight 20.
build(path) -> function for lab.evaluate with see=SEE, hop=HOP."""
import sys,time,ctypes,subprocess,json; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from torch import nn
from torch.nn import functional as F
from metric import runner,fit,Saver
from student import Sep,nparam
SEE,HOP,LAG,FIRST=40,4,6,13          # FIRST: take's first step in a training clip, ceil((76+13-40)/4)
SRC=r"""
#include <string.h>
#include <stdlib.h>
/* tinywake.match.distances for all (take,stream): c[q][s] is I x T costs of q (n[q],d) and s (T,d) */
void paths(const float*E,int T,int d,const int*qi,int first,const int*n,int Q,int S,float*out){
 float a[2][512],*c=malloc(sizeof(float)*512*512);
 for(int q=0;q<Q;q++)for(int s=0;s<S;s++){ const float*A=E+((long)qi[q]*T+first)*d,*B=E+(long)s*T*d; int I=n[q];
  float cp[512],cc[512],p2[514],p1[514],w[514]; for(int k=0;k<2;k++)p2[k]=p1[k]=1e3f;
  for(int i=0;i<I;i++){ for(int t=0;t<T;t++)cc[t]=1; 
   for(int t=0;t<T;t++){float z=0;for(int k=0;k<d;k++)z+=A[i*d+k]*B[t*d+k];cc[t]=1-z;}
   if(!i)memcpy(w+2,cc,4*T); else for(int t=0;t<T;t++){float m=p1[t+1]<p1[t]?p1[t+1]:p1[t]; if(i>1){float f=p2[t+1]+cp[t]; m=f<m?f:m;} w[t+2]=m+cc[t];}
   memcpy(p2+2,p1+2,4*T); memcpy(p1+2,w+2,4*T); memcpy(cp,cc,4*T);} 
  float m=1e9f; for(int t=0;t<T;t++)if(p1[t+2]<m)m=p1[t+2]; out[(long)q*S+s]=m/I; }
 free(c);}
/* best path of K chosen pairs: steps ti[],tj[] and pair number k[]; returns how many */
long trace(const float*E,int T,int d,const int*qi,int first,const int*n,int K,const int*kq,const int*ks,int*ti,int*tj,int*tk){
 long N=0; static float D[256][514],c[256][512]; for(int u=0;u<K;u++){ int q=kq[u],I=n[q]; const float*A=E+((long)qi[q]*T+first)*d,*B=E+(long)ks[u]*T*d;
  for(int i=0;i<I;i++){D[i][0]=D[i][1]=1e3f; for(int t=0;t<T;t++){float z=0;for(int k=0;k<d;k++)z+=A[i*d+k]*B[t*d+k];c[i][t]=1-z;}
   for(int t=0;t<T;t++){ if(!i){D[0][t+2]=c[0][t];continue;} float m=D[i-1][t+1]<D[i-1][t]?D[i-1][t+1]:D[i-1][t]; if(i>1){float f=D[i-2][t+1]+c[i-1][t]; m=f<m?f:m;} D[i][t+2]=m+c[i][t];}}
  int t=0,i=I-1; for(int j=0;j<T;j++)if(D[i][j+2]<D[i][t+2])t=j;
  while(1){ ti[N]=qi[q]*T+first+i; tj[N]=ks[u]*T+t; tk[N++]=u; if(!i)break;
   float x=D[i-1][t+1],y=D[i-1][t],f=i>1?D[i-2][t+1]+c[i-1][t]:1e9f;
   if(f<x&&f<y){ti[N]=qi[q]*T+first+i-1; tj[N]=ks[u]*T+t; tk[N++]=u; i-=2; t-=1;} else if(x<=y){i--;t--;} else {i--;t-=2;}
   if(t<0)break; } }
 return N;}
"""
def clib():
    import tempfile; from pathlib import Path
    d=Path(tempfile.mkdtemp(prefix="tiny-net-")); (d/"p.c").write_text(SRC); subprocess.run(["gcc","-O3","-march=native","-ffast-math","-shared","-fPIC","-o",d/"p.so",d/"p.c"],check=True)
    l=ctypes.CDLL(str(d/"p.so")); l.trace.restype=ctypes.c_long; return l
I32=lambda a: np.ascontiguousarray(a,"i4"); P=lambda a: a.ctypes.data_as(ctypes.c_void_p)
def score_all(l,e,qi,n,first=FIRST):
    S,T,d=e.shape; o=np.empty((len(qi),S),"f4"); l.paths(P(e),T,d,P(qi),first,P(n),len(qi),S,P(o)); return o
def score_some(l,x,e,qi,n,kq,ks,first=FIRST):
    """x: torch version of e, carries the gradient. The path is fixed, so this is the exact gradient of the hard minimum."""
    S,T,d=e.shape; m=len(kq)*2*int(n.max()); a,b,k=[np.empty(m,"i4") for _ in range(3)]; N=l.trace(P(e),T,d,P(qi),first,P(n),len(kq),P(kq),P(ks),P(a),P(b),P(k))
    f=x.reshape(-1,d); c=1-(f[torch.from_numpy(a[:N]).long()]*f[torch.from_numpy(b[:N]).long()]).sum(1)
    return torch.zeros(len(kq)).index_add(0,torch.from_numpy(k[:N]).long(),c)/torch.from_numpy(n[kq]).float()

class Tiny(nn.Module):
    def __init__(s,w,d,bands=12):
        super().__init__()
        s.net=nn.Sequential(nn.Conv1d(bands,w,2,bias=False),nn.BatchNorm1d(w),nn.ReLU(),Sep(w,5),Sep(w,3,2),Sep(w,5),nn.Conv1d(w,w,3,groups=w,bias=False),nn.Conv1d(w,d,1))
        i=torch.arange(32.)[:,None]; c=torch.linspace(0,31,bands)[None]; s.register_buffer("G",(1-(i-c).abs()/(31/(bands-1))).clamp(min=0))
    def front(s,x):
        with torch.no_grad():
            T=x.shape[1]//2; b=torch.exp((x-2)*2.302585093); b=((b[:,:2*T:2]+b[:,1:2*T:2])/2)@s.G; return b.clamp(min=1e-10).log10()+2
    def forward(s,x): return s.net(s.front(x).transpose(1,2)).transpose(1,2)
def load(path): w,d,q=torch.load(path); m=Tiny(w,d); m.load_state_dict(q); return m.eval()
def build(path): return runner(load(path),SEE,HOP)

def voice(x,r):
    """another throat and microphone: stretch the band axis up to 10 % and tilt the loudness; half of the clips"""
    n=len(x); a=np.where(r.random(n)<.5,r.uniform(.9,1.1,n),1.); i=np.clip(np.arange(32)[None]*a[:,None]+(1-a[:,None])*8,0,31); lo=np.minimum(i.astype(int),30); f=torch.from_numpy((i-lo).astype("f4"))[:,None]
    lo=torch.from_numpy(lo)[:,None].expand(-1,x.shape[1],-1); y=x.gather(2,lo)*(1-f)+x.gather(2,lo+1)*f
    return y+torch.from_numpy((np.where(a!=1,r.uniform(-.5,.5,n),0)[:,None]*np.linspace(-1,1,32)[None]).astype("f4"))[:,None]

def train(name,w,d,m1,m2,start=None,aug=0,seed=0,copy=20.,near=3.):
    from recipe import Copy; from lab_softdtw_1 import Families,Norm
    torch.manual_seed(seed); m=Tiny(w,d); C=Copy(d=d,seed=seed+1); a=76-LAG-SEE; r=np.random.default_rng(seed+5); print(nparam(m),"parameters",flush=True)
    if start: m.load_state_dict(torch.load(start)[2])
    def copying(b=64): x,y=C(b); return 1-F.cosine_similarity(m(x[:,a:a+SEE+120])[:,::2],y,-1).mean()
    if m1: m.train(); fit(m,m1,copying,lr=4e-3); torch.save((w,d,m.state_dict()),lab.L/f"{name}-copy.pt")
    if m2:
        l=clib(); B=Families(families=24,seed=seed); norm=Norm(); m.train(); k=6*B.f
        opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-3); av=None; keep=Saver(lab.L/f"{name}-resume.pt",m=m,opt=opt,norm=norm); t0,i=keep.t0,keep.i; B.r=np.random.default_rng((seed,i)); C.r=np.random.default_rng((seed,i,1))
        while (p:=(time.time()-t0)/60/m2)<1:
            for z in opt.param_groups: z["lr"]=2e-3*min(1,p*20+.05)*(np.cos(np.pi*p)/2+.5)+1e-5
            x,n,snd=B(96); n,snd=n.numpy(),snd.numpy(); bg=x[k:]
            if aug: x=torch.cat([voice(x[:k],r),bg])
            for c in range(k):                 # a third of the clips that are no takes follow other speech
                if c%6>1 and r.random()<.33: x[c,:46]=bg[r.integers(len(bg)),:46]
            e=m(x); u=norm(e,e[k:]); E=np.ascontiguousarray(u.detach().numpy(),"f4")
            qi=I32([6*f+j for f in range(B.f) for j in(0,1)]); L=I32(np.minimum((lab.T_LEAD+n[qi]+5-SEE)//HOP,E.shape[1]-1)-FIRST+1); D=score_all(l,E,qi,L)
            f,v=np.arange(k)//6,np.arange(k)%6; same=f[qi][:,None]==f[None]; pos=same&(v<3)[None]&(np.arange(k)[None]!=qi[:,None])
            neg=np.ones(D.shape,bool); neg[:,:k]=(snd[qi][:,None]!=snd[None])&~(same&(v<3)[None]); W=np.zeros(D.shape,"f4"); W[:,:k][same&(v>=3)[None]]=np.log(near)
            hard=np.argsort(np.where(neg,D-.05*W,9),1)[:,:24]; pj=np.stack([np.flatnonzero(q) for q in pos]); cols=np.concatenate([pj,hard],1)
            s=score_some(l,u,E,qi,L,I32(np.repeat(np.arange(len(qi)),cols.shape[1])),I32(cols.ravel())).reshape(cols.shape)
            y=-s/.05; N=(y[:,2:]+torch.from_numpy(np.take_along_axis(W,hard,1))).masked_fill(torch.from_numpy(~np.take_along_axis(neg,hard,1)),-1e9).logsumexp(1,keepdim=True)
            match=(torch.logaddexp(y[:,:2],N)-y[:,:2]).mean(); c=copying()
            opt.zero_grad(); (match+copy*c).backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); i+=1; keep(i)
            q=np.array([float(match),float(s[:,:2].mean()),float(s[:,2:].amin(1).mean()),float(c)]); av=q if av is None else av*.98+q*.02
            if i%250==0: print(f"{(time.time()-t0)/60:.1f} min both step {i} match {av[0]:.3f} same {av[1]:.3f} closest wrong {av[2]:.3f} copy {av[3]:.3f}",flush=True)
        print(i,"steps",flush=True); torch.save((w,d,m.state_dict()),lab.L/f"{name}.pt")

def eight_bits(m):
    """one scale per output channel, weights only (batch-norm scales stay as they are), in place"""
    with torch.no_grad():
        for w in m.parameters():
            if w.dim()>1: c=w.flatten(1).abs().max(1).values.view(-1,*[1]*(w.dim()-1))/127; w.copy_((w/c).round()*c)
def with_mfcc(m,a):
    """joins 26 cepstral numbers from the last 8 frames of the view (lab_fusion_1); use with normalise=False"""
    from lab_fusion_1 import DCT,stats,join
    net=runner(m,SEE,HOP)
    def f(x):
        e=net(x); c=np.asarray(x,"f4")@DCT; s=np.concatenate([np.zeros((1,13)),np.cumsum(c,0,dtype="f8")]); i=np.arange(len(e))*HOP+SEE-8
        return e,np.concatenate([(s[i+4]-s[i])/4,(s[i+8]-s[i+4])/4],1).astype("f4")
    return join(f,stats(f),a)
def score(name,f,see=SEE,hop=HOP,note="",**k):
    s=[lab.evaluate(f"{name}, before={b}",f,see=see,hop=hop,size_note=note,before=b,**k)["score"] for b in(0,600)]; print(f"MEAN {name} {np.mean(s):.2f}",flush=True)
def test():
    from tinywake.match import distances
    l=clib(); r=np.random.default_rng(0); x=torch.from_numpy(r.normal(size=(7,41,8)).astype("f4")+.5); x=F.normalize(x,dim=-1).requires_grad_(); e=np.ascontiguousarray(x.detach().numpy()); qi=I32([0,2,5]); n=I32([1,9,20]); f=13
    ref=np.array([[distances(e[q,f:f+k],e[s]).min() for s in range(7)] for q,k in zip(qi,n)]); a=score_all(l,e,qi,n); kq,ks=I32(np.repeat(np.arange(3),7)),I32(np.tile(np.arange(7),3)); b=score_some(l,x,e,qi,n,kq,ks)
    print("matcher in C, largest difference",abs(a-ref).max(),"path",abs(b.detach().numpy()-ref.ravel()).max())
    for w,d in((18,20),(12,16),(16,24)):
        m=Tiny(w,d).eval(); z=torch.randn(1,200,32); y=m(z); z2=z.clone(); z2[:,:4]+=5; z2[:,44:]-=5; ch=(m(z2)-y).abs().sum(-1)[0]>1e-6
        print(w,d,nparam(m),"parameters; 200 frames give",y.shape[1],"steps, expected",(200-SEE)//HOP+1,"; unchanged only step",np.flatnonzero(~ch.numpy()).tolist())
if __name__=="__main__":
    torch.set_num_threads(1); torch.set_flush_denormal(True); o=dict(a.split("=") for a in sys.argv if "=" in a)
    if sys.argv[1]=="test": test()
    elif sys.argv[1]=="train":
        name=sys.argv[2]; w,d=map(int,sys.argv[3:5]); m1,m2=map(float,sys.argv[5:7])
        train(name,w,d,m1,m2,o.get("start"),int(o.get("aug",0)),int(o.get("seed",0)),float(o.get("copy",20)),float(o.get("near",3)))
        if m2: score(name,build(lab.L/f"{name}.pt"),note=f"{nparam(Tiny(w,d))} parameters",save="smoke" not in name)
    elif sys.argv[1]=="eval":
        m=load(sys.argv[2]); name=sys.argv[3]; note=f"{nparam(m)} parameters"
        if o.get("bits"): eight_bits(m); name+=" 8 bits"; note+=", 8-bit weights"
        if o.get("mfcc"): score(f"{name} mfcc {o['mfcc']}",with_mfcc(m,float(o["mfcc"])),note=note+" + mfcc (no parameters)",normalise=False)
        else: score(name,runner(m,SEE,HOP),note=note)
