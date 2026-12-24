"""rnn-2: every time filter is one learned decaying oscillation per channel (5 numbers, long memory).
python experiments/lab_rnn_2.py NAME KINDS WIDTH OUT MINUTES [SEED] [SAVE]
KINDS: four letters, one per block: d = decay filter, f = plain 5-tap causal filter (same 5 numbers).
Step i ends at frame 76+8i as in the baseline, but the state runs from the start of the sound (zero state)."""
import sys,time; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from torch import nn
from torch.nn import functional as F
from metric import runner
from student import nparam
CAP=(8.,8.,6.,4.); TAPS=(40,40,30,20)      # memory cap in steps of that block: 80, 160, 240, 320 ms
STRIDE=(2,2,2,1); FIRST=(1,1,0,0)          # phases that make outputs end at frame index 75+8i

class Decay(nn.Module):
    """k[n]=exp(-n/tau)(b cos wn + c sin wn), + d at n=0"""
    def __init__(s,w,i):
        super().__init__(); s.cap=CAP[i]; hi=.9*s.cap
        t=torch.logspace(np.log10(min(2.,hi/2)),np.log10(hi),w); s.tau=nn.Parameter(torch.logit((t-.3)/(s.cap-.3)))
        s.om=nn.Parameter(torch.rand(w)*np.pi/2); g=(2*(1-torch.exp(-2/t))).sqrt(); a=torch.rand(w)*2*np.pi
        s.b=nn.Parameter(g*a.cos()); s.c=nn.Parameter(g*a.sin()); s.d=nn.Parameter(torch.randn(w)*.3)
        s.register_buffer("n",torch.arange(TAPS[i]).float(),persistent=False)
    def rate(s): return 1/(.3+(s.cap-.3)*s.tau.sigmoid())
    def kernel(s):
        q=s.n[None]; o=s.om[:,None]*q
        return torch.exp(-q*s.rate()[:,None])*(s.b[:,None]*o.cos()+s.c[:,None]*o.sin())+s.d[:,None]*(q==0)
class Fir(nn.Module):
    def __init__(s,w,i): super().__init__(); s.k=nn.Parameter(torch.empty(w,5)); nn.init.kaiming_uniform_(s.k[:,None],a=5**.5)
    def kernel(s): return s.k
class Block(nn.Module):
    def __init__(s,w,i,kind): super().__init__(); s.i=i; s.t=(Decay if kind=="d" else Fir)(w,i); s.mix=nn.Conv1d(w,w,1,bias=False); s.bn=nn.BatchNorm1d(w)
    def filt(s,x):
        k=s.t.kernel(); T=x.shape[-1]; K=k.shape[1]
        if K>5 and T<400:  # the same sum as a matrix product: nearly twice as fast for short training clips
            g=torch.arange(FIRST[s.i],T,STRIDE[s.i])[None]-torch.arange(T)[:,None]
            return torch.bmm(x.transpose(0,1),k[:,g.clamp(0,K-1)]*((g>=0)&(g<K))).transpose(0,1)
        return F.conv1d(F.pad(x,(k.shape[1]-1-FIRST[s.i],0)),k.flip(1)[:,None],stride=STRIDE[s.i],groups=len(k))
    def forward(s,x):
        y=F.relu(s.bn(s.mix(s.filt(x)))); return y+x if STRIDE[s.i]==1 else y
class Net(nn.Module):
    def __init__(s,kinds,w,d):
        super().__init__(); s.a=(kinds,w,d); s.inp=nn.Sequential(nn.Conv1d(32,w,1,bias=False),nn.BatchNorm1d(w),nn.ReLU())
        s.body=nn.Sequential(*[Block(w,i,k) for i,k in enumerate(kinds)]); s.out=nn.Conv1d(w,d,1)
    def forward(s,x): return s.out(s.body(s.inp(x.transpose(1,2)))[...,9:]).transpose(1,2)

def recur(m,x):
    """Same network frame by frame: 2 numbers of state per channel and decay block. x (frames,32)"""
    out=[]; st=[torch.zeros(m.a[1],dtype=torch.complex64) for _ in m.body]; fir=[torch.zeros(m.a[1],5) for _ in m.body]
    for t in range(len(x)):
        v=m.inp(x[t][None,:,None]); n=t
        for i,bl in enumerate(m.body):
            u=v[0,:,0]; T=bl.t
            if isinstance(T,Decay):
                st[i]=st[i]*torch.exp(torch.complex(-T.rate(),-T.om))+u; y=T.b*st[i].real-T.c*st[i].imag+T.d*u
            else: fir[i]=torch.cat([u[:,None],fir[i][:,:-1]],1); y=(fir[i]*T.k).sum(1)
            if STRIDE[i]==2 and n%2!=FIRST[i]: break
            y=F.relu(bl.bn(bl.mix(y[None,:,None]))); v=y+v if STRIDE[i]==1 else y; n//=STRIDE[i]
        else: out.append(m.out(v)[0,:,0])
    return torch.stack(out)[9:]

def load(path): a,s=torch.load(path); m=Net(*a); m.load_state_dict(s); return m.eval()
def build(path): return runner(load(path))

def fit(m,minutes,loss,lr=3e-3,wd=1e-3):
    """metric.fit, but tau and w learn at 0.3x and without weight decay"""
    sl=[p for n,p in m.named_parameters() if n.endswith(("t.tau","t.om"))]; ids={id(p) for p in sl}
    o=torch.optim.AdamW([dict(params=[p for p in m.parameters() if id(p) not in ids],weight_decay=wd,k=1.)]+([dict(params=sl,weight_decay=0.,k=.3)] if sl else []),lr)
    t0=time.time(); i=0; a=None
    while (p:=(time.time()-t0)/60/minutes)<1:
        for g in o.param_groups: g["lr"]=g["k"]*lr*min(1,p*20+.05)*(np.cos(np.pi*p)/2+.5)
        l=loss(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),5.); o.step(); i+=1
        a=float(l) if a is None else a*.98+float(l)*.02
        if i%200==0: print(f"{(time.time()-t0)/60:.1f} min step {i} loss {a:.3f}",flush=True)
    print("steps",i,"last loss",round(a,3)); m.eval(); return m

def carry(f):
    """How much sound before a phrase changes its vectors: cosine of the phrase steps after quiet
    against after speech, by time since the phrase began."""
    import pickle
    neg=np.load(lab.L/"val-neg.npy",mmap_mode="r"); e=f(np.asarray(neg[:200000])); mu,sd=e.mean(0),e.std(0)+1e-6; N=lambda x: lab.unit((x-mu)/sd)
    r=np.random.default_rng(0); rows=[]
    for t in pickle.load(open(lab.L/"val.pkl","rb")):
        for x,n in t["take"][:1]:
            y=x.copy(); j=r.integers(len(neg)-lab.LEAD); y[:lab.LEAD]=neg[j:j+lab.LEAD]
            i0=int(np.ceil((lab.LEAD+25-76)/8)); c=(N(f(x))*N(f(y))).sum(1)[i0:i0+12]
            if len(c)==12: rows.append(c)
    print("carry-over cosine, 250 ms after phrase start then every 80 ms:",np.mean(rows,0).round(3).tolist(),len(rows),"takes",flush=True)

if __name__=="__main__":
    from recipe import Copy
    name,kinds,w,d,mins=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); seed=int(sys.argv[6]) if len(sys.argv)>6 else 0; save=len(sys.argv)<=7 or sys.argv[7]=="1"
    torch.set_num_threads(1); torch.manual_seed(seed); m=Net(kinds,w,d); print(name,nparam(m),"parameters",flush=True)
    C=Copy(d,seed=seed+1)
    def loss(): x,y=C(); return 1-F.cosine_similarity(m(x),y,-1).mean()
    fit(m,mins,loss); p=lab.L/f"{name}.pt"; torch.save((m.a,m.state_dict()),p); f=build(p)
    for i,b in enumerate(m.body):
        if isinstance(b.t,Decay): print("block",i+1,"tau steps",(1/b.t.rate()).detach().numpy().round(1).tolist())
    with torch.no_grad():
        x=torch.from_numpy(C.D[0]["x"][1][5000:5400].astype("f4")); u,v=m(x[None])[0],recur(m,x)
        print("streaming, largest difference relative to output spread",float((u-v).abs().max()/u.std()),flush=True)
    carry(f); lab.evaluate(name,f,size_note=f"{nparam(m)} parameters",save=save)
