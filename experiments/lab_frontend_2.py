"""frontend-2: PCEN in place of the log at the network's input; the copy targets stay the same.
python experiments/lab_frontend_2.py train NAME MODE MINUTES [SEED]   MODE: fixed | trained | log (log + the same input scaling)
python experiments/lab_frontend_2.py streams                          once, before training: running means of the training sound
python experiments/lab_frontend_2.py plain                            matching with no network
build(path) returns the callable for lab.evaluate (see=76, hop=8)."""
import sys,time; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from torch import nn
from torch.nn import functional as F
from scipy.fft import dct
from scipy.signal import lfilter
from metric import fit,runner
from recipe import Copy
from student import Student,nparam
def running(x,rates=(.015,.08)):
    """log10 of each band's causal running mean of power. (...,T,32) -> same shape. Starts at the mean of the first 10 frames."""
    E=10.**(np.asarray(x,"f4")-2); M=np.empty_like(E)
    for k in range(2):
        s=rates[k]; e=E[...,k::2]; M[...,k::2]=lfilter(np.array([s],"f4"),np.array([1,s-1],"f4"),e,axis=-2,zi=(1-s)*e[...,:10,:].mean(-2,keepdims=True))[0]
    return np.log10(M+1e-6)
def pcen(x,rates=(.015,.08),a=.98,d=2.,r=.5): return ((10.**(np.asarray(x,"f4")-2-a*running(x,rates))+d)**r-d**r).astype("f4")
def prep(x): x=np.asarray(x,"f4"); return np.concatenate([x,running(x)],-1).astype("f4")   # 64 columns: log-mel, log running mean

class Front(nn.Module):
    def __init__(s,w,mode):
        super().__init__(); s.mode=mode; s.net=Student(w); s.bn=nn.BatchNorm1d(32,affine=False)
        q=torch.zeros(3)                      # AdamW moves q by about lr, so the scalars below move at 0.1 x lr
        if mode=="trained": s.q=nn.Parameter(q)
        else: s.register_buffer("q",q)
        s.register_buffer("p0",torch.tensor([np.log(.98/.02),np.log(2.),0.],dtype=torch.float32))
    def scalars(s): p=s.p0+.1*s.q; return p[0].sigmoid(),p[1].exp(),p[2].sigmoid()
    def forward(s,z):
        x=z[...,:32]
        if s.mode!="log": a,d,r=s.scalars(); x=((((x-2-a*z[...,32:])*2.302585).exp()+d).log()*r).exp()-d**r
        return s.net(s.bn(x.transpose(1,2)).transpose(1,2))
class Warm(Copy):
    """Same draws as Copy, plus the running mean, computed once over each whole training stream as in live use"""
    def __init__(s,**k):
        super().__init__(**k)
        for l,v in zip(("pl","en"),s.D): v["m"]=[np.load(lab.L/f"frontend-2-run-{l}-{k}.npy",mmap_mode="r") for k in("clean","n0","n1")]
    def __call__(s,b=64):
        X,Y=[],[]
        for v in s.D:
            f0,t0,n=v["at"]; j=s.r.choice(len(n),b,p=n/n.sum()); o=(s.r.random(b)*(n[j]-15)).astype(int); fi=(f0[j]+o*8)[:,None]+np.arange(196); c=s.r.integers(3,size=b)
            for q in range(3):
                k=c==q; X.append(np.concatenate([v["x"][q][fi[k]],v["m"][q][fi[k]]],-1)); Y.append(v["t"][((t0[j]+o)[:,None]+np.arange(16))[k]])
        return torch.from_numpy(np.concatenate(X).astype("f4")),torch.from_numpy(np.concatenate(Y))
def streams():
    for l in("pl","en"):
        for k in("clean","n0","n1"):
            x=np.load(lab.L/f"bg-{l}-{k}.npy",mmap_mode="r"); out=np.lib.format.open_memmap(lab.L/f"frontend-2-run-{l}-{k}.npy","w+","f2",x.shape)
            for c in range(0,32,2): out[:,c:c+2]=running(x[:,c:c+2])
            print(l,k,x.shape,out[1000,:4],flush=True)
def model(m): f=runner(m); return lambda x: f(prep(x)) if len(x)>=76 else np.zeros((0,32),"f4")
def build(path):
    w,mode,s=torch.load(path); m=Front(w,mode); m.load_state_dict(s); m.eval(); return model(m)

if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="streams": streams()
    elif sys.argv[1]=="plain":
        cep=lambda f,h: lambda x: (lambda y: y[:len(y)//h*h].reshape(-1,h,13).mean(1))(dct(f(x),axis=1,norm="ortho")[:,1:14])
        log=lambda x: np.asarray(x,"f4")*2.3026
        for n,f,h in(("log hop2",log,2),("pcen hop2",pcen,2),("pcen hop4",pcen,4),("pcen one rate .025 hop4",lambda x:pcen(x,(.025,.025)),4)): lab.evaluate("frontend-2 plain "+n,cep(f,h),see=h,hop=h,size_note="0 parameters")
    else:
        name,mode,mins=sys.argv[2],sys.argv[3],float(sys.argv[4]); seed=int(sys.argv[5]) if len(sys.argv)>5 else 0
        torch.manual_seed(seed); m=Front(16,mode); C=Warm(seed=seed+1); n=[0]
        def loss(): x,y=C(); n[0]+=1; return 1-F.cosine_similarity(m(x),y,-1).mean()
        fit(m,mins,loss); print("steps",n[0],"alpha delta r",[round(float(v),4) for v in m.scalars()],"scale",m.bn.running_mean.numpy().round(2)[:6],flush=True)
        torch.save((16,mode,m.state_dict()),lab.L/f"{name}.pt")
        lab.evaluate(name,build(lab.L/f"{name}.pt"),size_note=f"{nparam(m)} parameters"+("" if mode=="log" else ", 32 running means"),save=mins>=5)
