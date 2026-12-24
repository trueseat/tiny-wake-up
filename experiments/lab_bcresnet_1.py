"""Small strided BC-ResNet (2-D convolutions, shared over frequency) with the copy recipe.
python experiments/lab_bcresnet_1.py NAME WIDTHS|size MINUTES [ssn|bn] [SEED] [SAVE 0/1] [LR] [BATCH] [STEPS]
WIDTHS|size s16 is the plain 1-D Student(16); STEPS runs that many steps instead of MINUTES (same schedule), as a control.
Same view as Student: 76 frames -> 1 vector, every 8 frames, no padding in time."""
import sys,time; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from torch import nn
from torch.nn import functional as F
from metric import fit,runner
from student import Student,nparam
SIZES={"4392":(16,8,12,16,16,20),"2992":(12,6,8,12,12,16),"7504":(16,8,16,24,24,32)}
class SSN(nn.Module):
    def __init__(s,c,S): super().__init__(); s.S=S; s.n=nn.BatchNorm2d(c*S)
    def forward(s,x):
        b,c,f,t=x.shape; return s.n(x.reshape(b,c*s.S,f//s.S,t)).reshape(b,c,f,t)
class Block(nn.Module):
    def __init__(s,i,o,down=False,S=4):
        super().__init__(); s.skip=i==o and not down
        s.mix=nn.Sequential(nn.Conv2d(i,o,1,bias=False),nn.BatchNorm2d(o),nn.ReLU()) if i!=o else nn.Identity()
        s.f2=nn.Conv2d(o,o,(3,3) if down else (3,1),stride=2 if down else 1,padding=(1,0),groups=o,bias=False); s.ssn=SSN(o,S)
        s.f1=nn.Sequential(nn.Conv1d(o,o,3,groups=o,bias=False),nn.BatchNorm1d(o),nn.ReLU(),nn.Conv1d(o,o,1,bias=False))
    def forward(s,x):
        y=s.ssn(s.f2(s.mix(x))); z=y[...,1:-1]+s.f1(y.mean(2))[:,:,None]
        return F.relu(z+x[...,1:-1] if s.skip else z)
class BC(nn.Module):
    def __init__(s,w,S=4,d=32):
        super().__init__(); h,a,b,c,e,g=w
        s.head=nn.Sequential(nn.Conv2d(1,h,(5,4),stride=2,padding=(2,0),bias=False),nn.BatchNorm2d(h),nn.ReLU())
        s.net=nn.Sequential(Block(h,a,S=S),Block(a,b,True,S),Block(b,c,True,S),Block(c,e,S=S),Block(e,g,S=S))
        s.tail=nn.Conv2d(g,g,(4,1),groups=g,bias=False); s.out=nn.Conv1d(g,d,1)
    def forward(s,x): return s.out(s.tail(s.net(s.head(x.transpose(1,2)[:,None])))[:,:,0]).transpose(1,2)
def make(w,S): return Student(w) if isinstance(w,int) else BC(w,S)
def fit_steps(m,n,step_loss,lr=3e-3,wd=1e-3):  # metric.fit with progress counted in steps
    o=torch.optim.AdamW(m.parameters(),lr,weight_decay=wd); a=None
    for i in range(n):
        p=i/n
        for g in o.param_groups: g["lr"]=lr*min(1,p*20+.05)*(np.cos(np.pi*p)/2+.5)
        l=step_loss(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),5.); o.step(); a=float(l) if a is None else a*.98+float(l)*.02
        if i%200==199: print(f"step {i+1} loss {a:.3f}",flush=True)
    m.eval()
def load(path):
    w,S,sd=torch.load(path); m=make(w,S); m.load_state_dict(sd); return m.eval()
def run(m,see=76,hop=8,chunk=2000):  # smaller pieces than metric.runner: 2-D maps are 16 bands x 16 channels
    def f(x):
        T=(len(x)-see)//hop+1
        if T<1: return np.zeros((0,1),"f4")
        with torch.no_grad(): return np.concatenate([m(torch.from_numpy(np.asarray(x[i*hop:(min(i+chunk,T)-1)*hop+see],"f4"))[None])[0].numpy() for i in range(0,T,chunk)])
    return f
def build(path): return run(load(path))
if __name__=="__main__":
    from recipe import Copy
    a=sys.argv[1:]+[None]*9; name,size,mins=a[0],a[1],float(a[2]); S=1 if a[3]=="bn" else 4; seed=int(a[4] or 0); save=a[5]!="0"; lr=float(a[6] or 3e-3); batch=int(a[7] or 64); steps=int(a[8] or 0)
    torch.set_num_threads(1); torch.manual_seed(seed); w=16 if size=="s16" else SIZES[size]; m=make(w,S); C=Copy(seed=1+seed); k=[0,0.,0.]
    print(name,size,"S",S,"seed",seed,"batch",batch,nparam(m),"parameters",flush=True)
    def loss():
        t=time.time(); x,y=C(batch); k[1]+=time.time()-t; k[0]+=1
        return 1-F.cosine_similarity(m(x),y,-1).mean()
    t=time.time(); (fit_steps(m,steps,loss,lr) if steps else fit(m,mins,loss,lr=lr)); print(f"{k[0]} steps, {1000*(time.time()-t)/k[0]:.0f} ms each, of which data {1000*k[1]/k[0]:.0f}",flush=True)
    if save: torch.save((w,S,m.state_dict()),lab.L/f"{name}.pt")
    lab.evaluate(name,run(m),size_note=f"{nparam(m)} parameters",save=save)
