"""Shorter view for the width-16 Student, trained with the copy recipe of recipe.py.
python experiments/lab_short_window.py lag                      (which lag fits which view; ridge on held-out batches)
python experiments/lab_short_window.py NAME SHAPE LAG MINUTES [nosave] [SEED]
LAG: the student's view ends LAG frames before the end of the 76-frame view its target came from."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from torch import nn
from torch.nn import functional as F
from metric import fit,runner
from recipe import Copy
from student import Sep,nparam
# first kernel (stride 2), then (kernel, stride) blocks, then last kernel. Same number of layers as Student.
SHAPES={"v76h8":(4,[(5,1),(5,1),(3,2),(5,1),(3,2)],4),   # the baseline Student
        "v40h8":(4,[(3,1),(3,1),(3,2),(3,1),(3,2)],2),
        "v40h4":(4,[(3,1),(3,1),(3,2),(3,1),(3,1)],3),
        "v56h8":(4,[(5,1),(5,1),(3,2),(3,1),(3,2)],3)}
def geometry(shape):
    a,b,c=SHAPES[shape]; see,hop=a,2
    for k,s in b: see+=(k-1)*hop; hop*=s
    return see+(c-1)*hop,hop
class Short(nn.Module):
    def __init__(s,shape,w=16,d=32):
        super().__init__(); a,b,c=SHAPES[shape]
        s.net=nn.Sequential(nn.Conv1d(32,w,a,stride=2,bias=False),nn.BatchNorm1d(w),nn.ReLU(),*[Sep(w,k,st) for k,st in b],nn.Sequential(nn.Conv1d(w,w,c,groups=w,bias=False),nn.Conv1d(w,d,1)))
    def forward(s,x): return s.net(x.transpose(1,2)).transpose(1,2)
def build(path):
    """-> (callable, see, hop) for lab.evaluate"""
    shape,lag,sd=torch.load(path,weights_only=False); m=Short(shape); m.load_state_dict(sd); m.eval(); return (runner(m,*geometry(shape)),*geometry(shape))
def lags():
    C=Copy(); tr=[C(64) for _ in range(40)]; te=[C(64) for _ in range(10)]
    for see in(40,56,76):
        for lag in range(0,77-see,6):
            def feat(B):
                X=[];Y=[]
                for x,y in B:
                    i=(76-lag-see)+8*np.arange(0,16,2)[:,None]+np.arange(see); u=x[:,i].reshape(len(x)*8,see//2,2,32).mean(2); X.append(u.flatten(1)); Y.append(y[:,::2].flatten(0,1))
                X=torch.cat(X); return torch.cat([X,torch.ones(len(X),1)],1),torch.cat(Y)
            X,Y=feat(tr); mu=X.mean(0); mu[-1]=0; X=X-mu; W=torch.linalg.solve(X.T@X+300*torch.eye(X.shape[1]),X.T@Y); X,Y=feat(te)
            print(f"see {see} lag {lag}: held-out cosine {F.cosine_similarity((X-mu)@W,Y,-1).mean():.3f}",flush=True)
if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="lag": lags(); sys.exit()
    name,shape,lag,mins=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); save="nosave" not in sys.argv; seed=next((int(a) for a in sys.argv[5:] if a.isdigit()),0)
    torch.manual_seed(seed); m=Short(shape); see,hop=geometry(shape); C=Copy(seed=1+seed); a=76-lag-see; assert a>=0
    print(shape,"see",see,"hop",hop,"lag",lag,"parameters",nparam(m),flush=True)
    def loss():
        x,y=C(); e=m(x[:,a:a+see+120])[:,::8//hop]; assert e.shape==y.shape; return 1-F.cosine_similarity(e,y,-1).mean()
    fit(m,mins,loss); p=lab.L/(f"{name}.pt" if save else f"{name}-smoke.pt"); torch.save((shape,lag,m.state_dict()),p)
    f,see,hop=build(p); lab.evaluate(name,f,see=see,hop=hop,size_note=f"{nparam(m)} parameters",save=save)
