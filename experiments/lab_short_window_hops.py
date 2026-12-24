"""No training: the same weights read out every 80, 40 or 20 ms, and paired differences (same resampled speakers and families)."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from metric import runner
from student import Student
from lab_short_window import build
torch.set_num_threads(1); L=lab.L; boots={}; std=np.std
def keep(b,*a,**k): keep.last=np.array(b); return std(b,*a,**k)   # lab.evaluate calls np.std only on its 300 resampled scores
np.std=keep
def finer(f,see,hop,times):
    """run on shifted copies and interleave"""
    h=hop//times
    def g(x):
        T=(len(x)-see)//h+1; p=[f(x[i*h:]) for i in range(times)]; out=np.zeros((T,p[0].shape[1]),"f4")
        for i in range(times): out[i::times]=p[i]
        return out
    return g,see,h
def every(f,see,hop,n): return (lambda x: f(x)[::n]),see,hop*n
def base(p):
    m=Student(16); m.load_state_dict(torch.load(p)[2]); m.eval(); return runner(m),76,8
def run(n,q):
    f,see,hop=q; lab.evaluate("short-window hops: "+n,f,see=see,hop=hop,size_note="same weights"); boots[n]=(keep.last,)
R=base(L/"r-copy.pt"); A=build(L/"short-window-v40h8.pt"); Z=build(L/"short-window-v40h4.pt")
run("r-copy 80ms",R); run("r-copy 40ms",finer(*R,2)); run("v40h8 80ms",A); run("v40h8 40ms",finer(*A,2)); run("v40h4 40ms",Z); run("v40h4 80ms",every(*Z,2))
for a,b in(("r-copy 40ms","r-copy 80ms"),("v40h8 40ms","v40h8 80ms"),("v40h4 40ms","v40h4 80ms"),("v40h8 80ms","r-copy 80ms"),("v40h4 40ms","r-copy 80ms"),("v40h4 40ms","r-copy 40ms"),("v40h4 40ms","v40h8 40ms")):
    d=boots[a][0]-boots[b][0]; print(f"{a} minus {b}: {d.mean():.1f} +- {std(d):.1f}",flush=True)
