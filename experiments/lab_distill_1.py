"""distill-1: copy with a step-similarity goal and/or a stronger teacher.
python experiments/lab_distill_1.py eval NAME PATH                         score saved weights
python experiments/lab_distill_1.py teach NAME MINUTES START.pt            tune a wide teacher: copy + .3 metric
python experiments/lab_distill_1.py copy NAME WIDTH MINUTES COS SIM [TEACHER.pt [FAMILIES]]
COS, SIM: weights of the cosine goal and of the step-similarity goal. Without TEACHER the target is
Google (32 reduced numbers, as recipe.py). With it: the teacher's output on the CLEAN sound; FAMILIES > 0 adds
that many phrase families (16 clips each) of training clips per batch."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,torch,lab,time
from torch.nn import functional as F
from metric import Batches,aligned,supcon,fit,runner
from recipe import Copy
from student import Student,nparam

def load(path):
    w,d,s=torch.load(path); m=Student(w,d); m.load_state_dict(s); return m.eval()
def build(path): return runner(load(path))

def simloss(e,y,k=768):
    """Same cosine matrix between steps as the teacher, after the mean/spread removal the matcher also does.
    Similar pairs (teacher > .4) and the rest weigh the same."""
    e,y=e.flatten(0,1),y.flatten(0,1); i=torch.randperm(len(e))[:k]; e,y=e[i],y[i]
    g=lambda v: F.normalize((v-v.mean(0))/(v.std(0)+1e-4),dim=-1)
    e,y=g(e),g(y); S,T=e@e.T,y@y.T; off=~torch.eye(len(i),dtype=torch.bool); q=(S-T)**2; hi=(T>.4)&off; lo=(T<=.4)&off
    return .5*q[hi].mean()+.5*q[lo].mean()

class TeacherCopy(Copy):
    """Same clips as Copy, target from our own teacher on the clean version"""
    def __init__(s,path):
        super().__init__(); t=time.time(); m=load(path)
        with torch.no_grad():
            for v in s.D:
                n=v["n"]; f0=np.r_[0,np.cumsum((n-1)*8+76)]
                v["t"]=np.concatenate([m(torch.from_numpy(v["x"][0][f0[i]:f0[i+1]].astype("f4"))[None])[0].numpy() for i in range(len(n))])
            a=np.concatenate([v["t"] for v in s.D]); s.mu,s.sd=a.mean(0),a.std(0)+1e-6; s.N=lambda a: ((a-s.mu)/s.sd/np.linalg.norm((a-s.mu)/s.sd,axis=-1,keepdims=True)).astype("f4")
            for v in s.D: v["t"]=s.N(v["t"])
        s.m=m; print("teacher targets",round(time.time()-t),"s",flush=True)
class Families(Batches):
    def __init__(s,families,T):
        super().__init__(families=families); t=time.time(); s.t=[]
        with torch.no_grad():
            for q in s.S: x=q["x"]; s.t.append(T.N(np.concatenate([T.m(torch.from_numpy(x[i:i+128,0].astype("f4"))).numpy() for i in range(0,len(x),128)])))
        print("family targets",round(time.time()-t),"s",flush=True)
    def __call__(s):
        X,Y=[],[]
        for i in s.r.choice(len(s.at),s.f,replace=False):
            h,g=s.at[i]
            for v in range(4):
                for j in s.r.choice(g[v],s.c,replace=False): X.append(s.S[h]["x"][j,s.r.integers(3)]); Y.append(s.t[h][j])
        return torch.from_numpy(np.stack(X).astype("f4")),torch.from_numpy(np.stack(Y))

if __name__=="__main__":
    torch.set_num_threads(1); torch.manual_seed(0); a=sys.argv[1:]; name=a[1]; save=True
    if a[0]=="eval": m=load(a[2])
    elif a[0]=="teach":
        mins=float(a[2]); m=load(a[3]).train(); C=Copy(); B=Batches(families=6); save=mins>1
        def loss():
            x,y=C(32); fx,n,fy=B(); s=B.speech(32); k,j=len(x),len(fx)
            c=1-F.cosine_similarity(m(x),y,-1).mean(); e=m(torch.cat([fx,s]))
            return c+.3*supcon(aligned(e[:j],n),fy,aligned(e[j:],torch.randint(50,120,(len(s),))),.15)
        fit(m,mins,loss,lr=1e-3)
    else:
        w,mins,wc,ws=int(a[2]),*map(float,a[3:6]); T=a[6] if len(a)>6 else None; nf=int(a[7]) if len(a)>7 else 0; save=mins>1
        m=Student(w); C=TeacherCopy(T) if T else Copy(); B=Families(nf,C) if nf else None; log=[0,0.,0.]
        def loss():
            P=[C()]+([B()] if B else []); l=0.
            for x,y in P:
                e=m(x); c=1-F.cosine_similarity(e,y,-1).mean(); s=simloss(e,y); l=l+(wc*c+ws*s)/len(P)
                log[0]+=1; log[1]+=float(c.detach()); log[2]+=float(s.detach())
            if log[0]>=4000: print(f"  cosine loss {log[1]/log[0]:.3f} similarity loss {log[2]/log[0]:.4f}",flush=True); log[:]=[0,0.,0.]
            return l
        fit(m,mins,loss)
    if a[0]!="eval": torch.save((m.net[0].out_channels,32,m.state_dict()),lab.L/f"{name}.pt")
    lab.evaluate(name,runner(m),size_note=f"{nparam(m)} parameters",save=save)
