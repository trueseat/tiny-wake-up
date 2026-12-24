"""Copy recipe plus a throw-away sound-recognition (CTC) head on the 40 ms layer.
python experiments/lab_minimalpairs_1.py NAME LAMBDA MINUTES [SEED] [nosave]
Each step: the usual 128 pieces of real speech (copy goal) and 32 synthetic family clips (CTC on their stored sounds),
sharing one batch norm. LAMBDA 0 keeps the clips in the batch but gives them no goal. The head is not saved with the network."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from collections import Counter
from torch import nn
from torch.nn import functional as F
from metric import fit,runner
from recipe import Copy
from student import Student,nparam
CUT=44; TAP=7   # use frames 44..239: 196 like the copy pieces, first sound at 76; TAP: layers shared with the head
def clean(s): return s.replace("ç","x").replace("ɣ","x").translate({ord(c):None for c in "ˈˌːʲ ʔ\u0303\u0329\u0327"})
class Sounds:
    """(b,196,32) clips and their sounds; held gives the validation families instead"""
    def __init__(s,seed=0,held=False):
        s.r=np.random.default_rng(seed); s.S=lab.training_clips(); s.at=[]; s.y=[]; t=[]
        for h in range(4):
            with np.load(f"data/speech/families/{h}.npz") as z: t.append([clean(q) for q in z["sounds"]])
        n=Counter(c for q in t for x in q for c in x); s.sym=sorted(c for c in n if n[c]>=200)
        for h,q in enumerate(s.S):
            ok=(q["frames"]>=30)&(q["frames"]<lab.T_FRAMES-lab.T_LEAD)&((q["family"]%11==0)==held)
            for i in np.flatnonzero(ok): s.at.append((h,i)); s.y.append([s.sym.index(c)+1 for c in t[h][i] if c in s.sym])
        print(len(s.sym),"sounds","".join(s.sym),len(s.at),"clips",flush=True)
    def __call__(s,b=32,pick=None,version=None):
        k=s.r.choice(len(s.at),b,replace=False) if pick is None else pick; v=s.r.integers(3,size=len(k)) if version is None else [version]*len(k)
        X=np.stack([s.S[s.at[i][0]]["x"][s.at[i][1],q,CUT:CUT+196] for i,q in zip(k,v)]).astype("f4"); y=[s.y[i] for i in k]
        return torch.from_numpy(X),torch.tensor([c for q in y for c in q]),torch.tensor([len(q) for q in y])
class Taught(nn.Module):
    def __init__(s,w,P): super().__init__(); s.m=Student(w); s.head=nn.Conv1d(w,2*(P+1),1)
    def forward(s,x,k):
        """first k rows go on to the output, the rest to the head: vectors, log-probabilities (steps of 20 ms, rows, P+1)"""
        z=s.m.net[:TAP](x.transpose(1,2)); q=s.head(z[k:]); b,c,t=q.shape
        return s.m.net[TAP:](z[:k]).transpose(1,2),q.transpose(1,2).reshape(b,2*t,c//2).log_softmax(-1).transpose(0,1)
def ctc(p,y,n): return F.ctc_loss(p,y,torch.full((p.shape[1],),len(p)),n,blank=0,zero_infinity=True)  # mean over clips of loss / sounds
def errors(net,V):
    """greedy sound error rate on held-out families, clean and noisy"""
    out=[]
    for v in(0,1):
        e=t=0
        for a in range(0,min(len(V.at),1536),64):
            x,y,n=V(pick=np.arange(a,min(a+64,len(V.at),1536)),version=v)
            with torch.no_grad(): p=net(x,0)[1].argmax(-1).T.numpy()
            for q,r in zip(p,np.split(y.numpy(),np.cumsum(n.numpy())[:-1])):
                h=[c for i,c in enumerate(q) if c and (i==0 or q[i-1]!=c)]; d=np.arange(len(r)+1)
                for c in h:
                    u=np.minimum(d[1:]+1,d[:-1]+(r!=c)); new=[d[0]+1]
                    for k in u: new.append(min(k,new[-1]+1))
                    d=np.array(new)
                e+=d[-1]; t+=len(r)
        out.append(round(100*e/t,1))
    return out
def build(path):
    w,d,q=torch.load(path); m=Student(w,d); m.load_state_dict(q); m.eval(); return runner(m)
if __name__=="__main__":
    name,lam,mins=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); seed=int(sys.argv[4]) if len(sys.argv)>4 else 0; save="nosave" not in sys.argv
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    C=Copy(seed=seed+1); S=Sounds(seed); V=Sounds(0,True); net=Taught(16,len(S.sym)); log=[]
    torch.manual_seed(seed); net.m.load_state_dict(Student(16).state_dict())  # same start as recipe.py
    def loss():
        x,t=C(); q,y,n=S(); e,p=net(torch.cat([x,q]),len(x)); a=1-F.cosine_similarity(e,t,-1).mean()
        b=ctc(p,y,n) if lam else torch.zeros(()); log.append((float(a),float(b)))
        if len(log)%2000==0: print(f"   step {len(log)} copy {np.mean(log[-500:],0)[0]:.3f} ctc {np.mean(log[-500:],0)[1]:.3f}",flush=True)
        return a+lam*b
    fit(net,mins,loss); print(len(log),"steps; last 500: copy, ctc",np.mean(log[-500:],0).round(3),flush=True)
    if lam: print("held-out sound errors %, clean / noisy",errors(net,V),flush=True)
    if save: torch.save((16,32,net.m.state_dict()),lab.L/f"{name}.pt")
    lab.evaluate(name,runner(net.m),size_note=f"{nparam(net.m)} parameters",save=save)
