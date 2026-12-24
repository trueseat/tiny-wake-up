"""12 pooled bands every 20 ms instead of 32 every 10 ms, trained with the copy recipe.
python experiments/lab_frontend_1.py NAME WIDTH MINUTES [SEED=0] [SAVE=1] [BANDS=12] [POOL_TIME=1]
POOL_TIME=0 keeps 10 ms frames and the kernel 4 stride 2 first layer (isolates the band count).
The pooling is fixed arithmetic (triangles over the 32 power bands), no gradient; the device would compute it from the FFT."""
import sys; sys.path.insert(0,"experiments")
import torch,lab
from torch import nn
from torch.nn import functional as F
from metric import fit,runner
from student import Student,nparam

class Pooled(nn.Module):
    def __init__(s,w,bands=12,pool=1,d=32):
        super().__init__(); s.pool=pool; s.net=Student(w,d).net
        s.net[0]=nn.Conv1d(bands,w,2,bias=False) if pool else nn.Conv1d(bands,w,4,stride=2,bias=False)
        i=torch.arange(32.)[:,None]; c=torch.linspace(0,31,bands)[None]
        s.register_buffer("G",(1-(i-c).abs()/(31/(bands-1))).clamp(min=0))
    def front(s,x):
        with torch.no_grad():
            b=torch.exp((x-2)*2.302585093)@s.G
            if s.pool: T=b.shape[1]//2; b=(b[:,:2*T:2]+b[:,1:2*T:2])/2
            return b.clamp(min=1e-10).log10()+2
    def forward(s,x): return s.net(s.front(x).transpose(1,2)).transpose(1,2)

def build(path):
    w,bands,pool,sd=torch.load(path); m=Pooled(w,bands,pool); m.load_state_dict(sd); return runner(m.eval())

if __name__=="__main__":
    from recipe import Copy
    a=sys.argv; name,w,mins=a[1],int(a[2]),float(a[3]); seed,save,bands,pool=[int(a[i]) if len(a)>i else v for i,v in((4,0),(5,1),(6,12),(7,1))]
    torch.set_num_threads(1); torch.manual_seed(seed); m=Pooled(w,bands,pool); C=Copy(seed=1+seed); n=0
    def loss():
        global n; n+=1; x,y=C(); return 1-F.cosine_similarity(m(x),y,-1).mean()
    fit(m,mins,loss); print(n,"steps",flush=True)
    p=lab.L/f"{name}.pt"; torch.save((w,bands,pool,m.state_dict()),p)
    lab.evaluate(name,build(p),size_note=f"{nparam(m)} parameters",save=bool(save))
