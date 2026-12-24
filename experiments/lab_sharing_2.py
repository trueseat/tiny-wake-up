"""One separable block applied nine times (own batch norm each time), grouped and shuffled, with the copy recipe.
python experiments/lab_sharing_2.py NAME WIDTH GROUPS MINUTES [SAVE 0/1] [SEED]
Same view as Student: 76 frames -> 1 vector, every 8 frames, no padding. Lengths 76 >37 >35 33 31 >15 >13 11 9 7 >3 >1.
Left out from the recipe: L2-normalising the output, because the baseline does not (cosine loss is the same)."""
import sys,time; sys.path.insert(0,"experiments")
import torch,lab
from torch import nn
from torch.nn import functional as F
from metric import fit,runner
from student import nparam
ST=(1,1,1,2,1,1,1,1,2)
def shuffle(x,g):
    if g==1: return x
    b,w,t=x.shape; return x.view(b,g,w//g,t).transpose(1,2).reshape(b,w,t)
class Shared(nn.Module):
    def __init__(s,w,g,d=32):
        super().__init__(); s.w,s.g=w,g
        s.sd=nn.Conv1d(32,32,4,stride=2,groups=32,bias=False); s.sp=nn.Conv1d(32,w,1,groups=g,bias=False); s.sb=nn.BatchNorm1d(w)
        s.K=nn.Conv1d(w,w,3,groups=w,bias=False); s.P=nn.Conv1d(w,w,1,groups=g,bias=False); s.bn=nn.ModuleList(nn.BatchNorm1d(w) for _ in ST)
        s.od=nn.Conv1d(w,w,3,groups=w,bias=False); s.op=nn.Conv1d(w,d,1,groups=g)
    def forward(s,x):
        x=shuffle(F.relu(s.sb(s.sp(s.sd(x.transpose(1,2))))),s.g)
        for t,bn in zip(ST,s.bn):
            y=F.relu(bn(shuffle(s.P(F.conv1d(x,s.K.weight,stride=t,groups=s.w)),s.g)))
            x=y+x[...,1:-1] if t==1 else y
        return s.op(s.od(x)).transpose(1,2)
def macs(w,g): # multiplications per output step; batch norm scales cannot be folded into shared weights, so they count
    return 4*(128+32*w//g)+23*(3*w+w*w//g+w)+3*w+32*w//g
def load(path):
    w,g,sd=torch.load(path); m=Shared(w,g); m.load_state_dict(sd); return m.eval()
def build(path): return runner(load(path))
if __name__=="__main__":
    from recipe import Copy
    a=sys.argv[1:]+[None]*3; name,w,g,mins,save,seed=a[0],int(a[1]),int(a[2]),float(a[3]),a[4]!="0",int(a[5] or 0)
    torch.set_num_threads(1); torch.manual_seed(seed); m=Shared(w,g); C=Copy(seed=1+seed); k=[0]
    print(name,"width",w,"groups",g,"seed",seed,nparam(m),"parameters",macs(w,g),"multiplications per 80 ms",flush=True)
    def loss():
        x,y=C(); k[0]+=1; return 1-F.cosine_similarity(m(x),y,-1).mean()
    t=time.time(); fit(m,mins,loss); print(f"{k[0]} steps, {1000*(time.time()-t)/k[0]:.0f} ms each",flush=True)
    torch.save((w,g,m.state_dict()),lab.L/f"{name}.pt")
    lab.evaluate(name,build(lab.L/f"{name}.pt"),size_note=f"{nparam(m)} parameters",save=save)
