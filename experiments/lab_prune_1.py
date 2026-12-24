"""prune-1: the copy recipe with a factorised first layer (32->w pointwise, then depthwise kernel 4 stride 2).
python experiments/lab_prune_1.py NAME WIDTH OUTPUTS MINUTES [nosave]"""
import sys; sys.path.insert(0,"experiments")
import torch,lab
from torch import nn
from torch.nn import functional as F
from metric import fit,runner
from recipe import Copy
from student import Student,nparam

def Net(w,d=32):
    m=Student(w,d)
    m.net[0]=nn.Sequential(nn.Conv1d(32,w,1,bias=False),nn.Conv1d(w,w,4,stride=2,groups=w,bias=False))
    return m
def build(path):
    w,d,s=torch.load(path); m=Net(w,d); m.load_state_dict(s); m.eval(); return runner(m)

if __name__=="__main__":
    name,w,d,mins=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); save="nosave" not in sys.argv
    torch.set_num_threads(1); torch.manual_seed(0); m=Net(w,d); C=Copy(d); print(nparam(m),"parameters",flush=True)
    def loss():
        x,y=C(); return 1-F.cosine_similarity(m(x),y,-1).mean()
    fit(m,mins,loss); p=lab.L/f"{name}.pt"; torch.save((w,d,m.state_dict()),p)
    lab.evaluate(name,build(p),size_note=f"{nparam(m)} parameters",save=save)
