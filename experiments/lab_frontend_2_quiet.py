"""frontend-2, third run: as lab_frontend_2 "trained", but half of the training crops start from a running mean that has
(partly) decayed to a quiet room, because takes are recorded after silence. The teacher targets do not depend on it.
python experiments/lab_frontend_2_quiet.py NAME MODE MINUTES          build(path) as in lab_frontend_2"""
import sys; sys.path.insert(0,"experiments")
from lab_frontend_2 import *
RATE=np.where(np.arange(32)%2,.08,.015).astype("f4")
def restart(x,m,r):
    """x, m (b,T,32) log-mel and log running mean. The mean before the crop is replaced: quiet began 0-100 frames earlier."""
    E=10.**(x-2); first=10.**m[:,0]; prev=np.maximum((first-RATE*E[:,0])/(1-RATE),0)
    g=(1-RATE)**r.integers(0,101,(len(x),1)); quiet=10.**r.uniform(1,3,(len(x),1)); z=(1-g)*np.minimum(quiet,prev)+g*prev
    M=np.empty_like(E)
    for k in range(2): s=float(RATE[k]); M[...,k::2]=lfilter(np.array([s],"f4"),np.array([1,s-1],"f4"),E[...,k::2],axis=1,zi=((1-s)*z[:,None,k::2]).astype("f4"))[0]
    return np.log10(M+1e-6).astype("f4")
class Quiet(Warm):
    def __init__(s,**k): super().__init__(**k); s.q=np.random.default_rng(99)
    def __call__(s,b=64):
        X,Y=super().__call__(b); x=X.numpy(); k=np.flatnonzero(s.q.random(len(x))<.5); x[k,:,32:]=restart(x[k,:,:32],x[k,:,32:],s.q); return X,Y
if __name__=="__main__":
    torch.set_num_threads(1); name,mode,mins=sys.argv[1],sys.argv[2],float(sys.argv[3]); torch.manual_seed(0); m=Front(16,mode); C=Quiet(seed=1); n=[0]
    def loss(): x,y=C(); n[0]+=1; return 1-F.cosine_similarity(m(x),y,-1).mean()
    fit(m,mins,loss); print("steps",n[0],"alpha delta r",[round(float(v),4) for v in m.scalars()],flush=True)
    torch.save((16,mode,m.state_dict()),lab.L/f"{name}.pt"); lab.evaluate(name,build(lab.L/f"{name}.pt"),size_note=f"{nparam(m)} parameters, 32 running means",save=mins>=5)
