"""fusion-1: MFCC (free, from the same log-mel) joined to the network's vector inside one time warping.
sweep:  python experiments/lab_fusion_1.py sweep CHECKPOINT WEIGHTS(comma list, 'or' = either-fires) [smoke]
train:  python experiments/lab_fusion_1.py train NAME WIDTH MINUTES TRAIN_WEIGHT RELATION TEST_WEIGHTS [smoke]
A joined step is [sqrt(1-a) unit(net), sqrt(a) unit(mfcc)], so 1-dot is (1-a)*net cost + a*mfcc cost."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from torch.nn import functional as F
from metric import fit,runner
from recipe import Copy
from student import Student,nparam
from tinywake.match import distances,unit
SLICE=64
k=np.arange(32); DCT=(np.cos(np.pi*(k[None]+.5)*np.arange(1,14)[:,None]/32)*(2/32)**.5).astype("f4").T  # orthonormal DCT-II, rows 1..13

def mfcc(x,T,at=SLICE):
    """(frames,32) -> (T,26): two 4-frame means of 13 cepstra, late in each 76-frame view"""
    c=np.asarray(x,"f4")@DCT; s=np.concatenate([np.zeros((1,13)),np.cumsum(c,0,dtype="f8")]); i=np.arange(T)*8+at
    return np.concatenate([(s[i+4]-s[i])/4,(s[i+8]-s[i+4])/4],1).astype("f4")
def raw(m,slice=SLICE):
    net=runner(m)
    def f(x): e=net(x); return e,mfcc(x,len(e),slice)
    return f
def stats(f):
    """mean/std of both parts on training speech, half clean and half noisy (4 h)"""
    E,M=zip(*[f(np.asarray(z[a:a+90000],"f4")) for v in lab.background().values() for z in v for a in(0,len(z)//2,len(z)-90000,len(z)//4)])
    s=lambda q:(np.concatenate(q).mean(0),np.concatenate(q).std(0)+1e-6); return *s(E),*s(M)
def join(f,st,a):
    def g(x):
        e,m=f(x); return np.concatenate([(1-a)**.5*unit((e-st[0])/st[1]),a**.5*unit((m-st[2])/st[3])],1).astype("f4") if len(e) else np.zeros((0,58),"f4")
    return g
def build(path,a=None):
    """callable for lab.evaluate(..., normalise=False)"""
    d=torch.load(path,weights_only=False)
    if isinstance(d,tuple): m=Student(d[0]); m.load_state_dict(d[2]); st=None; a=.2 if a is None else a
    else: m=Student(d["w"]); m.load_state_dict(d["state"]); st=d["stats"]; a=d["a"] if a is None else a
    m.eval(); f=raw(m); return join(f,st or stats(f),a)
def either(g):
    """distance = smaller of net/threshold and mfcc/threshold; thresholds at .25 false triggers per hour each,
    on 8 h of training speech. g must be joined with a=.5 (both parts then have length sqrt(.5))"""
    bg=np.concatenate([g(np.asarray(z[len(z)//3:][:720000],"f4")) for v in lab.background().values() for z in v])*2**.5; mem={}
    parts=lambda q,s:[distances(q[:,c],s[:,c]) for c in(slice(0,32),slice(32,58))]
    def th(d,K=2,g=19):
        for _ in range(K+1): j=int(d.argmin()); v=d[j]; d[max(0,j-g):j+g]=np.inf
        return max(v,1e-3)
    def match(q,s):
        q=q*2**.5; b=q.tobytes()
        if b not in mem: mem[b]=[th(d) for d in parts(q,bg)]
        return np.minimum(*[d/t for d,t in zip(parts(q,s*2**.5),mem[b])])
    return match
def score(name,m,st,weights,save):
    f=raw(m); n=nparam(m)
    for a in weights:
        o=a=="or"; g=join(f,st,.5 if o else float(a))
        note=f"{n} parameters + 32 means/stds x2" + ("" if a=="0" else " + mfcc 52 stats, fixed 13x32 table")
        lab.evaluate(f"{name} mfcc {a}",g,size_note=note,normalise=False,save=save,**(dict(match=either(g)) if o else {}))

if __name__=="__main__":
    torch.set_num_threads(1); torch.manual_seed(0); smoke=sys.argv[-1]=="smoke"
    if sys.argv[1]=="sweep":
        w,_,sd=torch.load(f"data/lab/{sys.argv[2]}.pt",weights_only=False); m=Student(w); m.load_state_dict(sd); m.eval()
        score(f"fusion-1 {sys.argv[2]}",m,stats(raw(m)),sys.argv[3].split(","),not smoke)
    else:
        name,w,mins,a,rel=sys.argv[2],int(sys.argv[3]),*map(float,sys.argv[4:7]); m=Student(w); C=Copy(); st0=stats(raw(m.eval())); m.train()
        mm,ms=map(torch.from_numpy,(st0[2],st0[3])); D=torch.from_numpy(DCT); r=np.random.default_rng(7); step=[0]
        z=lambda v: F.normalize((v-v.mean(0))/(v.std(0)+1e-5),dim=-1)
        def loss():
            x,y=C(); e=m(x); l=1-F.cosine_similarity(e,y,-1).mean()
            if rel:
                # the joined similarity of any two steps should equal the example network's: the net supplies what MFCC lacks
                c=(x@D).unfold(1,4,4).mean(-1); i=torch.arange(16)*2+SLICE//4; q=torch.cat([c[:,i],c[:,i+1]],-1)
                j=torch.from_numpy(r.choice(e.shape[0]*16,512,replace=False)); E,Y=z(e.flatten(0,1))[j],z(y.flatten(0,1))[j]; M=F.normalize((q.flatten(0,1)[j]-mm)/ms,dim=-1)
                g=(((1-a)*E@E.T+(a*M@M.T-Y@Y.T).detach()).fill_diagonal_(0)**2).mean(); l=l+rel*g; step[0]+=1
                if step[0]%200==0: print(f"  relation error {float(g):.4f}",flush=True)
            return l
        fit(m,mins,loss); st=stats(raw(m)); torch.save(dict(w=w,state=m.state_dict(),stats=st,a=a),lab.L/f"{name}.pt")
        score(name,m,st,sys.argv[7].split(","),not smoke)
