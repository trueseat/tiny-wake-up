"""tts-2: confusables made on the fly by cutting and joining clips, with equally spliced positives.
python experiments/lab_tts_2.py NAME MINUTES PARTS START.pt [nosave]     PARTS: mix | mix+splice | mix+splice+hinge
mix: 40 families a batch, 3 clips of the phrase and 1 of each near variant, instead of 20 families x 4 variants x 4 clips.
Control: recipe.py tts-1-control 16 15 0 1 .15 data/lab/r-copy.pt"""
import sys,time; sys.path.insert(0,"experiments")
import numpy as np,torch
from torch.nn import functional as F
import lab
from metric import Batches,aligned,fit,runner
from student import Student,nparam
L0,DB=lab.T_LEAD,.1        # phrase start; one dB in log-mel units (log10 power)
MAXN=lab.T_FRAMES-L0

def cut(x,n,c):
    """Quietest frame within 6 frames of fraction c of the phrase, counted from the phrase start"""
    e=x.mean(1); q=int(round(c*n)); lo,hi=max(2,q-6),min(n-2,q+7); return lo+int(e[L0+lo:L0+hi].argmin())
def join(a,ca,b,cb,mb,ma=0):
    """a up to phrase frame ca, then b from phrase frame cb; ma and mb are the phrase frames of a and b used to compare loudness"""
    i,j=L0+ca,L0+cb; gap=a[L0+ma:i].mean()-b[j:L0+mb].mean(); b=b+(gap-np.clip(gap,-3*DB,3*DB))
    y=np.concatenate([a[:i],b[np.minimum(np.arange(240-i)+j,239)]])  # the last frame repeats if b runs out
    for d,w in((-1,.25),(0,.5),(1,.75)): y[i+d]=a[min(i+d,239)]*(1-w)+b[min(j+d,239)]*w
    return y
def foreign_ok(x,lo,hi):
    """Foreign part long enough and not silence"""
    e=x.mean(1); return hi-lo>=20 and e[L0+lo:L0+hi].mean()>e.max()-25*DB

class Mix(Batches):
    def __init__(s,families=40,clips=3,splice=False,seed=0):
        super().__init__(families,4,seed); s.clips,s.splice=clips,splice; s.tried=s.kept=0
        s.sounds=[np.load(lab.D/f"speech/families/{h}.npz")["sounds"] for h in range(4)]
    def get(s,h,j,noisy): return s.S[h]["x"][j,s.r.integers(1,3) if noisy else 0].astype("f4"),int(s.S[h]["frames"][j])
    def negative(s,i,others):
        """The phrase with its head or tail taken from another family (1 in 4: from real speech)"""
        r=s.r; h,g=s.at[i]
        while True:
            s.tried+=1; ja=r.choice(g[0]); noisy=r.random()<2/3; a,n=s.get(h,ja,noisy); c=r.uniform(.3,.7); ca=cut(a,n,c); tail=r.random()<.5
            if r.random()<.25:
                z=s.bg[("pl","en")[r.integers(2)]][int(noisy)]; o=r.integers(len(z)-240); b=z[o:o+240].astype("f4"); m=n; cb=cut(b,m,c)
            else:
                h2,g2=s.at[r.choice(others)]; jb=r.choice(g2[r.integers(4)]); b,m=s.get(h2,jb,noisy); cb=cut(b,m,c)
                # a foreign head or tail with the same sounds would make the phrase itself again
                p,q=[[t for t in s.sounds[k][l] if t.isalpha()] for k,l in((h,ja),(h2,jb))]
                if (p[-2:]==q[-2:]) if tail else (p[:2]==q[:2]): continue
            if tail:
                if not foreign_ok(b,cb,m): continue
                y,k=join(a,ca,b,cb,m),ca+m-cb
            else:
                if not foreign_ok(b,0,cb): continue
                y,k=join(b,cb,a,ca,n),cb+n-ca
            if k>=30: s.kept+=1; return y,min(k,MAXN)
    def positive(s,i):
        """The phrase from two voices, joined near the middle with the same smoothing"""
        r=s.r; h,g=s.at[i]; noisy=r.random()<2/3; c=r.uniform(.4,.6); (a,n),(b,m)=[s.get(h,j,noisy) for j in r.choice(g[0],2,replace=False)]
        ca,cb=cut(a,n,c),cut(b,m,c); return join(a,ca,b,cb,m),min(ca+m-cb,MAXN)
    def __call__(s):
        """x, frames, label (one per distinct phrase), family"""
        X,n,y,f=[],[],[],[]; I=s.r.choice(len(s.at),s.f,replace=False); u=1000
        def add(q,l,k): X.append(q[0]); n.append(q[1]); y.append(l); f.append(k)
        for k,i in enumerate(I):
            h,g=s.at[i]
            for j in s.r.choice(g[0],s.clips,replace=False): add(s.get(h,j,s.r.random()<2/3),k,k)
            for v in(1,2,3): add(s.get(h,s.r.choice(g[v]),s.r.random()<2/3),u,k); u+=1
            if s.splice:
                add(s.positive(i),k,k); o=np.delete(I,k)
                for _ in range(2): add(s.negative(i,o),u,k); u+=1
        return torch.from_numpy(np.stack(X)),torch.tensor(n),torch.tensor(y),torch.tensor(f)

def losses(z,y,f,extra,t,margin=.2):
    """supcon over anchors that have a positive, and the hinge: furthest positive against nearest confusable of the family"""
    a=z.flatten(1)/z.shape[1]**.5; b=extra.flatten(1)/z.shape[1]**.5; k=y<1000; q=a[k]; s=q@torch.cat([a,b]).T; me=torch.arange(len(a))[k]
    eye=me[:,None]==torch.arange(s.shape[1])[None]; pos=(y[k][:,None]==torch.cat([y,-torch.ones(len(b),dtype=y.dtype)])[None])&~eye
    l=(s/t).masked_fill(eye,-1e9); sup=-((l-l.logsumexp(1,keepdim=True))*pos).sum(1).div(pos.sum(1)).mean()
    near=(f[k][:,None]==f[None])&(y[None]>=1000); c=s[:,:len(a)]
    return sup,F.relu(margin+c.masked_fill(~near,-9).amax(1)-c.masked_fill(~pos[:,:len(a)],9).amin(1)).mean()
def build(path):
    w,d,q=torch.load(path); m=Student(w,d); m.load_state_dict(q); m.eval(); return runner(m)

if __name__=="__main__":
    torch.set_num_threads(1); torch.manual_seed(0)
    name,mins,parts,start=sys.argv[1],float(sys.argv[2]),sys.argv[3].split("+"),sys.argv[4]; save="nosave" not in sys.argv
    w,d,q=torch.load(start); m=Student(w,d); m.load_state_dict(q); B=Mix(splice="splice" in parts); t0=time.time(); steps=0; seen=np.zeros(2); made=0.
    def loss():
        global steps,seen,made
        t=time.time(); x,n,y,f=B(); s=B.speech(); made+=time.time()-t; e=m(torch.cat([x,s])); k=len(x)
        l,h=losses(aligned(e[:k],n),y,f,aligned(e[k:],torch.randint(50,120,(len(s),))),.15)
        steps+=1; seen=seen*.98+.02*np.array([l.item(),h.item()])
        if steps%1000==0: print("supcon, hinge",np.round(seen,3),flush=True)
        return l+.5*min(1,(time.time()-t0)/60/mins*5)*h if "hinge" in parts else l
    fit(m,mins,loss); print(steps,"steps,",round(made),"s making batches; splices kept",B.kept,"of",B.tried,flush=True); p=lab.L/f"{name}.pt"; torch.save((w,d,m.state_dict()),p)
    lab.evaluate(name,build(p),size_note=f"{nparam(m)} parameters",save=save)
