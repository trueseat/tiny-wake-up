"""quant-1: ship the copy network with 8-bit or 4-bit weights and 8-bit signals.
python experiments/lab_quant_1.py ptq                      rounding only, no training (several settings)
python experiments/lab_quant_1.py qat NAME MINUTES SAVE    r-copy fine-tuned with 4-bit weights
python experiments/lab_quant_1.py float NAME MINUTES SAVE  control: same fine-tuning, nothing rounded
python experiments/lab_quant_1.py wide NAME MINUTES SAVE   width 24 from scratch, 4-bit weights for the last 40 %
What is evaluated is read back from the packed file (data/lab/NAME.bin), whose length is the shipped size.
File: per layer the weights, one int16 multiplier per output channel (weight step, batch norm gain and signal
steps folded together), one int16 offset per channel (not for depthwise), two int8 exponents. The mean and
spread that lab.evaluate would otherwise compute for the 32 outputs are folded into the last layer.
The integer arithmetic is emulated with float32, which holds every accumulator exactly."""
import sys,time,copy; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from torch import nn
from torch.nn import functional as F
from student import Student,nparam
from metric import runner
from tinywake.match import unit

ste=lambda x: x+(x.round()-x).detach()
def quant(x,s,lo,hi): return ste((x/s).clamp(lo,hi))*s
QM=lambda b: 2**(b-1)-1
LAYERS=[("c",4,2)]+[t for k,st in((5,1),(5,1),(3,2),(5,1),(3,2),(4,1)) for t in(("d",k,st),("p",1,1))]
SKIP={2,4,8}                            # pointwise layers followed by a residual add
def bits(first=4,pw=4,dw=8): return [dict(c=first,d=dw,p=pw)[t] for t,_,_ in LAYERS]

class Q(nn.Module):
    """A Student plus a learned step for every weight channel and every signal (stored as logarithms)."""
    def __init__(s,m,b):
        super().__init__(); s.m,s.b,s.on=m,b,False; n=m.net
        s.convs=[n[0]]+[c for i in range(3,8) for c in(n[i].f[0],n[i].f[1])]+[n[8][0],n[8][1]]
        s.bn={0:n[1],**{2*j+2:n[3+j].f[2] for j in range(5)}}
        s.lw=nn.ParameterList(nn.Parameter(torch.zeros(len(c.weight),1,1)) for c in s.convs)
        s.la=nn.Parameter(torch.zeros(len(s.convs))); s.register_buffer("inp",torch.tensor([1.,0.]))
    def forward(s,x,tap=None):
        on=s.on; x=x.transpose(1,2)
        if on: x=((x-s.inp[1])/s.inp[0]).round().clamp(-128,127)*s.inp[0]+s.inp[1]
        skip=None
        for i,(c,(t,k,st)) in enumerate(zip(s.convs,LAYERS)):
            if t=="d": skip=x
            w=quant(c.weight,s.lw[i].exp(),-QM(s.b[i]),QM(s.b[i])) if on else c.weight
            x=F.conv1d(x,w,c.bias,stride=st,groups=c.groups)
            if i in s.bn: x=s.bn[i](x).relu()
            lo,hi=(0,255) if i in s.bn else (-127,127); a=s.la[i].exp()
            if on and i in s.bn or on and t=="d": x=quant(x,a,lo,hi)
            if i in SKIP:
                o=(LAYERS[i-1][1]-1)//2; z=skip[...,o:o+x.shape[-1]]
                x=quant(x+quant(z,a,lo,hi),a,lo,hi) if on else x+z
            if tap is not None: tap[i].append(x.detach().abs().flatten()[::7])
        return x.transpose(1,2)
    @torch.no_grad()
    def calibrate(s,C,batches=8):
        was=s.training; s.eval(); s.on=False; tap=[[] for _ in s.convs]; X=[C()[0] for _ in range(batches)]
        for x in X: s(x,tap)
        v=np.sort(torch.cat(X).numpy().ravel()[::11]); lo,hi=v[int(len(v)*1e-4)],v[int(len(v)*(1-1e-4))]
        s.inp[:]=torch.tensor([(hi-lo)/255,(hi+lo)/2+(hi-lo)/510])
        for i,t in enumerate(tap):
            t=np.sort(torch.cat(t).numpy()); s.la.data[i]=float(np.log(t[int(len(t)*.999)]/(255 if i in s.bn else 127)+1e-9))
        for i,c in enumerate(s.convs):      # step with the least squared error, per channel
            w,q=c.weight,QM(s.b[i]); top=w.abs().amax((1,2),keepdim=True).clamp(min=1e-6); best=torch.full_like(top,1e9); arg=top/q
            for f in np.linspace(.3,1,71):
                a=top*float(f)/q; e=(quant(w,a,-q,q)-w).pow(2).sum((1,2),keepdim=True); k=e<best; best=torch.where(k,e,best); arg=torch.where(k,a,arg)
            s.lw[i].data=arg.log()
        s.on=True; s.train(was); return s
    @torch.no_grad()
    def renorm(s,C,batches=40):
        """re-measure the batch norm statistics with the rounded weights"""
        for b in s.bn.values(): b.reset_running_stats(); b.momentum=None; b.train()
        for _ in range(batches): s(C()[0])
        s.eval(); return s

def fixed(v,n=15):
    """int16 values sharing one exponent: v ~ q*2^-e"""
    e=int(np.clip(np.floor(np.log2((2**n-1)/max(np.abs(v).max(),1e-12))),-127,127)); return np.round(v*2.**e).astype("<i2"),e
@torch.no_grad()
def pack(q,C,path):
    q.eval(); y=torch.cat([q(C()[0]).flatten(0,1) for _ in range(20)]).numpy().astype("f8"); mu,sd=y.mean(0),y.std(0)+1e-6; so=4.5/127
    out=[np.array([len(q.convs[0].weight)],"u1").tobytes(),np.array(q.b,"u1").tobytes(),q.inp.numpy().astype("<f4").tobytes()]
    si,z=float(q.inp[0]),float(q.inp[1]); n=lambda t: t.detach().numpy().astype("f8")
    for i,(c,(t,k,st)) in enumerate(zip(q.convs,LAYERS)):
        sw=n(q.lw[i].exp()); m=QM(q.b[i]); w=np.round(np.clip(n(c.weight)/sw,-m,m)); sw=sw[:,0,0]; a=float(q.la[i].exp())
        if t=="d": M=sw*si/a; b=None; skip_s=si; si=a
        else:
            if i in q.bn:
                B=q.bn[i]; g=n(B.weight)/np.sqrt(n(B.running_var)+B.eps); b=n(B.bias)-n(B.running_mean)*g; b=b+g*z*w.sum((1,2))*sw; M=sw*si*g/a; b=b/a
            else: M=sw*si/sd/so; b=(n(c.bias)-mu)/sd/so
            si=a; z=0.
        v=w.astype("i1").ravel()
        if q.b[i]==4: v=(np.pad(v,(0,len(v)%2)).reshape(-1,2)&15).astype("u1"); v=v[:,0]|(v[:,1]<<4)
        out.append(v.tobytes()); r,e=fixed(M); out+=[np.int8(e).tobytes(),r.tobytes()]
        if b is not None: r,e=fixed(b); out+=[np.int8(e).tobytes(),r.tobytes()]
        if i in SKIP: r,e=fixed(np.array([skip_s/a])); out+=[np.int8(e).tobytes(),r.tobytes()]
    open(path,"wb").write(b"".join(out)); return len(b"".join(out))

class Packed(nn.Module):
    def __init__(s,path):
        super().__init__(); d=open(path,"rb").read(); at=0; s.L=[]
        def take(n,t): nonlocal at; v=np.frombuffer(d,t,n,at); at+=v.nbytes; return v
        w=int(take(1,"u1")[0]); b=take(len(LAYERS),"u1"); s.si,s.z=map(float,take(2,"<f4")); T=lambda v: torch.from_numpy(np.asarray(v,"f4").copy())
        def num(n): e=int(take(1,"i1")[0]); return T(take(n,"<i2")*2.**-e)[:,None]
        for i,(t,k,st) in enumerate(LAYERS):
            o=32 if i==len(LAYERS)-1 else w; shape=(o,{"c":32,"d":1,"p":w}[t],k); n=int(np.prod(shape))
            if b[i]==4: v=take((n+1)//2,"u1"); v=np.stack([v&15,v>>4],1).ravel()[:n].astype("i1"); v=np.where(v>7,v-16,v)
            else: v=take(n,"i1")
            s.L.append((t,k,st,T(v.reshape(shape)),num(o),None if t=="d" else num(o),num(1) if i in SKIP else None))
        assert at==len(d)
    def forward(s,x):
        x=((x.transpose(1,2)-s.z)/s.si).round().clamp(-128,127)
        for i,(t,k,st,w,M,b,sk) in enumerate(s.L):
            if t=="d": skip,o=x,(k-1)//2
            x=F.conv1d(x,w,stride=st,groups=len(w) if t=="d" else 1)*M; last=i==len(s.L)-1
            x=(x if b is None else x+b).round().clamp(*((-127,127) if t=="d" or last else (0,255)))
            if sk is not None: x=(x+(skip[...,o:o+x.shape[-1]]*sk).round().clamp(0,255)).clamp(0,255)
        return x.transpose(1,2)
def build(path):
    """data/lab/*.bin -> callable for lab.evaluate (see 76, hop 8)"""
    return runner(Packed(path))

class _Json:
    """lab.evaluate resamples with a fixed seed, so its resampled scores can be compared pair by pair"""
    def dumps(s,r):
        global BOOT
        import json; f=sys._getframe(1).f_locals
        if "boot" in f: BOOT=np.array(f["boot"])
        return json.dumps(r)
REF=lab.L/"quant-1-boot-float.npy"
def score(name,f,note,save=True,**k):
    import json; lab.json=_Json(); r=lab.evaluate(name,f,size_note=note,save=save,**k)
    if name=="quant-1 float": np.save(REF,BOOT)
    if REF.exists(): d=BOOT-np.load(REF); print("   against float r-copy, same people and families: difference in score",round(r["score"]-FLOAT_SCORE,1),"se",round(float(d.std()),1),flush=True)
    return r
FLOAT_SCORE=48.3
def rcopy(): m=Student(16); m.load_state_dict(torch.load(lab.L/"r-copy.pt")[2]); return m.eval()
def ship(name,q,C,note="",save=True,**k):
    p=lab.L/f"{name}.bin"; n=pack(q,C,p)
    with torch.no_grad(): x=C()[0]; a=q(x).flatten(0,1); b=Packed(p)(x).flatten(0,1); z=lambda v:(v-v.mean(0))/v.std(0); print("   packed against training form, cosine",round(float(F.cosine_similarity(z(a),z(b),-1).mean()),4))
    return score(name,build(p),f"{n} bytes in all, {nparam(q.m)} parameters{note}",save,**k)

def train(q,mins,C,lr,switch=0.,own=None):
    s=[p for p in q.lw]+[q.la]; o=torch.optim.AdamW([dict(params=q.m.parameters(),weight_decay=1e-4 if own else 1e-3),dict(params=s,weight_decay=0.)],lr)
    t0=time.time(); i=0; a=None; frozen=False; q.train(); late=switch>0
    while (p:=(time.time()-t0)/60/mins)<1:
        if late and p>=switch: q.calibrate(C); late=False; print("rounding on at step",i,flush=True)
        if p>.75 and not frozen: [b.eval() for b in q.bn.values()]; frozen=True
        for g in o.param_groups: g["lr"]=lr*min(1,p*20+.05)*(np.cos(np.pi*p)/2+.5)
        x,y=C(); e=q(x); l=1-F.cosine_similarity(e,y,-1).mean(); a=float(l) if a is None else a*.98+float(l)*.02
        if own is not None:
            with torch.no_grad(): t=own(x)
            l=l+1-F.cosine_similarity(e,t,-1).mean()
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(q.parameters(),5.); o.step(); i+=1
        if i%500==0: print(f"{(time.time()-t0)/60:.1f} min step {i} copy loss {a:.3f}",flush=True)
    print("steps",i,"copy loss",round(a,3)); q.eval()

if __name__=="__main__":
    from recipe import Copy
    torch.set_num_threads(1); torch.manual_seed(0); mode=sys.argv[1]; C=Copy(seed=2)
    if mode=="ptq":
        save=len(sys.argv)<3
        score("quant-1 float",runner(rcopy()),"4464 parameters, 17856 bytes + 256 mean/spread",save)
        for name,b,rn in(("w8",bits(8,8),0),("w4",bits(4,4),0),("w4-renorm",bits(4,4),1),("w4-first8",bits(8,4),0)):
            q=Q(rcopy(),b).calibrate(C)
            if rn: q.renorm(C)
            ship("quant-1-"+name,q,C,", no training",save)
            if name=="w8":  # ship the mean and spread too: nothing measured on validation sound
                f=build(lab.L/"quant-1-w8.bin"); score("quant-1-w8 own mean/spread",lambda x: unit(f(x)),"same file",save,normalise=False)
            if not save: break
    else:
        name,mins,save=sys.argv[2],float(sys.argv[3]),sys.argv[4]=="1"; m=Student(24) if mode=="wide" else rcopy(); q=Q(m,bits())
        if mode=="qat": q.calibrate(C)
        if mode=="wide": train(q,mins,C,3e-3,switch=.6)
        else: train(q,mins,C,3e-4,own=rcopy())
        torch.save((mode,len(m.net[0].weight),q.state_dict()),lab.L/f"{name}.pt")
        if mode=="float": score(name,runner(m),"4464 parameters, float",save)
        else: ship(name,q,C,save=save)
