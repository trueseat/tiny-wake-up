"""hash-1: computed 2-D DCT features and one matrix found in closed form (LDA across voices). No gradient training.
python experiments/lab_hash_1.py fit|eval|smoke        build(path) returns the callable for lab.evaluate"""
import sys,time; sys.path.insert(0,"experiments")
import numpy as np,lab
from scipy.fft import dct
from scipy.linalg import eigh
from scipy.signal import lfilter
from tinywake.match import unit
SEE,NC,NT=31,13,5; HOP=4
FD=dct(np.eye(32),axis=0,norm="ortho")[:NC].T.astype("f4")                       # 32 bands -> 13 cepstra
TD=(dct(np.eye(SEE),axis=0,norm="ortho")[:NT]*np.sin(np.pi*(np.arange(SEE)+.5)/SEE)**2).T.astype("f4")  # 31 frames -> 5
def iir(x,a):  # causal running mean over axis -2, started at the first frame
    return lfilter([a],[1,a-1],x,axis=-2,zi=(1-a)*x[...,:1,:])[0]
def feats(x,pcen=False,hop=HOP):
    """(...,T,32) mel -> (...,steps,65)"""
    x=np.asarray(x,"f4")
    if pcen: E=10.**(x.astype("f8")-2); x=((E/(1e-6+iir(E,.025))**.98+2)**.5-2**.5).astype("f4")
    c=x@FD; c=(c-iir(c.astype("f8"),1-np.exp(-1/300))).astype("f4")
    v=np.lib.stride_tricks.sliding_window_view(c,SEE,axis=-2)[...,::hop,:,:]     # (...,steps,13,31)
    return (v@TD).reshape(*v.shape[:-2],NC*NT)

def paths(R,C,n):
    """R (r,d) reference, C (k,T,d) clips with n steps each -> for each clip the step matching each reference step"""
    k,T=C.shape[:2]; r=len(R); c=np.sqrt(((R[None,:,None]-C[:,None])**2).sum(-1)); D=np.full((r+1,T+1,k),np.inf); D[0,0]=0; G=np.zeros((r,T,k),"i1")
    c=c.transpose(1,2,0)
    for i in range(r):
        for j in range(T):
            o=np.stack([D[i,j],D[i,j+1],D[i+1,j]]); g=o.argmin(0); G[i,j]=g; D[i+1,j+1]=c[i,j]+o.min(0)
    out=np.zeros((k,r),int); cost=np.zeros((k,r))
    for q in range(k):
        i,j=r-1,n[q]-1; hit=[[] for _ in range(r)]
        while i>=0 and j>=0:
            hit[i].append(j); g=G[i,j,q]; i,j=(i-1,j-1) if g==0 else (i-1,j) if g==1 else (i,j-1)
        for i in range(r): out[q,i]=hit[i][len(hit[i])//2]; cost[q,i]=c[i,out[q,i],q]
    return out,cost
def zclip(a): return (a-a.mean(0))/(a.std(0)+1e-3)

def scatter(pcen,W=None,families=None,sb2=False):
    """One pass over the training clips. W None: align on cepstra 1-12, otherwise in the projected space."""
    P=NC*NT; Sw=np.zeros((P,P)); N=dof=0; M=[]; S2=np.zeros((P,P)); n2=0; t0=time.time()
    static=[c*NT for c in range(1,NC)]; sp=(lambda a: zclip(a[:,static])) if W is None else (lambda a: a@W)
    for q in lab.training_clips():
        fam=q["family"][q["rows"]]; var=q["variant"][q["rows"]]
        for f in np.unique(fam)[:families]:
            mean={}
            for v in range(4):
                rows=q["rows"][(fam==f)&(var==v)]
                if len(rows)<4: continue
                F=feats(q["x"][rows],pcen); n=q["frames"][rows]   # (k,3,steps,65)
                a=int(np.ceil((lab.T_LEAD+10-SEE)/HOP))+2; b=np.minimum((lab.T_LEAD+n+5-SEE)//HOP+1-2,F.shape[2]); L=b-a
                ref=int(np.argsort(n)[len(n)//2]); Z=[sp(F[i,0,a:b[i]]) for i in range(len(rows))]
                C=np.zeros((len(rows),L.max(),Z[0].shape[1])); 
                for i,z in enumerate(Z): C[i,:len(z)]=z
                p,_=paths(Z[ref],C,L); p[ref]=np.arange(L[ref])
                X=F[np.arange(len(rows))[:,None],:,a+p].transpose(1,0,2,3).reshape(L[ref],-1,P).astype("f8")  # (ref step, clip*version, 65)
                m=X.mean(1); X-=m[:,None]; X=X.reshape(-1,P); Sw+=X.T@X; N+=len(X); M.append(m); mean[v]=m
            if sb2 and 0 in mean and 1 in mean:
                A,B=mean[0],mean[1]; p,c=paths(A@W,(B@W)[None],[len(B)]); top=np.argsort(-c[0])[:max(1,len(A)//5)]; d=A[top]-B[p[0][top]]; S2+=d.T@d; n2+=len(d)
    M=np.concatenate(M); print(f"pass: {N} steps, {len(M)} classes, {time.time()-t0:.0f} s",flush=True)
    return Sw/N,np.cov(M.T),S2/max(n2,1)
def ridge(Sw,literal=False):
    """5% ridge in each feature's own scale. The recipe's 0.05*tr(Sw)/65*I is literal=True: loudness (c0) makes up most
    of the trace, so that ridge is larger than the whole variance of most of the 65 features."""
    return Sw+.05*(np.trace(Sw)/len(Sw)*np.eye(len(Sw)) if literal else np.diag(np.diag(Sw)))
def solve(Sw,Sb,k=24,literal=False):
    l,V=eigh(Sb,ridge(Sw,literal)); V=V[:,::-1][:,:k]; V=V/np.sqrt(np.einsum("ij,ik,kj->j",V,Sw,V))
    print("eigenvalues",np.round(l[::-1][:k],2).tolist(),flush=True); return V
def speech_mean(pcen,n=400000):
    s=[feats(z[len(z)//3:len(z)//3+n],pcen).mean(0) for l in lab.background().values() for z in l]; return np.mean(s,0)
def fit(pcen,tag,families=None):
    s=scatter(pcen,None,families); W=solve(*s[:2]); s=scatter(pcen,W,families,sb2=not pcen); mu=speech_mean(pcen,400000 if families is None else 20000)
    out={tag:solve(*s[:2])}
    if not pcen:
        r=np.linalg.inv(ridge(s[0])); print("strength Sb",np.trace(r@s[1]).round(1),"Sb2",np.trace(r@s[2]).round(1)); out[tag+"-sb2"]=solve(s[0],s[1]+s[2]); out[tag+"-literal"]=solve(*s[:2],literal=True)
        print("Sw diagonal, cepstrum by time order\n",np.diag(s[0]).reshape(NC,NT).round(3))
    pre="smoke-" if families else ""
    for k,V in out.items(): np.savez(lab.L/f"hash-1-{pre}{k}.npz",W=V,b=-V.T@mu,pcen=pcen,Sw=s[0],Sb=s[1],Sb2=s[2],mu=mu)
def quantise(W,bits): s=np.abs(W).max(0)/(2**(bits-1)-1); return np.round(W/s)*s
def build(path,outputs=None,hop=HOP,bits=None):
    z=np.load(path); W=z["W"][:,:outputs]
    if bits: W=quantise(W,bits)
    b=-W.T@z["mu"]; pc=bool(z["pcen"])
    if bits: b=quantise(b[:,None],8)[:,0]
    W,b=W.astype("f4"),b.astype("f4")
    return lambda x: np.zeros((0,W.shape[1]),"f4") if len(x)<SEE else unit(feats(x,pc,hop)@W+b)
def raw(x): return feats(x)
def run():
    E=lambda n,m,note,**k: lab.evaluate("hash-1 "+n,m,see=SEE,size_note=note,**{"hop":4,"normalise":False,**k}); f=lambda t: lab.L/f"hash-1-{t}.npz"
    E("unprojected 65",raw,"0 parameters + 130 table values",normalise=True)
    r={("log",24):E("lda24",build(f("log")),"1584 parameters"),("log",16):E("lda16",build(f("log"),16),"1056 parameters")}
    E("lda24 hop 8",build(f("log"),hop=8),"1584 parameters",hop=8)
    r["pcen",24]=E("lda24 pcen",build(f("pcen")),"1584 parameters"); r["log-sb2",24]=E("lda24 sb2",build(f("log-sb2")),"1584 parameters")
    r["log-literal",24]=E("lda24 recipe ridge",build(f("log-literal")),"1584 parameters")
    t,k=min(r,key=lambda q:r[q]["score"]); E(f"best ({t} {k}) at 4 bits",build(f(t),k,bits=4),f"{66*k} parameters, 4-bit matrix, 8-bit offsets, {k} scales")
if __name__=="__main__":
    if sys.argv[1]=="smoke":
        fit(False,"log",2); fit(True,"pcen",2); x=np.load(lab.L/"val-neg.npy",mmap_mode="r")[:3000]
        for t in("log","log-sb2","pcen"): print(t,build(lab.L/f"hash-1-smoke-{t}.npz")(x).shape,build(lab.L/f"hash-1-smoke-{t}.npz",16,8,4)(x).std())
        a=feats(x); b=feats(x[:1500]); print("causal",np.abs(a[:len(b)]-b).max())
    if "fit" in sys.argv: fit(False,"log"); fit(True,"pcen")
    if "eval" in sys.argv: run()
