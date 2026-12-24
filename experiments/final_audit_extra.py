"""audit: how uncertain the score is, paired between models, and what the few shared phrases change.
python experiments/final_audit_extra.py MODEL...   (needs data/lab/final-audit-MODEL.pkl)"""
import sys,pickle; sys.path.insert(0,"experiments")
import numpy as np,lab
from collections import Counter
norm=lambda s:str(s).replace("x","h")
Z=[np.load(lab.D/f"speech/families/{h}.npz") for h in range(4)]; tr=set(); va={}
for z in Z:
    for f,k,s in zip(*z["ids"][:,:2].T.tolist(),z["sounds"]):
        if f%11: tr.add(norm(s))
        elif k==0: va[f]=norm(s)
S=[("real","noisy"),("real","other"),("family","noisy"),("real","near"),("family","near")]; W=np.array([1,1,1,.5,.5])/4
M={}
for w in sys.argv[1:]:
    z=pickle.load(open(lab.L/f"final-audit-{w}.pkl","rb")); T=z["trials"]; K=round(z["n"]/z["hz"]/3600*.5); A=np.zeros((3,len(T),5,2))
    for i,t in enumerate(T):
        th=t["peaks"][K,1]
        for c,(k,s) in enumerate(S):
            if t["kind"]==k:
                m=t["tests"][s]>=th; m=~m if s=="near" else m
                A[:,i,c,0]=m.sum(0); A[:,i,c,1]=len(m)
    M[w]=A
P=[t["phrase"] for t in T]; kind=np.array([t["kind"] for t in T]); G={p:np.array([i for i,q in enumerate(P) if q==p]) for p in dict.fromkeys(P)}
R=[p for p in G if kind[G[p][0]]=="real"]; fam=np.flatnonzero(kind=="family"); real=np.flatnonzero(kind=="real")
def sc(A,i): q=A[:,i].sum(1); return (100*q[...,0]/q[...,1])@W   # one per mode
al=np.arange(len(P)); r=np.random.default_rng(0)
single=[np.r_[r.choice(real,len(real)),r.choice(fam,len(fam))] for _ in range(1000)]
clus=[np.r_[np.concatenate([G[R[j]] for j in r.integers(len(R),size=len(R))]),r.choice(fam,len(fam))] for _ in range(1000)]
mean=lambda A,i: sc(A,i)[:2].mean()
B={w:(np.array([mean(A,i) for i in single]),np.array([mean(A,i) for i in clus])) for w,A in M.items()}
for w,A in M.items():
    print(f"{w}: quiet, speech, speech at phrase level {sc(A,al).round(1)} mean of two {mean(A,al):.1f}; standard error by speakers {B[w][0].std():.1f}, by the 6 real phrases {B[w][1].std():.1f}")
    for p in R: q=A[:2,G[p]].sum((0,1)); print("   ",p,"noisy",round(100*q[0,0]/q[0,1]),"other",round(100*q[1,0]/q[1,1]),"near",round(100*q[3,0]/q[3,1]))
    seen=np.array([i for i in fam if va[P[i]] in tr],int); keep=np.setdiff1d(al,seen); print("   phrases also in training:",len(seen),"score without them",round(mean(A,keep),1))
w=list(M)
for i in range(len(w)):
    for j in range(i): print(f"{w[i]} minus {w[j]}: {mean(M[w[i]],al)-mean(M[w[j]],al):+.1f} paired error by speakers {(B[w[i]][0]-B[w[j]][0]).std():.1f} by phrases {(B[w[i]][1]-B[w[j]][1]).std():.1f}")
