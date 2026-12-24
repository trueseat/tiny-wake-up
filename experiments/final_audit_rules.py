"""audit: threshold rules on the distances kept by final_audit.py.  python experiments/final_audit_rules.py MODEL..."""
import sys,pickle; sys.path.insert(0,"experiments")
import numpy as np,lab
RATE=.5
def go(w):
    z=pickle.load(open(lab.L/f"final-audit-{w}.pkl","rb")); T=z["trials"]; hz,n=z["hz"],z["n"]; H=n/hz/3600; P=len(T); real=np.array([t["kind"]=="real" for t in T])
    print(f"\n===== {w}: {P} phrases, {H:.2f} h",flush=True)
    # halves of the speech: the file order is random inside each language; first half of the array Polish, second English
    q=n//4; half=lambda j:((j//q)%2); lang=lambda j:j>=n//2; full=lambda j:j>=0
    parts={"all":(full,H),"A":(lambda j:half(j)==0,H/2),"B":(lambda j:half(j)==1,H/2),"pl":(lambda j:~lang(j),H/2),"en":(lang,H/2)}
    PK={k:([t["peaks"][m(t["peaks"][:,0]),1] for t in T],h) for k,(m,h) in parts.items()}
    fa=lambda th,k:np.array([(p<x).sum() for p,x in zip(PK[k][0],th)])/PK[k][1]     # false triggers per hour, each phrase
    lim=lambda k,r=RATE:np.array([p[int(round(PK[k][1]*r))] for p in PK[k][0]])      # as lab: the first peak that must not fire
    print("largest kept peak, min over phrases",round(min(t["peaks"][-1,1] for t in T),3))
    S=[("real","clean"),("real","noisy"),("real","other"),("family","clean"),("family","noisy"),("real","near"),("family","near")]
    def parts_of(th,mode,idx):
        r={}
        for k,s in S:
            x=[(T[i]["tests"][s][:,mode]>=th[i]) for i in idx if T[i]["kind"]==k]; x=np.concatenate(x).mean()*100; r[k+"_"+s]=100-x if s=="near" else x
        return r
    sc=lambda r:(r["real_noisy"]+r["real_other"]+r["family_noisy"]+(r["real_near"]+r["family_near"])/2)/4
    def show(name,th,k="all",modes=(0,1)):
        idx=range(P); f=fa(th,k); a,b=parts_of(th,0,idx),parts_of(th,1,idx); B=np.random.default_rng(0); bs=[np.mean([sc(parts_of(th,m,i)) for m in(0,1)]) for i in(B.integers(P,size=P) for _ in range(60))]
        print(f"{name:44s} FA/h mean {f.mean():5.2f} (real {f[real].mean():.2f} fam {f[~real].mean():.2f}) median {np.median(f):.2f} p90 {np.percentile(f,90):.1f} max {f.max():.1f} | none {100*(f==0).mean():.0f}% >1/h {100*(f>1).mean():.0f}% >2/h {100*(f>2).mean():.0f}% | score quiet {sc(a):.1f} speech {sc(b):.1f} mean {(sc(a)+sc(b))/2:.1f}+-{np.std(bs):.1f} | "+" ".join(f"{x}_{y[:5]} {a[x+'_'+y]:.0f}/{b[x+'_'+y]:.0f}" for x,y in S),flush=True)
    show("ideal per phrase, same 6 h (lab)",lim("all"))
    c=parts_of(lim("all"),2,range(P)); print("   earlier speech at the level of the phrase: score",round(sc(c),1),{k:round(v,1) for k,v in c.items()})
    # normalisation from training speech, ideal threshold
    r={}
    for k,s in S: x=np.concatenate([t["train_norm"][s] for t in T if t["kind"]==k]).mean()*100; r[k+"_"+s]=100-x if s=="near" else x
    print("   mean/std from training speech instead of the validation 6 h: score",round(sc(r),1))
    # rules with something to fit: fitted on half the phrases and speech A, judged on the others with speech B, and the other way round
    tt=np.array([t["tt"][~np.eye(3,dtype=bool)] for t in T]); loo=np.array([np.where(np.eye(3,dtype=bool),9,t["tt"].T).min(1) for t in T]); L=np.array([np.mean(t["steps"]) for t in T])
    fit_off=lambda base,idx,k,mul:_bis(lambda c:np.mean([( PK[k][0][i]<(base[i]*c if mul else base[i]+c)).sum()/PK[k][1] for i in idx]))
    def _bis(g):
        lo,hi=-2.,8.
        for _ in range(40):
            m=(lo+hi)/2; lo,hi=(m,hi) if g(m)<=RATE else (lo,m)
        return lo
    def crossed(name,make):
        r=np.random.default_rng(1); th={}; F=[]; R=[];
        for rep in range(5):
            g=np.zeros(P,int)
            for k in(real,~real): i=r.permutation(np.flatnonzero(k)); g[i[:len(i)//2]]=1
            t=np.zeros(P); f=np.zeros(P); c=[]
            for u,a,b in((0,"A","B"),(1,"B","A")):
                fitted=np.flatnonzero(g==u); held=np.flatnonzero(g!=u); x,q_=make(fitted,a); t[held]=x[held]; f[held]=fa(x,b)[held]; c.append(q_)
            A,Bb=parts_of(t,0,range(P)),parts_of(t,1,range(P)); F.append(f); R.append([sc(A),sc(Bb),*[(A[x+"_"+y]+Bb[x+"_"+y])/2 for x,y in S]])
        F=np.array(F); R=np.mean(R,0)
        print(f"{name:44s} FA/h mean {F.mean():5.2f} (real {F[:,real].mean():.2f} fam {F[:,~real].mean():.2f}) median {np.median(F):.2f} p90 {np.percentile(F,90):.1f} max {F.max():.1f} | none {100*(F==0).mean():.0f}% >1/h {100*(F>1).mean():.0f}% >2/h {100*(F>2).mean():.0f}% | score quiet {R[0]:.1f} speech {R[1]:.1f} mean {R[:2].mean():.1f} | "+" ".join(f"{x}_{y[:5]} {v:.0f}" for (x,y),v in zip(S,R[2:]))+" | fitted "+np.array2string(np.array(c),precision=3),flush=True)
    one=np.ones(P); crossed("(a) one threshold for all",lambda i,k:((lambda c:(one*c,c))(fit_off(one,i,k,True))))
    for nm,b in(("mean take distance",tt.mean(1)),("largest take distance",tt.max(1)),("worst take to its nearest",loo.max(1))):
        crossed("(b) c x "+nm,lambda i,k:((lambda c:(b*c,c))(fit_off(b,i,k,True))))
    b=tt.mean(1); crossed("(b) c + mean take distance",lambda i,k:((lambda c:(b+c,c))(fit_off(b,i,k,False))))
    y=lim("all"); print("   correlation of the ideal threshold with take distance",round(np.corrcoef(b,y)[0,1],2),"real",round(np.corrcoef(b[real],y[real])[0,1],2),"family",round(np.corrcoef(b[~real],y[~real])[0,1],2),"with take length",round(np.corrcoef(L,y)[0,1],2),"ideal percentiles",np.percentile(y,[0,10,50,90,100]).round(3))
    def lin(i,k):
        X=np.c_[one,b,1/L]; v=np.linalg.lstsq(X[i],lim(k)[i],rcond=None)[0]; p=X@v; c=fit_off(p,i,k,False); return p+c,np.r_[v,c].tolist()[0]
    crossed("(b) line in take distance and length",lin)
    # (c) threshold from background speech, counted on other speech
    def swap(nm,a,b):
        for s,u in((a,b),(b,a)): show(f"(c) set on {s}, counted on {u}{nm}",lim(s),u)
    swap("","A","B"); swap("","pl","en")
    show("(c) A, first extra peak halved with the last",np.array([(p[1]+p[2])/2 for p in PK["A"][0]]),"B")
    # short built-in speech: normal-score style and peak style, minutes from A, counted on B
    A=np.flatnonzero(half(np.arange(n))==0); rng=np.random.default_rng(5)
    for mins in(10,30,60):
        m=int(mins*60*hz); seg=30*hz; pick=np.concatenate([np.arange(s,s+int(seg)) for s in rng.choice(A[A+int(seg)<n][::int(seg)],int(m//int(seg)),replace=False)]); pick=pick[pick<n]
        X=[t["d"][pick] for t in T]; mu=np.array([x[x<100].mean() for x in X]); sd=np.array([x[x<100].std() for x in X])
        def zs(i,k): c=_bis(lambda c:np.mean([(PK[k][0][j]<mu[j]-(8-c)*sd[j]).sum()/PK[k][1] for j in i])); return mu-(8-c)*sd,8-c
        crossed(f"(d) mean - c x std of {mins} min speech",zs)
        # mean of the lowest 1.5 s block minima, moved by one fitted amount
        g=int(1.5*hz); low=np.array([np.sort(x[:len(x)//g*g].reshape(-1,g).min(1))[:max(2,mins//5)].mean() for x in X])
        crossed(f"(d) mean of {max(2,mins//5)} lowest in {mins} min + c",lambda i,k:((lambda c:(low+c,c))(fit_off(low,i,k,False))))
    for r in(.17,.33,1,2): show(f"ideal per phrase at {r}/h (6 h)",lim("all",r))
for w in sys.argv[1:]: go(w)
