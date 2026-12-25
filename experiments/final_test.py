"""The held-back test of the shipped package. Run once, after everything is decided.
python experiments/final_test.py [RECORDING START END]
Two thresholds: 'known' is set on the same 6 h of test speech to give 3 false triggers (as in the older tables);
'shipped' is what enroll() picks by itself, with the false triggers it really gives."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,multiprocessing as mp,json
from pathlib import Path
import tinywake.tiny as T
from tinywake.match import distances
G={}
def peaks(q):
    d=distances(q,G["neg"]).copy(); p=[]
    for _ in range(400): j=int(d.argmin()); p.append(d[j]); d[max(0,j-37):j+37]=np.inf
    return np.array(p)
low=lambda q,S:np.array([distances(q,e).min() for e in S])
def one(i):
    t=G["tr"][i]; q=G["Q"][i]; E=G["E"]; p=peaks(q)
    r={k:low(q,E[i][k]) for k in("clean","noisy","near")}|{"other":low(q,[E[j]["clean"][0] for j,u in enumerate(G["tr"]) if u["phrase"]==t["phrase"] and u["speaker"]!=t["speaker"]])}
    return p,G["th"][i],r
def main():
    import bench2 as B
    z=np.load("data/bench/wave.npz",allow_pickle=True); G["neg"]=T.embed(T.mel(z["neg"])); H=len(G["neg"])/25/3600; print(round(H,2),"h of test speech")
    tr=G["tr"]=B.build()+B.tts_trials(); f=lambda w:T.embed(T.mel(w))
    P=[T.enroll([w[24000:24000+n] for w,n in t["enrol"]]) for t in tr]; G["Q"]=[p.template for p in P]; G["th"]=[p.threshold for p in P]; G["E"]=[{k:[f(w) for w in t[k]] for k in("clean","noisy","near")} for t in tr]
    with mp.get_context("fork").Pool(4) as p: R=p.map(one,range(len(tr)),chunksize=2)
    for kind in("real","ada"):
        I=[i for i,t in enumerate(tr) if (t["phrase"]=="ada")==(kind=="ada")]
        for name,th in(("known",[R[i][0][3] for i in I]),("shipped",[R[i][1] for i in I])):
            fa=np.array([(R[i][0]<t).sum() for i,t in zip(I,th)])/H; c=lambda k:np.concatenate([R[i][2][k]>=t for i,t in zip(I,th)]); m=lambda k:round(100*c(k).mean(),1) if len(c(k)) else None
            print(f"{kind} ({len(I)} speakers), {name} threshold: missed clean {m('clean')} noisy {m('noisy')} other people {m('other')}; swapped words fire {None if m('near') is None else round(100-m('near'),1)}; false triggers per hour mean {fa.mean():.2f} median {np.median(fa):.2f} worst {fa.max():.1f}",flush=True)
    if len(sys.argv)>3: mine(z)
def mine(z):
    from tinywake.evaluate import read_audio; from tinywake.augment import Room,augment,rms; from scipy.signal import resample
    a=read_audio(sys.argv[1]); s,e=(int(float(v)*16000) for v in sys.argv[2:4]); ph=a[s:e]; r=np.random.default_rng(0); room=Room(Path("data/audio/rirs_noises/RIRS_NOISES"),"test"); pad=lambda c:np.pad(c,(24000,8000)); hiss=lambda x:x+r.normal(0,1e-4,len(x)).astype("f4")
    y,v,t,Z=z["y"],z["v"],z["t"],z["clean"]; N=lambda snr:[augment(pad(ph),room,r,speech_level=rms(ph),echo=1,noisy=1,snr=(snr,snr)) for _ in range(40)]; pick=lambda m,n:[Z[i] for i in np.random.default_rng(2).permutation(np.flatnonzero(m))[:n]]
    S={"your take, noise 20 dB":N(20),"your take, noise 10 dB":N(10),"your take, noise 5 dB":N(5),"your take, 15% faster or slower":[hiss(pad(resample(ph,int(len(ph)*k)).astype("f4"))) for k in(.85,.92,1.08,1.15)],"synthetic Polish man":[Z[i] for i in np.flatnonzero((v=="pl_PL-darkman-medium")&(y==1))],"other synthetic voices":pick((v!="pl_PL-darkman-medium")&(y==1),100),"similar phrases (should be 0)":pick(y==0,150)}
    p=T.enroll([ph]); k=peaks(p.template); H=len(G["neg"])/25/3600; print(f"one real take of {p.seconds:.2f} s: known threshold {k[3]:.3f}, shipped {p.threshold:.3f}, false triggers per hour {(k<p.threshold).sum()/H:.2f}")
    for n,s in S.items(): d=low(p.template,[T.embed(T.mel(w)) for w in s]); print(f"  {n}: fires known {100*(d<k[3]).mean():.0f}% shipped {100*(d<p.threshold).mean():.0f}%")
if __name__=="__main__": main()
