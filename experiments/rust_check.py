"""Does the Rust recogniser do the same as the Python one? On validation speech, both enrolling by themselves.
cargo build --release --example compare (in rust/), then: python experiments/rust_check.py"""
import sys; sys.path.insert(0,"experiments")
import numpy as np,pickle,subprocess,tempfile,multiprocessing as mp
from pathlib import Path
import lab,final_export as F,tinywake.tiny as T
from tinywake.match import distances
def main():
    val=pickle.load(open(lab.L/"val.pkl","rb")); W=F.waves(); raw=np.load(lab.L/"val-neg.npy"); neg=T.embed(raw); H=len(neg)/25/3600; I=list(range(0,len(val),6)); V=[val[i] for i in I]
    D=Path(tempfile.mkdtemp()); rng=np.random.default_rng(0)
    for k,i in enumerate(I): np.concatenate([np.pad(w[:48000],(0,48000-len(w[:48000]))) for w in W[i]]).astype("<f4").tofile(D/f"{k}.f32")
    s=np.concatenate([w for w in W[1]+W[3]+W[5]]).astype("<f4"); s.tofile(D/"speech.f32")
    subprocess.run(["rust/target/release/examples/compare",D],check=True); r=lambda n:np.fromfile(D/n,"<f4")
    a,b=r("speech.out").reshape(-1,46),T.embed(T.mel(s)); print("same sound, largest difference in any vector",abs(a-b).max(),a.shape)
    R=[r(f"{k}.out") for k in range(len(I))]; rust=[x[1:].reshape(-1,46) for x in R]; thr=np.array([x[0] for x in R])
    P=[T.enroll(W[i]) for i in I]; print("thresholds differ by",np.abs(thr-[p.threshold for p in P]).mean().round(4),"on average, bias",(thr-[p.threshold for p in P]).mean().round(4))
    kind=[t["kind"] for t in V]
    for name,Q,th in(("python",[p.template for p in P],[p.threshold for p in P]),("rust",rust,thr)):
        F.G.update(val=V,raw=raw,neg=neg,d=distances,Q=Q)
        with mp.get_context("fork").Pool(3) as p: out=p.map(F.one,range(len(V)),chunksize=4)
        fa=np.array([sum(d<t for _,d in o[0]) for o,t in zip(out,th)])/H; print(name,f"false triggers per hour {fa.mean():.2f}",F.table(out,kind,th),flush=True)
if __name__=="__main__": F.torch.set_num_threads(1); main()
