"""Puts a trained final_tiny_net file into the package: 8-bit weights, the speech bank and the threshold margin.
python experiments/final_export.py FILE.pt        writes tiny.npz and bank.npz in src/tinywake (margin 0)
python experiments/final_export.py margin         fits the margin on validation speech, scores the shipped pipeline as the lab does
Only training and validation data are used."""
import sys; sys.path.insert(0,"experiments")
import json,pickle,numpy as np,torch,lab
import tinywake.tiny as T
from tinywake.match import distances
def pack(w):
    f=w.reshape(len(w),-1); s=np.abs(f).max(1)/127; return np.round(f/s[:,None]).astype("i1").reshape(w.shape),s.astype("f4")
def export(path):
    from final_tiny_net import load
    m=load(path); n=m.net; o={}
    def put(k,w): o[k],o[k+"_scale"]=pack(w.detach().numpy())
    def mixed(k,b,conv,name):   # batch norm folded into the 8-bit scales and one bias
        put(name,conv.weight.flatten(1)); g=(b.weight/(b.running_var+b.eps).sqrt()).detach().numpy(); o[name+"_scale"]=o[name+"_scale"]*g; o[k+"_bias"]=(b.bias.detach().numpy()-b.running_mean.numpy()*g).astype("f4")
    w=n[0].weight; bn=n[1]; mixed("in",bn,type("C",(),dict(weight=w.permute(0,2,1)))(),"in")   # 24 inputs: 12 bands of step 1, then of step 2
    for k,i in(("a",3),("b",4),("c",5)): s=n[i].f; put(k+"_time",s[0].weight[:,0]); mixed(k,s[2],s[1],k+"_mix")
    put("out_time",n[6].weight[:,0]); put("out_mix",n[7].weight[...,0]); o["out_bias"]=n[7].bias.detach().numpy()
    d=len(o["out_bias"]); o["margin"]=np.float32(0); o["mean"],o["std"]=np.zeros(d+26,"f4"),np.ones(d+26,"f4")
    save=lambda: (np.savez_compressed(T.HERE/"tiny.npz",**o),T._model.cache_clear())
    save(); bg=[np.asarray(z[a:a+90000],"f4") for v in lab.background().values() for z in v for a in(0,len(z)//2,len(z)-90000,len(z)//4)]
    from metric import runner; from final_tiny_net import eight_bits; eight_bits(m); f=runner(m,40,4); x=bg[0][:20000]; a,b=f(x),T._network(x); print("largest difference from torch",np.abs(a-b).max(),"of",np.abs(a).max())
    N=np.concatenate([f(x) for x in bg]); from final_enrol import cepstra; C=np.concatenate([cepstra(x,(len(x)-40)//4+1,40,4) for x in bg])
    o["mean"]=np.concatenate([N.mean(0),C.mean(0)]).astype("f4"); o["std"]=np.concatenate([N.std(0),C.std(0)]).astype("f4")+1e-6; save()
    v=np.concatenate([T.embed(np.asarray(z[len(z)//3:len(z)//3+45000],"f4")) for u in lab.background().values() for z in u])  # 4 x 7.5 min, Polish and English, clean and noisy
    np.savez_compressed(T.HERE/"bank.npz",vectors=np.round(v/np.abs(v).max()*127).astype("i1"))
    print({k:x.shape for k,x in o.items()}); net=[x for k,x in o.items() if k not in("mean","std","margin")]
    print("bytes of the network",sum(x.nbytes for x in net),"plus means, spreads and margin",o["mean"].nbytes*2+4)
def waves():
    """validation takes as sound, rebuilt as lab_enrol_1.make_copies does"""
    import bench as B
    keep=B.mel32,lab._aug; B.mel32=lambda a:a; lab._aug=lambda *a,**k:np.zeros(1,"f4"); out=[t for p in(lab._val_real,lab._val_family) for t in p(0)]; B.mel32,lab._aug=keep
    return [[a[lab.LEAD*160:(lab.LEAD+n)*160] for a,n in t["take"]] for t in out]
def one(i):
    Q,near=G["Q"][i],G["d"]; d=near(Q,G["neg"]).copy(); pk=[]
    for _ in range(300): j=int(d.argmin()); pk.append((j,d[j])); d[max(0,j-37):j+37]=np.inf
    t=G["val"][i]; r=np.random.default_rng((3,i)); raw=G["raw"]; o={}
    for b in(0,600):
        def put(m):
            if not b: return m
            j=int(r.integers(len(raw)-b)); return np.concatenate([raw[j:j+b],m[lab.LEAD-30:]])
        sk=int(np.ceil((b+30-40)/4)) if b else 0; f=lambda S:[near(Q,T.embed(put(m)))[sk:].min() for m in S]
        o[b]={k:f(t[k]) for k in("clean","noisy","near")}|{"other":f([u["clean"][0] for j,u in enumerate(G["val"]) if u["kind"]==t["kind"]=="real" and u["phrase"]==t["phrase"] and j!=i])}
    return pk,T.closest_speech(Q),o
def table(R,kind,th):
    r={}
    for k,(pk,low,o),t in zip(kind,R,th):
        for b in(0,600):
            for s,v in o[b].items():
                if len(v): r.setdefault((k+"_"+s,b),[]).extend((np.array(v)<t) if s=="near" else (np.array(v)>=t))
    r={k:100*np.mean(v) for k,v in r.items()}; sc=[(r["real_noisy",b]+r["real_other",b]+r["family_noisy",b]+(r["real_near",b]+r["family_near",b])/2)/4 for b in(0,600)]
    return {k+("" if b==0 else " after speech"):round(v,1) for (k,b),v in r.items()},round(float(np.mean(sc)),1)
G={}
def margin():
    import multiprocessing as mp
    val=pickle.load(open(lab.L/"val.pkl","rb")); W=waves(); assert len(W)==len(val); raw=np.load(lab.L/"val-neg.npy")
    G.update(val=val,raw=raw,neg=T.embed(raw),d=distances,Q=[T.make_template(w)[0] for w in W]); H=len(G["neg"])/25/3600
    T._bank()
    with mp.get_context("fork").Pool(2) as p: R=p.map(one,range(len(val)),chunksize=4)
    kind=[t["kind"] for t in val]; low=np.array([r[1] for r in R]); fa=lambda th,part=None:np.array([sum(d<t and (part is None or part(j)) for j,d in r[0]) for r,t in zip(R,th)])/H*(1 if part is None else 2)
    a,b=-.1,.3
    for _ in range(40): m=(a+b)/2; a,b=(m,b) if fa(low-m).mean()>.5 else (a,m)
    K=round(H*.5); ideal=np.array([r[0][K][1] for r in R]); pl=lambda j:j<len(G["neg"])//2
    print("threshold known in advance (as in the lab):",table(R,kind,ideal))
    for e in(-.02,0,.02): th=low-b+e; f=fa(th); print(f"margin {b:.4f} sensitivity {e}: false triggers per hour mean {f.mean():.2f} median {np.median(f):.2f} 90% {np.percentile(f,90):.1f} worst {f.max():.1f}; Polish {fa(th,pl).mean():.2f} English {fa(th,lambda j:not pl(j)).mean():.2f}",table(R,kind,th))
    z=dict(np.load(T.HERE/"tiny.npz")); z["margin"]=np.float32(b); np.savez_compressed(T.HERE/"tiny.npz",**z)
if __name__=="__main__": torch.set_num_threads(1); margin() if sys.argv[1]=="margin" else export(sys.argv[1])
