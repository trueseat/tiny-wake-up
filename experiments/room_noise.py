"""How room noise in the takes changes what wakes it: the old and the new way to cut takes. Needs room_noise_speak.py first."""
import pickle,collections,numpy as np,multiprocessing as mp
import tinywake.tiny as T; from tinywake.match import distances; from scipy.signal import fftconvolve
K,A=pickle.load(open("data/lab/room-noise-clips.pkl","rb")); G=collections.defaultdict(lambda:collections.defaultdict(list))
for (v,s,t,k),a in zip(K,A): G[v,s][t].append(np.asarray(a,"f4"))
old=T.trim
def old_trim(a):
    n=len(a)//160; l=np.sqrt((a[:n*160].reshape(n,160)**2).mean(1)); i=np.flatnonzero(l>max(l.max()*10**-1.5,1e-5)); return a[i[0]*160:(i[-1]+1)*160]
V={"old":old_trim,"new":old}  # voices of de_DE-mls ramble on such short text
KEY=[k for k in G if k[0]!="de_DE-mls-medium"]; SN=(None,35,25,20,15,10)
def one(j):
    key,q=j; snr=SN[q]; C=G[key]; r=np.random.default_rng(sum(map(ord,str(key)))); f=np.fft.rfftfreq(512,1/16000); eq=np.interp(f,[0,150,400,1000,2500,5000,8000],10**(r.normal(0,5,7)/20)*[.1,.6,1,1,1,1,.5]); h=np.roll(np.fft.irfft(eq),256)*np.hanning(512); t=np.arange(4800)/16000; room=r.normal(size=4800)*np.exp(-6.9*t/.3); room*=.3/np.sqrt((room**2).sum()); room[0]=1; h=fftconvolve(h,room)
    def snd(a):
        a=np.pad(a/np.sqrt((a**2).mean()+1e-9)*.05,(24000,12000))
        if snr: a=fftconvolve(a,h)[:len(a)]; b=np.convolve(r.normal(size=len(a)),np.ones(8)/8,"same"); a=a+b/b.std()*.05*10**(-snr/20)
        return (a+r.normal(0,1e-4,len(a))).astype("f4")
    E=[snd(a) for a in C["Hej Ada!"]]; S={t:[T.embed(T.mel(x)) for x in (E[5:] if t=="Hej Ada!" else map(snd,L))] for t,L in C.items()}; out={}
    for n,f in V.items():
        T.trim=f; Q=[np.concatenate([np.zeros(4800,"f4"),e[16800:]]) if i%2 else e[12000:] for i,e in enumerate(E[:5])]; Q=[e for e in Q if len(f(e))>=4800]
        if len(Q)<3: return q,key,None
        P=T.enroll(Q); ln=np.mean([len(f(e[12000:]))/16000 for e in E[:5]]); out[n]=(P.threshold,ln,{t:[float(distances(P.template,s).min()) for s in L] for t,L in S.items()})
    return q,key,out
if __name__=="__main__":
    with mp.get_context("fork").Pool(4) as p: R=p.map(one,[(k,q) for q in range(6) for k in KEY],chunksize=2)
    print("voices skipped",[k for _,k,o in R if o is None]); bad={k for _,k,o in R if o is None}; R=[x for x in R if x[1] not in bad]; print(len({x[1] for x in R}),"voices")
    pickle.dump(R,open("data/lab/room-noise.pkl","wb")); near={"Hej Kasia","Hej Adam","Hej Ola","Hej mamo"}; goo={"Okay Google","Hey Google","Hey Siri","Alexa"}
    print("true length",round(np.mean([len(a)/16000 for k in KEY for a in G[k]["Hej Ada!"][:5]]),2))
    for q in range(6):
        for n in V:
            X=[o[n] for a,_,o in R if a==q]; f=lambda s:100*np.mean([d<x[0] for x in X for t,L in x[2].items() if s(t) for d in L])
            print(f"noise {SN[q]} dB {n:6s} length {np.mean([x[1] for x in X]):.2f}  Hej Ada {f(lambda t:t=='Hej Ada!'):5.1f}%  Google/Siri/Alexa {f(lambda t:t in goo):5.1f}%  other {f(lambda t:t not in goo|near|{'Hej Ada!'}):5.1f}%  Hej+name {f(lambda t:t in near):5.1f}%",flush=True)
