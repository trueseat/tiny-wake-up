import sys,time,numpy as np,onnx,onnxruntime as ort
from pathlib import Path
from tinywake.data import load_clips,speech_files,read_speech
from tinywake.augment import Room,augment,rms
from tinywake.features import log_mel
from tinywake.match import *
D=Path("data"); C=D/"bench"; C.mkdir(exist_ok=True)
m=onnx.load(D/"teacher/melspectrogram.onnx"); from onnx import numpy_helper as nh
W={t.name:nh.to_array(t) for t in m.graph.initializer}; HANN=W['0.stft.conv_real.weight'][0,0]; MEL=W['1.melW']
def mel32(a):
    if len(a)<512: return np.zeros((0,32),"f4")
    f=np.lib.stride_tricks.sliding_window_view(a.astype("f4"),512)[::160]
    out=[np.log10(np.maximum((np.abs(np.fft.rfft(f[i:i+20000]*(HANN*32767)))**2).astype("f4")@MEL,1e-10))+2 for i in range(0,len(f),20000)]
    return np.concatenate(out).astype("f4")
e=onnx.load(D/"teacher/embedding_model.onnx"); e.graph.input[0].type.tensor_type.shape.dim[1].dim_param="t"
for i_,t_ in enumerate(e.graph.initializer):
    a_=nh.to_array(t_)
    if a_.dtype==np.int64 and a_.tolist()==[-1,1,76,32]: e.graph.initializer[i_].CopyFrom(nh.from_array(np.array([0,1,-1,32]),t_.name))
for v in list(e.graph.output)+list(e.graph.value_info): v.type.tensor_type.ClearField("shape")
E_=ort.InferenceSession(e.SerializeToString(),providers=["CPUExecutionProvider"])
def teacher(a):
    x=mel32(a); T=(len(x)-76)//8+1
    if T<1: return np.zeros((0,96),"f4")
    B=1000; return np.concatenate([E_.run(None,{"input_1":x[None,i*8:(min(i+B,T)-1)*8+76,:,None]})[0].reshape(96,-1).T for i in range(0,T,B)])
from scipy.fft import dct
def mfcc(a):
    x=dct(log_mel(a),axis=1,norm="ortho")[:,1:14]; x=x[:len(x)//2*2].reshape(-1,2,13).mean(1); return x
def main_data():
    """noisy/clean test clips + 6 h negatives, waveform cached"""
    p=C/"wave.npz"
    if p.exists(): return np.load(p,allow_pickle=True)
    clips,y,v,t=load_clips(D,"test"); room=Room(D/"audio/rirs_noises/RIRS_NOISES","test"); out={}
    def pad(c,l,r): return np.pad(c,(int(l*16000),int(r*16000)))
    sets={k:[] for k in("clean","noisy")}
    for i,c in enumerate(clips):
        for k,ec,no,snr in(("clean",0,0,(0,0)),("noisy",1,1,(10,10))):
            sets[k].append(augment(pad(c,1.5,.5),room,np.random.default_rng((i,5)),speech_level=rms(c),echo=ec,noisy=no,snr=snr))
    neg=[]
    for lang in("pl","en"):
        fs=speech_files(D,"test",lang); fs=[fs[i] for i in np.random.default_rng(0).permutation(len(fs))]; n=0
        for f in fs:
            a=read_speech(f); neg.append(a); n+=len(a)
            if n>3*3600*16000: break
        print(lang,n/16000/3600,"h",flush=True)
    o=lambda l: np.array(l+[None],dtype=object)[:-1]
    np.savez(p,clean=o(sets["clean"]),noisy=o(sets["noisy"]),neg=np.concatenate(neg),lens=np.array([len(c) for c in clips]),y=y,v=v,t=t)
    return np.load(p,allow_pickle=True)
def trials(v,y,lens):
    """speaker ids are not saved: single voices are one speaker each"""
    r=np.random.default_rng(0); out=[]
    for name in("pl_PL-darkman-medium","ru_RU-denis-medium","de_DE-kerstin-medium","nl_NL-pim-medium","en_GB-alba-medium","en_US-sam-medium","en_US-reza_ibrahim-medium"):
        ok=np.flatnonzero((v==name)&(y==1)&(lens<24000)); 
        for _ in range(2 if name[:2]!="pl" else 4):
            q=r.permutation(ok); en,same=q[:3],q[3:]
            oth=r.permutation(np.flatnonzero((v!=name)&(y==1)))[:120]
            out.append((name,en,same,oth))
    return out
def run(name,f,lead_windows,hz,events=3,center=True,z=None):
    z=z or main_data(); y,v,lens=z["y"],z["v"],z["lens"]
    t0=time.time(); neg=f(z["neg"]); mu=neg.mean(0) if center else 0
    sd=neg.std(0) if center else 1
    N=lambda x: unit((x-mu)/sd)
    cl=[N(f(a)) for a in z["clean"]]; no=[N(f(a)) for a in z["noisy"]]; neg=N(neg)
    te=time.time()-t0; res=[]
    near=np.random.default_rng(1).permutation(np.flatnonzero(y==0))[:200]
    for nm,en,same,oth in trials(v,y,lens):
        tk=[]
        for i in en:
            s=int((1.5*hz)-lead_windows*hz); e=int((1.5+lens[i]/16000+.05)*hz-lead_windows*hz)
            tk.append(cl[i][max(0,s+int(.25*hz) if lead_windows else s):e+1])
        d=nearest(tk,neg); gap=int(1.5*hz); q=d.copy(); peaks=[]
        for _ in range(events+1):
            j=q.argmin(); peaks.append(q[j]); q[max(0,j-gap):j+gap]=9
        th=peaks[-1]
        miss=lambda S,ids: np.mean([nearest(tk,S[i]).min()>=th for i in ids])
        res.append([miss(cl,same),miss(no,same),miss(cl,oth),miss(no,oth),1-miss(cl,near)])
    r=np.array(res); print(f"{name:28s} miss%: same clean {r[:,0].mean()*100:5.1f} noisy {r[:,1].mean()*100:5.1f} | others clean {r[:,2].mean()*100:5.1f} noisy {r[:,3].mean()*100:5.1f} | near-miss fires {r[:,4].mean()*100:5.1f} | polish voice same noisy {r[:4,1].mean()*100:5.1f}  [{te:.0f}+{time.time()-t0-te:.0f}s]",flush=True)
    return r
if __name__=="__main__":
    z={k:v for k,v in main_data().items()}
    a=z["clean"][0]; x=mel32(a); ms=ort.InferenceSession(str(D/"teacher/melspectrogram.onnx")); ref=np.squeeze(ms.run(None,{"input":(a[None]*32767).astype("f4")})[0])/10+2
    print("mel check",x.shape,ref.shape,np.abs(x-ref)[ref>ref.min()+.01].max())
    y1=teacher(a); y2=E_.run(None,{"input_1":x[None,8:84,:,None]})[0].ravel(); print("conv check",np.abs(y1[1]-y2).max())
    run("mfcc dtw (0 params)",mfcc,0,50,z=z)
    run("google embedding 328k",teacher,.76,12.5,z=z)
    run("google, no centring",teacher,.76,12.5,center=False,z=z)
