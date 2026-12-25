"""Speaks again, with voices from the present TRAIN_VOICES, every clip of data/speech/families-0.1 whose voice is no longer
in that list; the other clips are kept. Same phrases, sounds and speeds. Can be stopped and started again.
python experiments/respeak.py"""
import sys,time; sys.path.insert(0,"experiments")
import numpy as np
from pathlib import Path
from tinywake import tts
D=Path("data"); OLD,NEW,PART=[D/"speech"/n for n in("families-0.1","families","families-parts")]; CHUNK=400
BIG=["en_US-libritts-high","de_DE-mls-medium","nl_NL-mls-medium"]
def main():
    NEW.mkdir(exist_ok=True); PART.mkdir(exist_ok=True); ok=[v for v,_ in tts.TRAIN_VOICES]; n=dict((v,tts.speaker_count(D/"voices"/f"{v}.onnx")) for v in ok); other=[v for v in ok if v not in BIG and v[:2]!="pl"]; t=time.time()
    for h in range(4):
        if (NEW/f"{h}.npz").exists(): continue
        z=dict(np.load(OLD/f"{h}.npz")); bad=np.flatnonzero(~np.isin(z["voice"],ok)); r=np.random.default_rng((21,h)); voice=z["voice"].astype("U40"); speaker=z["speaker"].copy(); L=[]
        for i in bad:
            v="en_US-libritts-high" if voice[i].startswith("en_US-libritts") else str(r.choice(other)); s=int(r.integers(n[v]-tts.VALIDATION_SPEAKERS.get(v,0))) if n[v]>1 else None
            x=str(z["sounds"][i]); x=x.replace("x","h") if v[:2]=="en" else x; voice[i],speaker[i],z["sounds"][i]=v,-1 if s is None else s,x
            L.append(tts.Line(v,s,x,float(r.uniform(.75,1.3)),float(r.uniform(.4,.9))))
        order=sorted(range(len(L)),key=lambda j:L[j].voice); new={}   # chunks of one voice load it only once
        for k in range(0,len(L),CHUNK):
            f=PART/f"{h}-{k}.npz"; J=order[k:k+CHUNK]
            if not f.exists():
                c=tts.speak_all(D/"voices",[L[j] for j in J]); g=f.with_name("tmp.npz"); np.savez(g,audio=np.concatenate(c),ends=np.cumsum([len(x) for x in c])); g.rename(f); print(h,k+len(J),"of",len(L),round((time.time()-t)/60,1),"min",flush=True)
            q=np.load(f)
            for j,a in zip(J,np.split(q["audio"],q["ends"][:-1])): new[bad[j]]=a
        c=np.split(z["audio"],z["ends"][:-1]); c=[new.get(i,a) for i,a in enumerate(c)]; assert np.isin(voice,ok).all()
        z.update(audio=np.concatenate(c),ends=np.cumsum([len(x) for x in c]),voice=voice,speaker=speaker); g=NEW/"tmp.npz"; np.savez(g,**z); g.rename(NEW/f"{h}.npz"); print("shard",h,"done",flush=True)
if __name__=="__main__": main()
