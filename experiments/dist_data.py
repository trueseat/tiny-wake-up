import sys; sys.path.insert(0,"experiments")
import numpy as np, multiprocessing as mp, time, os
from pathlib import Path
def init(q):
    os.sched_setaffinity(0,{q.get()})
    global B,room; import bench as B
    from tinywake.augment import Room
    room=Room(Path("data/audio/rirs_noises/RIRS_NOISES"),"train")
def job(a):
    p,i=a
    from tinywake.data import read_speech; from tinywake.augment import augment
    x=read_speech(p)[:16*16000]; r=np.random.default_rng((i,77))
    c=B.mel32(x); T=(len(c)-76)//8+1
    if T<4: return None
    c=c[:76+(T-1)*8]
    n=[B.mel32(augment(x,room,r,echo=.6,noisy=.9,snr=(0,25)))[:len(c)] for _ in range(2)]
    return c.astype("f2"),n[0].astype("f2"),n[1].astype("f2"),B.teacher(x)[:T].astype("f4")
if __name__=="__main__":
    from tinywake.data import speech_files
    out=Path("data/distill"); out.mkdir(exist_ok=True); t=time.time()
    for split,hrs in(("val",.5),("train",12)):
        for lang in("pl","en"):
            fs=speech_files(Path("data"),split,lang); fs=[fs[i] for i in np.random.default_rng(3).permutation(len(fs))][:int(hrs*3600/12.5)]
            ctx=mp.get_context("spawn"); q=ctx.Queue(); [q.put(i) for i in range(4)]
            with ctx.Pool(4,init,(q,)) as p: rs=[r for r in p.imap(job,[(f,i) for i,f in enumerate(fs)],chunksize=8) if r]
            np.savez(out/f"{split}-{lang}.npz",clean=np.concatenate([r[0] for r in rs]),n0=np.concatenate([r[1] for r in rs]),n1=np.concatenate([r[2] for r in rs]),t=np.concatenate([r[3] for r in rs]),steps=np.array([len(r[3]) for r in rs]))
            print(split,lang,len(rs),sum(len(r[3]) for r in rs)*.08/3600,"h",round(time.time()-t),"s",flush=True)
