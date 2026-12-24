"""audit: what is shared between training and validation. No model."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,lab,pickle
from pathlib import Path
from collections import Counter
from tinywake.data import speech_files,read_speech
from tinywake.augment import Room,split_of
D=lab.D
Z=[np.load(D/f"speech/families/{h}.npz") for h in range(4)]
print("keys",Z[0].files)
fam=[set(z["ids"][:,0].tolist()) for z in Z]; print("families per shard",[len(f) for f in fam],"overlap between shards",len(fam[0]&fam[1]|fam[2]&fam[3]|fam[0]&fam[2]|fam[1]&fam[3]))
norm=lambda s:str(s).replace("x","h")
if "sounds" in Z[0].files:
    tr=Counter(); va={}; vt=Counter()
    for h,z in enumerate(Z):
        for (f,k),s in zip(z["ids"][:,:2].tolist(),z["sounds"]):
            if f%11: tr[norm(s)]+=1
            else: va[(h,f,k)]=norm(s)
    for k in range(4):
        q=[s for (h,f,v),s in va.items() if v==k]; print("val variant",k,"n",len(q),"sound also in training",sum(s in tr for s in q))
v=pickle.load(open(lab.L/"val.pkl","rb")); print(Counter(t["kind"] for t in v),"clean",Counter((t["kind"],len(t["clean"]),len(t["noisy"]),len(t["near"])) for t in v).most_common(8))
used=[t["phrase"] for t in v if t["kind"]=="family"]; print("val phrases distinct",len(set(used)),"of",len(used))
print("take frames real",np.percentile([n for t in v if t["kind"]=="real" for _,n in t["take"]],[0,10,50,90,100]),"family",np.percentile([n for t in v if t["kind"]=="family" for _,n in t["take"]],[0,10,50,90,100]))
sp=Counter(); same=0; vs=set(); ts=set()
for z in Z:
    ids=z["ids"]; who=np.array([f"{a}/{b}" for a,b in zip(z["voice"],z["speaker"])])
    for f in set(ids[:,0].tolist()):
        i=np.flatnonzero((ids[:,0]==f)&(ids[:,1]==0))
        if f%11: ts|=set(who[ids[:,0]==f])
        else: vs|=set(who[ids[:,0]==f]); sp[len(set(who[i[:3]]))]+=1; same+=len(set(who[i[:3]])&set(who[i[3:]]))
print("distinct speakers among first 3 clips of a val family",sp,"take speaker appears again in tests",same,"val speakers",len(vs),"also in training",len(vs&ts))
for l in("pl","en"):
    a,b=[speech_files(D,s,l) for s in("train","val")]; sid=lambda p:(p.parts[2],p.stem.split("_")[0].split("-")[0]) if "fleurs" not in str(p) else ("fleurs",p.stem)
    A,B=set(map(sid,a)),set(map(sid,b)); print(l,"files",len(a),len(b),"speakers/ids",len(A),len(B),"shared",len(A&B),"by source",Counter(x[0] for x in B))
    n=0; S=Counter(); r=np.random.default_rng(6).permutation(len(b)); import soundfile as sf; H=Counter()
    for i in r:
        w=sf.info(b[i]).duration; n+=w; u=(i*7919)%12; H["noisy" if u<4 else "noise only" if u==4 else "as recorded"]+=w/3600; S[sid(b[i])]+=1
        if n>3*3600: break
    print("  used: hours",{k:round(x,2) for k,x in H.items()},"ids",len(S))
R=D/"audio/rirs_noises/RIRS_NOISES"; T,V=Room(R,"train"),Room(R,"val"); print("noise files",len(T.noises),len(V.noises),"shared",len(set(T.noises)&set(V.noises)),"rooms",len(T.rooms),len(V.rooms),"shared",len(set(T.rooms)&set(V.rooms)))
import re; g=lambda q:set(re.sub(r"-\d+\.wav$","",p.name) for p in q); print("noise recording groups shared",len(g(T.noises)&g(V.noises)),"of",len(g(V.noises)), [p.name for p in V.noises[:12]])
neg=np.load(lab.L/"val-neg.npy",mmap_mode="r"); print("val-neg h",len(neg)/360000)
from recipe import Copy
for l in("pl","en"): print(l,"train bg h",len(np.load(lab.L/f"bg-{l}-clean.npy",mmap_mode="r"))/360000)
