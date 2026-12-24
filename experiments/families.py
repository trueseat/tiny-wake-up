"""Phrase families for training: a phrase, the same with one sound changed, with one
word changed, and with its words swapped. Each is spoken by many voices."""
import re,sys,time,numpy as np
from pathlib import Path
from tinywake import tts
D=Path("data"); FAMILIES,VOICES=1100,9
TEST_WORDS=set("ada adam adaś adela seven backward visual zero follow learn forward ahda".split())
V=list("aeiouɛɔɪʊʌəɑæɨ"); C=list("bdfɡhjklmnprstvwzʃʒxŋ")
def words(lang):
    if lang=="pl": t=" ".join(l.split("\t")[3] for l in open(D/"text/pl.tsv") if l.count("\t")>3)
    else: t=" ".join(open(p).read().lower() for p in sorted((D/"audio/train-clean-100").rglob("*.trans.txt"))[:300])
    return [w for w in re.findall(r"[^\W\d_]+",t.lower()) if 2<=len(w)<=10]
def main():
    r=np.random.default_rng(11); fam=[]
    lead={"pl":["hej","hej","okej","cześć","halo","dobra","słuchaj"],"en":["hey","hey","okay","hello","hi","listen"]}
    for lang in("pl","en"):
        w=words(lang); ok=[x for x in set(w) if x not in TEST_WORDS and len(x)>=3]; ok.sort()
        for _ in range(FAMILIES//2):
            if r.random()<.45: p=[str(r.choice(lead[lang])),str(r.choice(ok))]
            else:
                while True:
                    i=r.integers(len(w)-3); p=w[i:i+int(r.integers(2,4))]
                    if 6<=len(" ".join(p))<=18 and not TEST_WORDS&set(p): break
            q=list(p); q[-1 if p[0] in lead[lang] else int(r.integers(len(p)))]=str(r.choice(ok))
            fam.append([(lang," ".join(p)),(lang," ".join(q)),(lang," ".join(p[1:]+p[:1]))])
    S=tts.sounds(D/"voices",[t for f in fam for t in f])
    def mutate(s):
        at=[i for i,c in enumerate(s) if c in V or c in C]; i=int(r.choice(at)); pool=V if s[i] in V else C
        return s[:i]+str(r.choice([c for c in pool if c!=s[i]]))+s[i+1:]
    pool=[(v,s) for v,_ in tts.TRAIN_VOICES for s in [tts.speaker_count(D/"voices"/f"{v}.onnx")]]
    big=["en_US-libritts_r-medium","de_DE-mls-medium","nl_NL-mls-medium"]
    def voice():
        u=r.random()
        if u<.2: v=str(r.choice(["pl_PL-gosia-medium","pl_PL-mc_speech-medium"]))
        elif u<.45: v=str(r.choice([v for v,_ in pool if v not in big and v[:2]!="pl"]))
        else: v=str(r.choice(big,p=[.6,.25,.15]))
        n=dict(pool)[v]; return v,(int(r.integers(n-tts.VALIDATION_SPEAKERS.get(v,0))) if n>1 else None)
    L,ids=[],[]
    for f,(a,b,c) in enumerate(fam):
        for k,s in enumerate([S[a],mutate(S[a]),S[b],S[c]]):
            for _ in range(VOICES):
                v,sp=voice(); x=s.replace("x","h") if v[:2]=="en" else s
                L.append(tts.Line(v,sp,x,float(r.uniform(.75,1.3)),float(r.uniform(.4,.9)))); ids.append((f,k))
    # families are split into shards, so early shards are usable while the rest are made
    out=D/"speech/families"; out.mkdir(exist_ok=True); ids=np.array(ids); t=time.time()
    for h in range(4):
        m=np.flatnonzero(ids[:,0]%4==h); c=tts.speak_all(D/"voices",[L[i] for i in m])
        np.savez(out/f"{h}.npz",audio=np.concatenate(c),ends=np.cumsum([len(x) for x in c]),ids=ids[m],voice=np.array([L[i].voice for i in m]),speaker=np.array([-1 if L[i].speaker is None else L[i].speaker for i in m]),sounds=np.array([L[i].sounds for i in m]))
        print(h,len(m),"clips",round(time.time()-t),"s",flush=True)
if __name__=="__main__": main()
