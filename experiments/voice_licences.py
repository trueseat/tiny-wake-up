"""Checks that every synthetic voice we use may be used commercially, down to the model it was built from.
python experiments/voice_licences.py [VOICE ...]      reads the model cards from Hugging Face; exit code 1 if one is not clean"""
import hashlib,json,re,sys,time,urllib.request as u
from functools import cache
from urllib.error import HTTPError
from pathlib import Path
from tinywake import tts
B=tts.VOICES_URL+"/"
OK=re.compile(r"^(cc0|public domain|cc[- ]by[- ]4\.0|attribution 4\.0 international$|https?://creativecommons\.org/licenses/by/4\.0/?$|https://www\.apache\.org/licenses/LICENSE-2\.0)",re.I)
ROOT=re.compile(r"trained from scratch",re.I); BASE={"hifi_tts_92 base":"en_US-hifi_tts_92-medium","rdh base":"nl_BE-rdh-medium"}
@cache
def get(path):
    """one request a second; when the site says we ask too often, wait until it allows more"""
    for n in range(12):
        time.sleep(1)
        try: return u.urlopen(B+path).read().decode()
        except HTTPError as e:
            if e.code!=429 or n==11: raise
            w=re.search(r"t=(\d+)",e.headers.get("ratelimit","")); time.sleep(int(w.group(1))+1 if w else 60)
V=json.loads(get("voices.json"))
def check(v):
    """[(voice, licence, how it was made)], or an error"""
    c=get(next(f for f in V[v]["files"] if f.endswith("MODEL_CARD")))
    l=re.search(r"licen[sc]e:\s*(.+)",c,re.I); l=l.group(1).strip() if l else "none"
    if not OK.match(l): raise ValueError(f"{v}: licence '{l}'")
    t=c.split("## Training",1)[-1].strip().split("\n")[0]; b=[x for k,x in BASE.items() if k in t]
    if ROOT.search(t): return [(v,l,"from scratch")]
    if re.search("fine-?tuned from the",t,re.I) and len(b)==1: return [(v,l,"from "+b[0])]+check(b[0])
    raise ValueError(f"{v}: built from '{t[:90]}'")
if __name__=="__main__":
    bad=0; seen=set()
    for v in sys.argv[1:] or [v for v,_ in tts.TRAIN_VOICES+tts.TEST_VOICES]:
        try: R=check(v)
        except ValueError as e: print("NOT CLEAN",e); bad=1; continue
        f=Path("data/voices")/f"{v}.onnx"
        if f.exists() and hashlib.md5(f.read_bytes()).hexdigest()!=next(x["md5_digest"] for n,x in V[v]["files"].items() if n.endswith(".onnx")): print("NOT CLEAN",v,"our file is another version"); bad=1
        for r in R:
            if r not in seen: seen.add(r); print("ok",*r,sep=" | ")
    sys.exit(bad)
