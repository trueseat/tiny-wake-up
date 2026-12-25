"""Speaks "Hej Ada" and 20 other phrases in 48 voices, for room_noise.py (about 11 minutes)."""
import numpy as np,pickle; from pathlib import Path; from tinywake import tts
def main():
    F=Path("data/voices"); P=[("pl","Hej Ada!")]
    O=[("en","Okay Google"),("en","Hey Google"),("en","Hey Siri"),("en","Alexa"),("en","Hello there"),("en","Okay"),("en","Thank you"),("en","What time is it"),("pl","Hej"),("pl","Ada"),("pl","Hej Kasia"),("pl","Hej Adam"),("pl","Hej Ola"),("pl","Hej mamo"),("pl","Dzień dobry"),("pl","Co robisz"),("pl","Dobrze"),("pl","Nie ma sprawy"),("pl","Chodź tutaj"),("pl","No i co")]
    S=tts.sounds(F,P+O); n=lambda v:tts.speaker_count(F/f"{v}.onnx"); r=np.random.default_rng(7)
    a,b=n("en_US-libritts-high"),n("de_DE-mls-medium")
    V=[("en_US-libritts-high",int(s)) for s in r.choice(np.arange(a-104,a),30,replace=False)]+[("de_DE-mls-medium",int(s)) for s in r.choice(np.arange(b-36,b),14,replace=False)]+[(v,None) for v in("pl_PL-gosia-medium","pl_PL-mc_speech-medium","sk_SK-lili-medium","cs_CZ-jirka-medium")]
    L=[];K=[]
    for v,s in V:
        for (l,t),reps in [(P[0],9)]+[(o,2) for o in O]:
            for k in range(reps): L.append(tts.Line(v,s,S[l,t],float(r.uniform(.85,1.2)),float(r.uniform(.5,.8)))); K.append((v,s,t,k))
    A=tts.speak_all(F,L); pickle.dump((K,A),open("data/lab/room-noise-clips.pkl","wb")); print(len(A))
if __name__=="__main__": main()
