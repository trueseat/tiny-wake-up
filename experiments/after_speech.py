"""Does a model still work when the phrase follows other speech?  python experiments/after_speech.py classic|copy|copy40|hash|s64"""
import sys; sys.path.insert(0,"experiments")
import torch,lab
torch.set_num_threads(1)
def load(w):
    if w=="classic": import lab_classic_1 as C; return C.build("data/lab/classic-1-warp12.pt"),dict(see=13,hop=4)
    if w=="hash": import lab_hash_1 as H; return H.build("data/lab/hash-1-pcen.npz"),dict(see=H.SEE if hasattr(H,"SEE") else 31,hop=4)
    from student import Student; from metric import runner
    a,d,s=torch.load("data/distill/s64.pt" if w=="s64" else "data/lab/r-copy.pt"); m=Student(a,d); m.load_state_dict(s); m.eval(); h=4 if w=="copy40" else 8; return runner(m,hop=h),dict(see=76,hop=h)
for w in sys.argv[1:]:
    m,k=load(w)
    for b in(0,600): lab.evaluate(f"{w}, {'after speech' if b else 'after quiet'}",m,size_note="check",before=b,save=b>0,**k)
