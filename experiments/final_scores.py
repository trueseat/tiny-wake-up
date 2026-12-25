"""Every finalist in 8-bit weights, with and without the free add-ons (validation data only).
python experiments/final_scores.py tiny|compact FILE.pt NAME"""
import sys; sys.path.insert(0,"experiments")
import torch,pickle; torch.set_num_threads(1); torch.set_flush_denormal(True)
from final_enrol import Bench,setting
kind,path,name=sys.argv[1:4]
if kind=="tiny":
    from final_tiny_net import load,eight_bits,SEE as see,HOP as hop; from metric import runner
    m=load(path); eight_bits(m); f=runner(m,see,hop)
else:
    from final_compact import load,runner,SEE as see,HOP as hop
    m=load(path)
    with torch.no_grad():
        for c in m.modules():
            if isinstance(c,torch.nn.Conv1d): w=c.weight; q=w.flatten(1).abs().amax(1).clamp(min=1e-9)[:,None,None]/127; w.copy_((w/q).round()*q)
    f=runner(m,see,hop)
B=Bench(f,see,hop); keep={}
for w in("A","2","E","E2"): keep[w]=B.score(f"final {name} 8-bit {w}",**setting(w))["boot"]
pickle.dump(keep,open(f"data/lab/final-scores-{name}.pkl","wb"))
