"""Rounds a final_compact checkpoint to 8-bit weights (one scale per output channel) and scores it.  python experiments/final_compact_8bit.py START.pt"""
import sys; sys.path.insert(0,"experiments")
import torch
from final_compact import both,load,nparam,runner,SEE,HOP
torch.set_num_threads(1); m=load(sys.argv[1])
with torch.no_grad():
    for c in m.modules():
        if isinstance(c,torch.nn.Conv1d): w=c.weight; s=w.flatten(1).abs().amax(1).clamp(min=1e-9)[:,None,None]/127; w.copy_((w/s).round()*s)
both(sys.argv[1].split("/")[-1][:-3]+" 8 bits",runner(m,SEE,HOP),f"{nparam(m)} parameters, 8-bit weights")
