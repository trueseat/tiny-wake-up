import sys; sys.path.insert(0,"experiments")
import torch,bench2; from student import *
import time
M=np.load("data/bench/neg_mel.npy")
for f in sys.argv[1:]:
    w,d,sd=torch.load(f); m=Student(w,d); m.load_state_dict(sd); m.eval()
    e=embedder(m); t=time.time(); n=e(None,M); print("embedded",round(time.time()-t),"s",flush=True)
    bench2.run(f.split("/")[-1]+f" {nparam(m)}",e,.76,12.5,negcache=n)
