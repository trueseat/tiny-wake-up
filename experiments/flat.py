"""Real training speech as plain .npy files, so experiments share memory instead of each loading a copy."""
import numpy as np
for l in("pl","en"):
    z=np.load(f"data/distill/train-{l}.npz")
    for k in("clean","n0","n1","t","steps"): a=z[k]; np.save(f"data/lab/bg-{l}-{k}.npy",a); print(l,k,a.shape,a.dtype,a.nbytes>>20,"MB",flush=True)
