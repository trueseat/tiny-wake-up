"""No arguments: MFCC matching with no network. With a file: a saved network."""
import sys; sys.path.insert(0,"experiments")
import numpy as np,torch,lab
from scipy.fft import dct
from student import Student,nparam; from metric import runner
torch.set_num_threads(1)
def mfcc(x):
    y=dct(np.asarray(x,"f4")*2.3026,axis=1,norm="ortho")[:,1:14]; n=len(y)//4*4; return y[:n].reshape(-1,4,13).mean(1)
if len(sys.argv)<2: lab.evaluate("plain matching",mfcc,see=4,hop=4,size_note="0 parameters")
else:
    w,d,s=torch.load(sys.argv[1]); m=Student(w,d); m.load_state_dict(s); m.eval(); lab.evaluate("copy of Google, width %d"%w,runner(m),size_note=f"{nparam(m)} parameters")
