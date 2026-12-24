"""Carry-over check on the baseline r-copy, for comparison with lab_rnn_2.py"""
import sys; sys.path.insert(0,"experiments")
import torch,lab
from student import Student
from metric import runner
from lab_rnn_2 import carry
torch.set_num_threads(1); m=Student(16); m.load_state_dict(torch.load(lab.L/"r-copy.pt")[2]); m.eval(); print("r-copy"); carry(runner(m))
