#!/bin/bash
# The final long runs. Run again after a restart: finished runs are skipped, others continue.
export LIMIT=9000; P=".venv/bin/python -u -W ignore"
go(){ n=$1; shift; [ -f data/lab/$n.pt ] && grep -q "EXIT 0" data/lab/$n.log && return
  pgrep -f "slot.sh data/lab/$n.log" >/dev/null && return
  [ -f data/lab/$n.log ] && mv data/lab/$n.log data/lab/$n-$(date +%s).log
  setsid nohup experiments/slot.sh data/lab/$n.log $P "$@" >/dev/null 2>&1 & }
T=experiments/final_tiny_net.py
go long-w18 $T train long-w18 18 20 0 60 seed=0 start=data/lab/long-w18-copy.pt
go long-w18s1 $T train long-w18s1 18 20 0 60 seed=1 start=data/lab/long-w18s1-copy.pt
go long-w15 $T train long-w15 15 20 0 60 seed=0 start=data/lab/long-w15-copy.pt
go long-c22 experiments/final_compact.py tune long-c22 data/lab/final-compact-w22.pt 60 copy=20 families=16
# Is there anything below 1,715 parameters? Same long training for two smaller ones.
go long-w12 $T train long-w12 12 16 35 60 seed=0
go long-w10 $T train long-w10 10 16 35 60 seed=0
