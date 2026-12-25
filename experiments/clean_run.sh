#!/bin/bash
# Version 0.2: once the clean voices have spoken (respeak.py, lab.py), trains four seeds of the 1,715-parameter
# network from the copy-stage start and scores them, and the 0.1 network, on the same validation data.
# Run again after a restart: finished parts are skipped, others continue.
export PYTHONPATH=src LIMIT=9000; P=".venv/bin/python -u -W ignore"; L=data/lab
[ -f $L/enrol-1-copies.pkl ] || $P experiments/lab_enrol_1.py copies || exit 1
for s in 0 1 2 3; do n=clean-s$s
  grep -qs "EXIT 0" $L/$n.log || experiments/slot.sh $L/$n.log $P experiments/final_tiny_net.py train $n 15 20 0 60 seed=$s start=$L/long-w15-copy.pt &
done; wait
for n in clean-s0 clean-s1 clean-s2 clean-s3 long-w15; do experiments/slot.sh $L/scores-$n.log $P experiments/final_scores.py tiny $L/$n.pt $n-cleanval & done; wait
echo ALL DONE
