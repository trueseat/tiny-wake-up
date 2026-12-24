# size ladder with the direct loss, 15 minutes on one core each, plus plain matching
for w in 8 16 24 32; do experiments/slot.sh data/lab/base$w.log .venv/bin/python -u -W ignore experiments/metric.py base$w $w 15 1 & done; wait
experiments/slot.sh data/lab/mfcc.log .venv/bin/python -u -W ignore experiments/plain.py &
experiments/slot.sh data/lab/copy64.log .venv/bin/python -u -W ignore experiments/plain.py data/distill/s64.pt & wait
grep -h score data/lab/*.log
