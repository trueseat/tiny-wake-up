#!/bin/bash
# Runs a command on one of four CPU slots, waiting for a free one:  experiments/slot.sh LOGFILE COMMAND...
log=$1; shift; mkdir -p data/lab/slots
while true; do for i in 0 1 2 3; do
  exec 9>data/lab/slots/$i; if flock -n 9; then
    echo "slot $i $(date +%T)" > "$log"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout ${LIMIT:-2400} taskset -c $i "$@" >> "$log" 2>&1
    echo "EXIT $?" >> "$log"; exit; fi; done; sleep 3; done
