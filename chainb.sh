#!/bin/sh
# re-run of seed-0 arms that exited early at 11:26 (cause unknown); logs exit codes
PY=$HOME/miniconda3/envs/eps_bridge/bin/python
cd $HOME/rsi_collapse
run() { $PY rsi_min.py --out results "$@" >> runs_b.log 2>&1; echo "EXIT $? $* $(date +%T)" >> exits.log; }
run --seed 0 --family mdlm --order rand --k 1 --steps 10000
run --seed 0 --family mdlm --order rand --k 4 --steps 10000
echo "CHAINB_DONE" >> exits.log
