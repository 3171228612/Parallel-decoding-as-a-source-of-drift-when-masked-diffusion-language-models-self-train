#!/bin/sh
# seed-1 tail split into two streams (chain.sh 1 parent stopped after its AR run)
# usage: chainc.sh c|d
PY=$HOME/miniconda3/envs/eps_bridge/bin/python
cd $HOME/rsi_collapse
run() { $PY rsi_min.py --out results "$@" >> runs_c.log 2>&1; echo "EXIT $? $* $(date +%T)" >> exits.log; }
if [ "$1" = c ]; then
  run --seed 1 --family mdlm --order rand --k 2 --steps 10000
  run --seed 1 --family mdlm --order conf --k 4 --steps 10000
  echo "CHAINC_DONE c" >> exits.log
else
  until grep -q CHAINB_DONE exits.log; do sleep 30; done
  run --seed 1 --family mdlm --order rand --k 8 --steps 10000
  run --seed 1 --family mdlm --order conf --k 1 --steps 10000
  echo "CHAINC_DONE d" >> exits.log
fi
