#!/bin/sh
# gated retry runner: waits until GPU 2 has >= 6 GB free, runs rsi_min2.py with the given args,
# retries up to 6 times if the run exits non-zero (OOM from co-tenants). usage: gated.sh <rsi_min2 args...>
PY=$HOME/miniconda3/envs/eps_bridge/bin/python
cd $HOME/rsi_collapse
for try in 1 2 3 4 5 6; do
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 2)" -ge 6000 ]; do sleep 60; done
  $PY rsi_min2.py --out results "$@" >> runs_2.log 2>&1; rc=$?
  echo "EXIT $rc try$try $* $(date +%T)" >> exits2.log
  [ $rc -eq 0 ] && break
  sleep 300
done
echo "GATED_DONE $*" >> exits2.log
