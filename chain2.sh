#!/bin/sh
# step 2 (约定_第2步.md). usage: chain2.sh big1 S | big4 S | small S   (CUDA_VISIBLE_DEVICES pinned)
W=$1; S=$2
PY=$HOME/miniconda3/envs/eps_bridge/bin/python
cd $HOME/rsi_collapse
run() { $PY rsi_min2.py --out results --seed $S "$@" >> runs_2.log 2>&1; echo "EXIT $? $* s$S $(date +%T)" >> exits2.log; }
BIG="--d 384 --nl 6 --steps 20000 --gens 3"
case $W in
  big1) run --family mdlm --order rand --k 1 $BIG ;;
  big4) until grep -q '"gen": 0' results/mdlm_rand_k1_d384x6_st20000_s$S.jsonl 2>/dev/null; do sleep 60; done
        run --family mdlm --order rand --k 4 $BIG ;;
  small) run --family mdlm --order maxp --k 1 --steps 10000
         run --family mdlm --order maxp --k 4 --steps 10000
         run --family mdlm --order rand --k 4 --mix 0.2 --steps 10000
         run --family mdlm --order rand --k 4 --block 16 --steps 10000 ;;
esac
echo "DONE2 $W $S" >> exits2.log
