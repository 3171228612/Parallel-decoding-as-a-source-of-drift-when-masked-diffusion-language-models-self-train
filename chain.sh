#!/bin/sh
# usage: chain.sh SEED   (run with CUDA_VISIBLE_DEVICES pinned)
# steps from the gen-0 pilot: AR 3000 (8000 overfits: train 1.285 vs test 1.484),
# MDLM 10000 (8000: NELBO gap 0.055, train = test, still improving over 3000)
S=$1
PY=$HOME/miniconda3/envs/eps_bridge/bin/python
cd $HOME/rsi_collapse
run() { $PY rsi_min.py --seed $S --out results "$@" || echo "FAILED $S $*"; }
run --family mdlm --order rand --k 1 --steps 10000
run --family mdlm --order rand --k 4 --steps 10000
run --family ar --steps 3000
run --family mdlm --order rand --k 2 --steps 10000
run --family mdlm --order rand --k 8 --steps 10000
run --family mdlm --order conf --k 4 --steps 10000
run --family mdlm --order conf --k 1 --steps 10000
echo "CHAIN_DONE $S"
