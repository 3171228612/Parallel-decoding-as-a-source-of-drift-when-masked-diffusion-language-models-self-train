# Parallel Decoding as a Source of Drift When Masked Diffusion Language Models Self-Train

Official code and measurement archive for:

> **Parallel decoding as a source of drift when masked diffusion language models self-train**  
> Wuyang Luan (Jilin University) and Junhui Li (Chongqing University)

## Overview

Masked diffusion language models accelerate inference by committing $k > 1$ tokens independently per denoising step. When generated outputs re-enter closed-loop training:

- **Fixed partitions vs. redrawn orders:** Under exact conditionals, a fixed decoding partition acts once (Proposition 2), whereas redrawn random orders can erode cross-token conditional total correlation every round (*dissolution*).
- **Value-dependent orders:** Sampled-confidence selection concentrates mass on high-probability modes even at $k = 1$ (Lemma 1), with $k > 1$ compounding degradation.
- **Empirical validation:** Verified across exact $L=8$ Markov chain enumeration, 5-generation $L=64$ synthetic Transformer loops, and 3-round LoRA self-training on LLaDA-8B-Instruct and Dream-7B on GSM8K.
- **Adaptive control:** Confidence-ordered entropy-bounded unmasking holds three-round LLaDA drift at the $k = 1$ level at the inference call budget of $k = 4$ (one run), whereas correctness filtering at $T = 0.7$ detects no $k$ effect under our LoRA recipe.

## Repository Structure

```text
.
├── exact_tiny.py            # Exact enumeration checks on L=7/8 hidden Markov models (Props. 1-2, Lemma 1)
├── exact_eb.py              # Exact enumeration helper for adaptive step rules
├── ratelaw.py               # Mutual-information decay rate law & synthetic sweeps
├── rsi_min.py / rsi_min2.py # Synthetic Transformer self-training loops (3.2M & larger capacity, AR vs. MDLM)
├── check_block.py           # Block/partition verification utilities
├── judge.py / judge2.py     # GSM8K answer extraction and exact scoring helpers
├── chain*.sh / gated.sh     # Reproducibility shell drivers for synthetic & baseline sweeps
├── llada/                   # LLaDA-8B-Instruct & Dream-7B self-training, probes, TC estimators, RFT & EB runs
│   ├── llada_rsi.py         # Core LLaDA/Dream generation, LoRA fine-tuning, probe NELBO & diversity evaluation
│   ├── diag8.py / gate7.py  # Diagnostics and correctness-filtered / adaptive gating runners
│   ├── chain3.sh .. chain8.sh
│   └── test_sampler_cpu.py  # CPU sanity check for sampler schedules
└── paper/
    ├── results.json         # Single source-of-truth measurement archive for all tables and figures
    ├── figs/                # Vector PDFs (and 350 dpi PNG graphical abstract)
    └── scripts/
        ├── figstyle.py      # Two-column typography and Nature editorial color palette
        ├── fig_mechanism.py # Conceptual operator diagram (Fig. 1)
        ├── figs.py          # Core figures from results.json (Figs. 2-5)
        ├── figs_extended.py # Extended figures & Graphical Abstract (Figs. 6-9, fig_ga)
        ├── tables.py        # LaTeX tables & numeric macros generated from results.json
        ├── collect.py       # Aggregates raw run outputs into results.json
        └── merge_local.py   # Idempotent merger for revision arms into results.json
```

## Reproducing Paper Figures and Tables

All quantitative figures and tables read directly from `paper/results.json`:

```bash
cd paper
python scripts/tables.py
python scripts/fig_mechanism.py
python scripts/figs.py
python scripts/figs_extended.py
```

Dependencies: Python >= 3.10, `numpy`, `matplotlib`, `pillow` (and `torch`, `transformers`, `peft`, `datasets` for running 7-8B self-training scripts under `llada/`).

## Citation

```bibtex
@article{luan2026paralleldecodingdrift,
  title   = {Parallel decoding as a source of drift when masked diffusion language models self-train},
  author  = {Luan, Wuyang and Li, Junhui},
  journal = {Applied Soft Computing},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

## License

This project is released under the MIT License (see `LICENSE`).
