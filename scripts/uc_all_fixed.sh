#!/bin/bash
# Every hardcoded strength for SAE features, neurons and DiM, so they can be compared at the same alpha / gamma
# (the *_allfixed_* tables of uc_raw_comparison.ipynb). What this adds to what's already run:
#   removal    fixed gammas on every eval seed, every method (SAE ESSI / OSP / adaptive / SAeUron tau 1 3 5, the same on
#              neurons, DiM; scripts/uc_fixed_gamma_raw.sh), down.2.1:
#                seed 188, gamma 0 .. -50: done (uc_fixed_gamma_raw.sh; SAE tau 3/5 resubmitted by hand) - skipped
#                seed 188, gamma -64 .. -512: neurons / DiM done (uc_big_scale_raw.sh) - the SAE methods here
#                other seeds: everything, one job per method x seed x gamma set, out_dirs ..._fixedg_s$seed and
#                ..._fixedg_big_s$seed (own out_dirs: jobs sharing one would race on its fid_distances.json; the table
#                replaces rows per out_dir, not per seed) -> the same tables as seed 188 (_fixedg, _fixedg_big)
#   insertion  5 eval seeds:
#                SAE ESSI / OSP / adaptive / SAeUron searched at alpha 64 .. 512, down.2.1 (uc_seeds_alpha.sh)
#                  -> evaluation/outputs_sdxlcls_ucbase_seeds5_alpha_big
#                SAE SAeUron tau 1 / 3 / 5 at alpha 1 5 10 32 (all four blocks) and 64 .. 512 (down.2.1)
#                  (uc_seeds_saeuron_tau.sh) -> evaluation/outputs_sdxlcls_ucbase_seeds5_saeuron_tau_alpha
# Removal: 13 methods x (4 seeds x 2 gamma sets + seed 188's big one for the 6 SAE ones) = 110 jobs on the heavy GPU
# wrapper, ~1-1.5 days each (6 gammas x 20 objects x 1000 images per seed). Insertion: 4 + 12 jobs.
# Run from the repo root on the cluster: bash scripts/uc_all_fixed.sh
#   DRY=1        only print the commands
#   ONLY=...     remove or inject (default both)
#   SEEDS=...    removal seeds besides 188 (default "288 588 688 888")
#   SKIP188=1    don't submit seed 188's SAE big-gamma jobs

SEEDS=${SEEDS:-"288 588 688 888"}
BLOCK=down_blocks.2.attentions.1
SMALL="0 -1 -5 -10 -20 -50"
BIG="-64 -128 -256 -512"
BIG_ALPHAS="64 128 256 512"

if [ -z "$ONLY" ] || [ "$ONLY" = remove ]; then
  [ -n "$SKIP188" ] || GAMMAS="$BIG" SEEDS=188 BLOCKS=$BLOCK ONLY=sae TAUS="1 3 5" SUFFIX=_big \
    OUTPUTS=evaluation/outputs_sdxlcls_ucbase_fixedg_big DRY=$DRY bash scripts/uc_fixed_gamma_raw.sh
  for seed in $SEEDS; do
    GAMMAS="$SMALL" SEEDS=$seed BLOCKS=$BLOCK TAUS="1 3 5" SUFFIX=_s$seed \
      OUTPUTS=evaluation/outputs_sdxlcls_ucbase_fixedg DRY=$DRY bash scripts/uc_fixed_gamma_raw.sh
    GAMMAS="$BIG" SEEDS=$seed BLOCKS=$BLOCK TAUS="1 3 5" SUFFIX=_big_s$seed \
      OUTPUTS=evaluation/outputs_sdxlcls_ucbase_fixedg_big DRY=$DRY bash scripts/uc_fixed_gamma_raw.sh
  done
fi

if [ -z "$ONLY" ] || [ "$ONLY" = inject ]; then
  ALPHAS="$BIG_ALPHAS" ONLY=fixed BLOCKS=$BLOCK OUTPUTS=evaluation/outputs_sdxlcls_ucbase_seeds5_alpha_big \
    LOGS=seeds_alpha_big DRY=$DRY bash scripts/uc_seeds_alpha.sh
  TAU_OUT=evaluation/outputs_sdxlcls_ucbase_seeds5_saeuron_tau_alpha
  ALPHAS="1 5 10 32 $BIG_ALPHAS" BLOCKS=$BLOCK OUTPUTS=$TAU_OUT LOGS=seeds_saeuron_tau_alpha DRY=$DRY \
    bash scripts/uc_seeds_saeuron_tau.sh
  ALPHAS="1 5 10 32" BLOCKS="mid_block.attentions.0 up_blocks.0.attentions.0 up_blocks.0.attentions.1" OUTPUTS=$TAU_OUT \
    LOGS=seeds_saeuron_tau_alpha DRY=$DRY bash scripts/uc_seeds_saeuron_tau.sh
fi
