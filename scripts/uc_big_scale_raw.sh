#!/bin/bash
# Neurons and DiM only: much stronger edits, since many of their edits at alpha <= 32 / gamma >= -50 barely changed the
# image (auto gamma is capped at -50: --auto_gamma_min). A check, not the final protocol.
#   insertion  fixed alphas $SCALES on the 5 eval seeds (scripts/uc_seeds_raw.sh's jobs, same out_dirs: latents,
#              auto gamma, auto alpha and the removal images are cached, only the new insertion images are made)
#              -> evaluation/outputs_sdxlcls_ucbase_seeds5_raw_big (its own table set: insertion rows are replaced per
#              method x block, so writing into _seeds5_raw would drop the alpha 1/5/10/32 rows)
#   removal    fixed gammas -$SCALES, seed 188 (scripts/uc_fixed_gamma_raw.sh's jobs, out_dirs ..._fixedg_big)
#              -> evaluation/outputs_sdxlcls_ucbase_fixedg_big
# Run from the repo root on the cluster: bash scripts/uc_big_scale_raw.sh
#   DRY=1        only print the commands
#   ONLY=...     inject or remove (default both)
#   SCALES=...   default "64 128 256 512"
#   BLOCKS=...   default down_blocks.2.attentions.1 (any of the four)
#   SEEDS=...    removal seeds (default 188)

SCALES=${SCALES:-"64 128 256 512"}
BLOCKS=${BLOCKS:-down_blocks.2.attentions.1}
SEEDS=${SEEDS:-188}

if [ -z "$ONLY" ] || [ "$ONLY" = inject ]; then
  names=
  for block in $BLOCKS; do
    b=${block//./_}
    for job in neurons_saeuron_masked neurons_osp neurons_adaptive neurons_saeuron_tau1 neurons_saeuron_tau3 \
               neurons_saeuron_tau5 dim_autog; do
      names="$names ${job}__$b"
    done
  done
  ALPHAS="$SCALES" OUTPUTS=evaluation/outputs_sdxlcls_ucbase_seeds5_raw_big NAMES="$names" DRY=$DRY \
    bash scripts/uc_seeds_raw.sh
fi

if [ -z "$ONLY" ] || [ "$ONLY" = remove ]; then
  gammas=; for s in $SCALES; do gammas="$gammas -$s"; done
  for src in neurons dim; do
    GAMMAS="$gammas" SEEDS="$SEEDS" BLOCKS="$BLOCKS" ONLY=$src SUFFIX=_big \
      OUTPUTS=evaluation/outputs_sdxlcls_ucbase_fixedg_big DRY=$DRY bash scripts/uc_fixed_gamma_raw.sh
  done
fi
