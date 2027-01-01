#!/bin/bash
# SAeUron without its search: its own latent ranking (SAeUron score) and patch mask (--saeuron_mask), but tau hardcoded
# to 1, 3, 5 instead of searched, and gamma / alpha by the cheap methods' probes (auto gamma 0.05, auto alpha 0.95,
# alpha = -gamma) instead of searched. So: is SAeUron's edge its ranking, or its search? Compare with uc_seeds.sh's
# SAeUron searched (same ranking and mask, searched tau x gamma) and ESSI / OSP / adaptive (auto-k).
# Same 5 eval seeds / base copies / --per_seed as uc_seeds.sh; the discovery codes, unedited images and base copies are
# reused (cache dirs). One out_dir per tau (k_metric is "single" for every fixed tau, so they can't share one), one job
# per tau x block. All write to one table set: $OUTPUTS (rows told apart by out_dir).
# RULE=saeuron_masked: the same with ESSI's ranking (SAeUron's score on the SAM-masked image means, not the whole image)
# - everything else equal (tau, SAeUron's patch mask, auto gamma / alpha), so saeuron vs saeuron_masked at each tau is the
# SAM mask's effect on the ranking alone. Its own out_dirs ({RULE}_all_tau{tau}_autog), same tables.
# Run from the repo root on the cluster: bash scripts/uc_seeds_saeuron_tau.sh
#   DRY=1        only print the commands
#   RULE=...     saeuron (default) or saeuron_masked
#   TAUS=...     default "1 3 5"
#   SEEDS=...    eval seeds (default all five)
#   RUNNER=...   the slurm wrapper (default runpygpu_chip.sh)
#   ALPHAS=...   fixed insertion alphas (--strength_list, as uc_seeds_alpha.sh; default none)
#   OUTPUTS=...  table set (default evaluation/outputs_sdxlcls_ucbase_seeds5_saeuron_tau); with ALPHAS give a new one,
#                since insertion rows are replaced per method x block
#   BLOCKS=...   default all four
#   LOGS=...     log dir under slurm_chip/ (default seeds_saeuron_tau)
#   NAMES=...    only these jobs (their log names, e.g. "saeuron__tau1__mid_block_attentions_0"), to resubmit some

RUNNER=${RUNNER:-runpygpu_chip.sh}
RULE=${RULE:-saeuron}
TAUS=${TAUS:-"1 3 5"}
SEEDS=${SEEDS:-"188 288 588 688 888"}
CLS_DIR=UnlearnCanvas/ckpts/cls_model_sdxl
ALPHAS=${ALPHAS:-}
OUTPUTS=${OUTPUTS:-evaluation/outputs_sdxlcls_ucbase_seeds5_saeuron_tau}
ROOT=inject_uc
RUN=evaluation/uc_auto
CACHE=evaluation/uc/cache
BLOCKS=${BLOCKS:-"down_blocks.2.attentions.1 mid_block.attentions.0 up_blocks.0.attentions.0 up_blocks.0.attentions.1"}
LOGS=${LOGS:-seeds_saeuron_tau}

# as scripts/uc_seeds.sh
COMMON="--cache_dir $CACHE --object_discover_prompt_file prompt_dir/dream_prompts.txt --discover_seeds 0 \
  --target_styles --object_mask_methods sam --style_mask_methods --eval_scope all --eval_seeds $SEEDS \
  --n_random_controls 0 --inject_value checkpoint_mean --disable_clip --per_seed"
CKPTS="--style_ckpt $CLS_DIR/style_sdxl.pth --class_ckpt $CLS_DIR/class_sdxl.pth --tag sdxlcls"
TEST="$CKPTS --outputs_dir $OUTPUTS --strength_list $ALPHAS \
  --base_prompt_file prompt_dir/base_prompts_uc.txt --base_subject_file prompt_dir/base_subjects_uc.txt \
  --base_cache_dir evaluation/uc/cache_ucbase --inject_root $ROOT --base_seeds 5"
AUTO="--inject_auto_strength --inject_strength_target 0.95 --inject_neg_gamma"

if [ -z "$DRY" ]; then
  for f in $CLS_DIR/style_sdxl.pth $CLS_DIR/class_sdxl.pth; do
    [ -f "$f" ] || { echo "!! $f missing - run train_uc_classifier_sdxl.py first"; exit 1; }
  done
fi

mkdir -p slurm_chip/$LOGS
submit() {  # submit NAME ARGS...
  local name=$1; shift
  [ -n "$NAMES" ] && [[ " $NAMES " != *" $name "* ]] && return
  echo "$name: $*"
  [ -n "$DRY" ] && return
  sbatch -J seeds_tau --out=slurm_chip/$LOGS/$name.out --err=slurm_chip/$LOGS/$name.err \
    $RUNNER evaluate_unlearncanvas.py "$@"
}

for tau in $TAUS; do
  for block in $BLOCKS; do
    submit ${RULE}__tau${tau}__${block//./_} --out_dir $RUN/${RULE}_all_tau${tau}_autog $COMMON $TEST $AUTO \
      --rules $RULE --saeuron_tau $tau --saeuron_mask --remove_mode saeuron --auto_gamma --block_list $block
  done
done
