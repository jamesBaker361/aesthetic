#!/bin/bash
# Do we need the SAE? The same methods on the raw block activations instead of SAE features (raw_dictionaries.py),
# same 5 eval seeds / base copies / --per_seed / probe thresholds as scripts/uc_seeds.sh, into one table set ($OUTPUTS):
#   neurons   --sae_source neurons: the "latents" are the block's 1280 channels (split by sign, exact). ESSI / OSP /
#             adaptive (auto-k on accuracy, auto gamma) and SAeUron at tau 1 / 3 / 5 (its score + patch mask, auto
#             gamma) - as uc_seeds.sh and uc_seeds_saeuron_tau.sh on the SAE. SAeUron's tau x gamma search isn't rerun.
#   dim       --sae_source dim --rules dim: one difference-of-means direction per object (mean over its SAM-mask
#             patches - mean over its images' other patches). Removal at auto gamma (dim_autog), or gamma 0 = project
#             the above-average part out (dim_g0, no probe); insertion at alpha = -gamma, auto alpha and the fixed alphas.
# Every run also injects at the fixed alphas $ALPHAS (as uc_seeds_alpha.sh). The discovery images, SAM masks, unedited
# answer images and base copies are the SAE runs' (same --cache_dir); each source keeps its own discovery codes
# (discover/sparse_neurons, sparse_dim; neurons ~1280 values per patch, ~4 GB per block) and dictionary (discover/raw).
#   1. one --codes_only job per source (all four blocks: each entry's code file holds every block, so per-block jobs
#      can't write it in parallel)
#   2. then (afterok) one job per method x block
# Neuron jobs use $HEAVY (128 GB: dense codes); dim's codes are 20 values per patch.
# Run from the repo root on the cluster: bash scripts/uc_seeds_raw.sh
#   DRY=1        only print the commands
#   ONLY=...     neurons or dim (default both)
#   ALPHAS=...   default "1 5 10 32"
#   OUTPUTS=...  table set (default evaluation/outputs_sdxlcls_ucbase_seeds5_raw). Insertion rows are replaced per
#                method x block, not per alpha: other ALPHAS need their own OUTPUTS or the old alphas' rows go
#   NAMES=...    only these jobs (their log names, e.g. "dim_autog__up_blocks_0_attentions_0"), to resubmit some
#   RUNNER=...   the slurm wrapper for dim (default runpygpu_chip.sh)
#   HEAVY=...    the slurm wrapper for neurons (default runpygpu_chip_heavy.sh)

RUNNER=${RUNNER:-runpygpu_chip.sh}
HEAVY=${HEAVY:-runpygpu_chip_heavy.sh}
ALPHAS=${ALPHAS:-"1 5 10 32"}
SEEDS="188 288 588 688 888"
CLS_DIR=UnlearnCanvas/ckpts/cls_model_sdxl
OUTPUTS=${OUTPUTS:-evaluation/outputs_sdxlcls_ucbase_seeds5_raw}
ROOT=inject_uc
RUN=evaluation/uc_auto
CACHE=evaluation/uc/cache
BLOCKS="down_blocks.2.attentions.1 mid_block.attentions.0 up_blocks.0.attentions.0 up_blocks.0.attentions.1"

# as scripts/uc_seeds.sh, plus the fixed alphas
COMMON="--cache_dir $CACHE --object_discover_prompt_file prompt_dir/dream_prompts.txt --discover_seeds 0 \
  --target_styles --object_mask_methods sam --style_mask_methods --eval_scope all --eval_seeds $SEEDS \
  --n_random_controls 0 --inject_value checkpoint_mean --disable_clip --per_seed"
CKPTS="--style_ckpt $CLS_DIR/style_sdxl.pth --class_ckpt $CLS_DIR/class_sdxl.pth --tag sdxlcls"
TEST="$CKPTS --outputs_dir $OUTPUTS --strength_list $ALPHAS \
  --base_prompt_file prompt_dir/base_prompts_uc.txt --base_subject_file prompt_dir/base_subjects_uc.txt \
  --base_cache_dir evaluation/uc/cache_ucbase --inject_root $ROOT --base_seeds 5"
AUTO="--inject_auto_strength --inject_strength_target 0.95 --inject_neg_gamma"
SPARSE="--osp_filter 50 --osp_max_k 8 --osp_time_limit 60 --adaptive_k_max 64"   # uc_sparse_probing.sh's

if [ -z "$DRY" ]; then
  for f in $CLS_DIR/style_sdxl.pth $CLS_DIR/class_sdxl.pth; do
    [ -f "$f" ] || { echo "!! $f missing - run train_uc_classifier_sdxl.py first"; exit 1; }
  done
fi

mkdir -p slurm_chip/seeds_raw
ID=
submit() {  # submit NAME WRAPPER DEPENDENCIES ARGS... (DEPENDENCIES: a job id, or "" for none) -> $ID
  local name=$1 wrapper=$2 deps=$3; shift 3
  if [ -n "$NAMES" ] && [[ " $NAMES " != *" $name "* ]]; then ID=; return; fi  # not asked for: no job, no dependency
  echo "$name: $*"
  ID=dry_$name
  [ -n "$DRY" ] && return
  ID=$(sbatch --parsable -J seeds_raw ${deps:+--dependency=afterok:$deps} \
    --out=slurm_chip/seeds_raw/$name.out --err=slurm_chip/seeds_raw/$name.err \
    $wrapper evaluate_unlearncanvas.py "$@")
}

if [ -z "$ONLY" ] || [ "$ONLY" = neurons ]; then
  submit neurons__codes $HEAVY "" --out_dir $RUN/neurons_codes $COMMON --sae_source neurons --rules saeuron \
    --codes_only --block_list $BLOCKS
  PREP=$ID
  for block in $BLOCKS; do
    for rule in saeuron_masked osp adaptive; do
      extra=; [ "$rule" = saeuron_masked ] || extra=$SPARSE
      submit neurons_${rule}__${block//./_} $HEAVY "$PREP" --out_dir $RUN/neurons_${rule}_all_autok_accuracy_autog \
        $COMMON $TEST $AUTO --sae_source neurons --rules $rule $extra --auto_k --auto_k_metric accuracy --auto_gamma \
        --remove_mode saeuron --block_list $block
    done
    for tau in 1 3 5; do
      submit neurons_saeuron_tau${tau}__${block//./_} $HEAVY "$PREP" --out_dir $RUN/neurons_saeuron_all_tau${tau}_autog \
        $COMMON $TEST $AUTO --sae_source neurons --rules saeuron --saeuron_tau $tau --saeuron_mask \
        --remove_mode saeuron --auto_gamma --block_list $block
    done
  done
fi

if [ -z "$ONLY" ] || [ "$ONLY" = dim ]; then
  submit dim__codes $RUNNER "" --out_dir $RUN/dim_codes $COMMON --sae_source dim --rules dim --codes_only \
    --block_list $BLOCKS
  PREP=$ID
  for block in $BLOCKS; do
    submit dim_autog__${block//./_} $RUNNER "$PREP" --out_dir $RUN/dim_autog $COMMON $TEST $AUTO --sae_source dim \
      --rules dim --remove_mode saeuron --auto_gamma --block_list $block
    submit dim_g0__${block//./_} $RUNNER "$PREP" --out_dir $RUN/dim_g0 $COMMON $TEST \
      --inject_auto_strength --inject_strength_target 0.95 --sae_source dim --rules dim --remove_mode saeuron \
      --remove_scale 0 --block_list $block
  done
fi
