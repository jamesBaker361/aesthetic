#!/bin/bash
# scripts/uc_seeds.sh with stricter auto-k for the cheap methods: SAeUron's searched tau keeps ~6-14 latents per
# concept, the cheap methods' auto-k ~1-2, and most of the UA gap is on the concepts where SAeUron keeps many. Per
# setting, ESSI / OSP / adaptive (auto gamma, all four blocks, one job per rule x block):
#   min3     --auto_k_min_k 3      the search never keeps fewer than 3 latents (frac 0.95 as before)
#   min5     --auto_k_min_k 5      ... fewer than 5
#   f0.99    --auto_k_frac 0.99    the kept latents' probe must reach 99% of the all-latent one (was 95%)
# min k 1 at frac 0.95 is uc_seeds.sh's run. Same 5 eval seeds / base copies / --per_seed / probe thresholds (auto gamma
# 0.05, auto alpha 0.95) and the same out_dirs: the discovery codes, unedited images and base copies are reused; the
# new latent sets get k_metric accuracy_min3 / accuracy_min5 / accuracy_f0.99, so their images, auto gamma / alpha
# and table rows are their own. SAeUron isn't rerun (its tau is searched, not auto-k): compare with uc_seeds.sh's.
# Each setting writes its own tables: $OUTPUTS_{setting}.
# Run from the repo root on the cluster: bash scripts/uc_seeds_autok.sh
#   DRY=1           only print the commands
#   SETTINGS=...    default "min3 min5 f0.99"
#   SEEDS=...       eval seeds (default all five)
#   RUNNER=...      the slurm wrapper (default runpygpu_chip.sh)

RUNNER=${RUNNER:-runpygpu_chip.sh}
SETTINGS=${SETTINGS:-"min3 min5 f0.99"}
SEEDS=${SEEDS:-"188 288 588 688 888"}
CLS_DIR=UnlearnCanvas/ckpts/cls_model_sdxl
OUTPUTS=evaluation/outputs_sdxlcls_ucbase_seeds5
ROOT=inject_uc
RUN=evaluation/uc_auto
CACHE=evaluation/uc/cache
BLOCKS="down_blocks.2.attentions.1 mid_block.attentions.0 up_blocks.0.attentions.0 up_blocks.0.attentions.1"

# as scripts/uc_seeds.sh
COMMON="--cache_dir $CACHE --object_discover_prompt_file prompt_dir/dream_prompts.txt --discover_seeds 0 \
  --target_styles --object_mask_methods sam --style_mask_methods --eval_scope all --eval_seeds $SEEDS \
  --n_random_controls 0 --inject_value checkpoint_mean --disable_clip --per_seed"
CKPTS="--style_ckpt $CLS_DIR/style_sdxl.pth --class_ckpt $CLS_DIR/class_sdxl.pth --tag sdxlcls"
BASES="--strength_list --base_prompt_file prompt_dir/base_prompts_uc.txt --base_subject_file prompt_dir/base_subjects_uc.txt \
  --base_cache_dir evaluation/uc/cache_ucbase --inject_root $ROOT --base_seeds 5"
AUTO="--inject_auto_strength --inject_strength_target 0.95 --inject_neg_gamma"
SPARSE="--osp_filter 50 --osp_max_k 8 --osp_time_limit 60 --adaptive_k_max 64"   # uc_sparse_probing.sh's

setting_args() {  # setting_args SETTING -> the auto-k flags
  case $1 in
    min*) echo "--auto_k_min_k ${1#min}" ;;
    f*)   echo "--auto_k_frac ${1#f}" ;;
    *)    echo "!! unknown setting $1" >&2; exit 1 ;;
  esac
}

if [ -z "$DRY" ]; then
  for f in $CLS_DIR/style_sdxl.pth $CLS_DIR/class_sdxl.pth; do
    [ -f "$f" ] || { echo "!! $f missing - run train_uc_classifier_sdxl.py first"; exit 1; }
  done
  for rule in saeuron_masked osp adaptive; do
    ls $RUN/${rule}_all_autok_accuracy_autog/features/*.json >/dev/null 2>&1 || \
      { echo "!! no features in $RUN/${rule}_all_autok_accuracy_autog - run scripts/uc_priority.sh first"; exit 1; }
  done
fi

mkdir -p slurm_chip/seeds_autok
submit() {  # submit NAME ARGS...
  local name=$1; shift
  echo "$name: $*"
  [ -n "$DRY" ] && return
  sbatch -J seeds_k --out=slurm_chip/seeds_autok/$name.out --err=slurm_chip/seeds_autok/$name.err \
    $RUNNER evaluate_unlearncanvas.py "$@"
}

for s in $SETTINGS; do
  K=$(setting_args $s) || exit 1
  for block in $BLOCKS; do
    for rule in saeuron_masked osp adaptive; do
      extra=; [ "$rule" = saeuron_masked ] || extra=$SPARSE
      submit ${rule}__${s}__${block//./_} --out_dir $RUN/${rule}_all_autok_accuracy_autog $COMMON $CKPTS \
        --outputs_dir ${OUTPUTS}_$s $BASES $AUTO --rules $rule $extra --auto_k --auto_k_metric accuracy $K \
        --auto_gamma --remove_mode saeuron --block_list $block
    done
  done
done
