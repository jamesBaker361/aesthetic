#!/bin/bash
# Two follow-ups to scripts/uc_seeds.sh, on the same 5 eval seeds / base copies / --per_seed, into one table set ($OUTPUTS,
# rows told apart by out_dir / k_metric / strength):
#   1. fixed insertion alpha: ESSI / OSP / adaptive (auto-k, auto gamma) and SAeUron searched, each also injected at
#      alpha (--strength_list) 1, 5, 10, 32 - no auto-alpha probe. Same out_dirs as uc_seeds.sh, so the latents, gamma,
#      removal images and auto / -gamma insertion are cached; only the fixed-alpha insertion images are new. Their rows
#      have the plain k_metric ("accuracy"; SAeUron searched "single") and strength = alpha.
#   2. SAeUron with auto-k instead of its search: SAeUron's ranking (score on unmasked image means) and patch mask, k by
#      auto-k on accuracy at --auto_k_frac 0.99 (k_metric accuracy_f0.99), auto gamma / auto alpha / alpha = -gamma as the
#      cheap methods, plus the fixed alphas. Compare with uc_seeds.sh's SAeUron searched and uc_seeds_saeuron_tau.sh.
# One job per method x block (20). Discovery codes, unedited answer images and base copies are reused (cache dirs).
# Run from the repo root on the cluster: bash scripts/uc_seeds_alpha.sh
#   DRY=1        only print the commands
#   ALPHAS=...   default "1 5 10 32"
#   NAMES=...    only these jobs (their log names, e.g. "dim_autog__up_blocks_0_attentions_0"), to resubmit some
#   ONLY=...     fixed (part 1) or saeuron_f (part 2); default both
#   SEEDS=...    eval seeds (default all five)
#   RUNNER=...   the slurm wrapper (default runpygpu_chip.sh)
#   OUTPUTS=...  table set (default evaluation/outputs_sdxlcls_ucbase_seeds5_alpha). Insertion rows are replaced per
#                method x block, not per alpha: other ALPHAS need their own OUTPUTS or the old alphas' rows go
#   BLOCKS=...   default all four
#   LOGS=...     log dir under slurm_chip/ (default seeds_alpha)

RUNNER=${RUNNER:-runpygpu_chip.sh}
ALPHAS=${ALPHAS:-"1 5 10 32"}
SEEDS=${SEEDS:-"188 288 588 688 888"}
CLS_DIR=UnlearnCanvas/ckpts/cls_model_sdxl
OUTPUTS=${OUTPUTS:-evaluation/outputs_sdxlcls_ucbase_seeds5_alpha}
ROOT=inject_uc
RUN=evaluation/uc_auto
CACHE=evaluation/uc/cache
BLOCKS=${BLOCKS:-"down_blocks.2.attentions.1 mid_block.attentions.0 up_blocks.0.attentions.0 up_blocks.0.attentions.1"}
LOGS=${LOGS:-seeds_alpha}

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

mkdir -p slurm_chip/$LOGS
submit() {  # submit NAME ARGS...
  local name=$1; shift
  [ -n "$NAMES" ] && [[ " $NAMES " != *" $name "* ]] && return
  echo "$name: $*"
  [ -n "$DRY" ] && return
  sbatch -J seeds_alpha --out=slurm_chip/$LOGS/$name.out --err=slurm_chip/$LOGS/$name.err \
    $RUNNER evaluate_unlearncanvas.py "$@"
}

for block in $BLOCKS; do
  if [ -z "$ONLY" ] || [ "$ONLY" = fixed ]; then
    for rule in saeuron_masked osp adaptive; do
      extra=; [ "$rule" = saeuron_masked ] || extra=$SPARSE
      submit ${rule}__${block//./_} --out_dir $RUN/${rule}_all_autok_accuracy_autog $COMMON $TEST $AUTO --rules $rule \
        $extra --auto_k --auto_k_metric accuracy --auto_gamma --remove_mode saeuron --block_list $block
    done
    name=saeuron_all_searched_toptau_${block//./_}
    submit $name --out_dir $RUN/$name $COMMON $TEST $AUTO --rules saeuron --saeuron_search_dir $RUN/saeuron_search \
      --saeuron_block best_score --remove_mode saeuron --saeuron_mask --block_list $block
  fi
  if [ -z "$ONLY" ] || [ "$ONLY" = saeuron_f ]; then
    submit saeuron_f0.99__${block//./_} --out_dir $RUN/saeuron_all_autok_accuracy_autog $COMMON $TEST $AUTO \
      --rules saeuron --saeuron_mask --remove_mode saeuron --auto_k --auto_k_metric accuracy --auto_k_frac 0.99 \
      --auto_gamma --block_list $block
  fi
done
