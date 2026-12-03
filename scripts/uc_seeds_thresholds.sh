#!/bin/bash
# scripts/uc_seeds.sh at looser probe thresholds than its 0.95: for each T in $THRESHOLDS,
#   auto gamma   the weakest gamma after which at most 1 - T of the held-out mask patches stay positive
#                (--auto_gamma_target 1 - T; uc_seeds.sh's 0.05 is T = 0.95), removal + insertion at alpha = -gamma
#   auto alpha   the weakest alpha after which at least T of the injected patches look like the concept
#                (--inject_strength_target T)
# for ESSI / OSP / adaptive (same auto-k sets, all four blocks, one job per rule x block), and SAeUron's searched
# tau / gamma (one job per block): its removal and alpha = -gamma are uc_seeds.sh's (cached), only auto alpha is new.
# Same 5 eval seeds / base copies / --per_seed as uc_seeds.sh, same out_dirs (features, caches and the unedited
# images are reused; each T's removal images go to their own autog{1 - T}/ folders, new alphas to s{alpha}/). Each T writes its own
# tables: $OUTPUTS_t{T} - the insertion rows are replaced per subject x method x block, whatever the threshold.
# New work: the probe searches (cheap) and the edits at the new gamma / alpha - for the auto-k rules a full answer
# set per edit, about as long as uc_seeds.sh's per-block jobs.
# Run from the repo root on the cluster: bash scripts/uc_seeds_thresholds.sh
#   DRY=1            only print the commands
#   THRESHOLDS=...   default "0.5 0.75"
#   SEEDS=...        eval seeds (default all five, as uc_seeds.sh; e.g. SEEDS=188 for a quick look)
#   ONLY=autok       only ESSI / OSP / adaptive (ONLY=saeuron: only SAeUron)
#   RUNNER=...       the slurm wrapper (default runpygpu_chip.sh)

RUNNER=${RUNNER:-runpygpu_chip.sh}
THRESHOLDS=${THRESHOLDS:-"0.5 0.75"}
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
SPARSE="--osp_filter 50 --osp_max_k 8 --osp_time_limit 60 --adaptive_k_max 64"   # uc_sparse_probing.sh's

if [ -z "$DRY" ]; then
  for f in $CLS_DIR/style_sdxl.pth $CLS_DIR/class_sdxl.pth; do
    [ -f "$f" ] || { echo "!! $f missing - run train_uc_classifier_sdxl.py first"; exit 1; }
  done
  for rule in saeuron_masked osp adaptive; do
    ls $RUN/${rule}_all_autok_accuracy_autog/features/*.json >/dev/null 2>&1 || \
      { echo "!! no features in $RUN/${rule}_all_autok_accuracy_autog - run scripts/uc_priority.sh first"; exit 1; }
  done
fi

mkdir -p slurm_chip/seeds_thresholds
submit() {  # submit NAME ARGS...
  local name=$1; shift
  echo "$name: $*"
  [ -n "$DRY" ] && return
  sbatch -J seeds_t --out=slurm_chip/seeds_thresholds/$name.out --err=slurm_chip/seeds_thresholds/$name.err \
    $RUNNER evaluate_unlearncanvas.py "$@"
}

for t in $THRESHOLDS; do
  gamma_target=$(python3 -c "print(f'{1 - $t:g}')")
  TEST="$CKPTS --outputs_dir ${OUTPUTS}_t$t $BASES --inject_auto_strength --inject_strength_target $t"
  for block in $BLOCKS; do
    if [ "$ONLY" != saeuron ]; then
      for rule in saeuron_masked osp adaptive; do
        extra=; [ "$rule" = saeuron_masked ] || extra=$SPARSE
        submit ${rule}__t${t}__${block//./_} --out_dir $RUN/${rule}_all_autok_accuracy_autog $COMMON $TEST \
          --inject_neg_gamma --rules $rule $extra --auto_k --auto_k_metric accuracy \
          --auto_gamma --auto_gamma_target $gamma_target --remove_mode saeuron --block_list $block
      done
    fi
    if [ "$ONLY" != autok ]; then
      name=saeuron_all_searched_toptau_${block//./_}
      submit saeuron__t${t}__${block//./_} --out_dir $RUN/$name $COMMON $TEST --inject_neg_gamma --rules saeuron \
        --saeuron_search_dir $RUN/saeuron_search --saeuron_block best_score --remove_mode saeuron --saeuron_mask \
        --block_list $block
    fi
  done
done
