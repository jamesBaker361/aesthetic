#!/bin/bash
# Removal at fixed gammas, SAE features vs raw activations: auto gamma stops at ~0 for most of DiM's objects (its probe
# already calls the concept gone, the classifier doesn't), so the auto-gamma runs of scripts/uc_seeds_raw.sh don't show
# what DiM / the neurons can do. Every method at the same gammas $GAMMAS, as a curve ((UA + IRA) / 2 against FID):
#   sae       ESSI / OSP / adaptive (auto-k on accuracy) and SAeUron at tau $TAUS (patch mask)
#   neurons   the same four on the block's channels (--sae_source neurons)
#   dim       the difference-of-means direction (--sae_source dim)
# The gammas aren't tuned per concept: compare whole curves, or pick one gamma per method on seed 188 and report it on
# the other seeds (SEEDS below) - not the best gamma of the seeds it's reported on.
# Out_dirs $RUN/..._fixedg (the auto-gamma ones would mix edits). The three SAE auto-k methods' are those of
# scripts/uc_fixed_gamma.sh, so its images are reused and only what it didn't finish is generated. The auto-gamma runs'
# features/ (latent sets) are copied in first, so the latents are exactly theirs. Removal only (--disable_inject).
# One job per method x block: 6 gammas x 20 objects x 1000 images = 120k images per seed, ~1.5 days - so one seed and
# down.2.1 by default, and no more than 2 seeds at 6 gammas in a 3-day job (a rerun continues from the cached images).
# All on $RUNNER: scoring this many images ran out of memory at 32 GB.
# Tables -> $OUTPUTS/uc_results.csv (remove_scale = gamma). Run scripts/uc_seeds_raw.sh first (codes, dictionaries).
# Run from the repo root on the cluster: bash scripts/uc_fixed_gamma_raw.sh
#   DRY=1        only print the commands
#   ONLY=...     sae, neurons or dim (default all)
#   GAMMAS=...   default "0 -1 -5 -10 -20 -50" (as uc_fixed_gamma.sh); at least two: a single one has another folder layout
#   SEEDS=...    default 188. To add seeds list the old ones too ("188 288"): a job rewrites its method x block's rows
#   BLOCKS=...   default down_blocks.2.attentions.1
#   TAUS=...     SAeUron taus (default 1; the auto-gamma runs of uc_seeds_saeuron_tau.sh / uc_seeds_raw.sh have 1 3 5)
#   NAMES=...    only these jobs (their log names, e.g. "dim__down_blocks_2_attentions_1"), to resubmit some
#   RUNNER=...   the slurm wrapper (default runpygpu_chip_heavy.sh)
#   OUTPUTS=...  table set (default evaluation/outputs_sdxlcls_ucbase_fixedg)
#   SUFFIX=...   appended to every out_dir (..._fixedg$SUFFIX), e.g. for other GAMMAS while these jobs still run

RUNNER=${RUNNER:-runpygpu_chip_heavy.sh}
GAMMAS=${GAMMAS:-"0 -1 -5 -10 -20 -50"}
SEEDS=${SEEDS:-188}
BLOCKS=${BLOCKS:-down_blocks.2.attentions.1}
CLS_DIR=UnlearnCanvas/ckpts/cls_model_sdxl
OUTPUTS=${OUTPUTS:-evaluation/outputs_sdxlcls_ucbase_fixedg}
SUFFIX=${SUFFIX:-}
TAUS=${TAUS:-1}
RUN=evaluation/uc_auto
CACHE=evaluation/uc/cache

[ "$(wc -w <<< "$GAMMAS")" -ge 2 ] || { echo "!! GAMMAS needs at least two values"; exit 1; }

# as scripts/uc_seeds_raw.sh, removal only
COMMON="--cache_dir $CACHE --object_discover_prompt_file prompt_dir/dream_prompts.txt --discover_seeds 0 \
  --target_styles --object_mask_methods sam --style_mask_methods --eval_scope all --eval_seeds $SEEDS \
  --n_random_controls 0 --inject_value checkpoint_mean --disable_clip --per_seed --disable_inject \
  --style_ckpt $CLS_DIR/style_sdxl.pth --class_ckpt $CLS_DIR/class_sdxl.pth --tag sdxlcls --outputs_dir $OUTPUTS \
  --remove_mode saeuron --remove_scale $GAMMAS"
SPARSE="--osp_filter 50 --osp_max_k 8 --osp_time_limit 60 --adaptive_k_max 64"   # uc_sparse_probing.sh's

if [ -z "$DRY" ]; then
  for f in $CLS_DIR/style_sdxl.pth $CLS_DIR/class_sdxl.pth; do
    [ -f "$f" ] || { echo "!! $f missing - run train_uc_classifier_sdxl.py first"; exit 1; }
  done
fi

mkdir -p slurm_chip/fixed_gamma_raw$SUFFIX
submit() {  # submit NAME OUT_DIR AUTOG_DIR ARGS... - one job per block; AUTOG_DIR: the auto-gamma run to take features/ from
  local method=$1 out=$RUN/$2$SUFFIX src=$RUN/$3 block name; shift 3
  for block in $BLOCKS; do
    name=${method}__${block//./_}
    [ -n "$NAMES" ] && [[ " $NAMES " != *" $name "* ]] && continue
    echo "$name: --out_dir $out $COMMON $* --block_list $block"
    [ -n "$DRY" ] && continue
    ls $src/features/*.json >/dev/null 2>&1 || { echo "!! no features in $src - skipped $name"; continue; }
    mkdir -p $out/features && cp -n $src/features/*.json $out/features/
    sbatch -J fixedg_raw --out=slurm_chip/fixed_gamma_raw$SUFFIX/$name.out --err=slurm_chip/fixed_gamma_raw$SUFFIX/$name.err \
      $RUNNER evaluate_unlearncanvas.py --out_dir $out $COMMON "$@" --block_list $block
  done
}

for source in sae neurons; do
  [ -z "$ONLY" ] || [ "$ONLY" = $source ] || continue
  pre=; src=; [ $source = neurons ] && { pre=neurons_; src="--sae_source neurons"; }
  for rule in saeuron_masked osp adaptive; do
    extra=; [ "$rule" = saeuron_masked ] || extra=$SPARSE
    submit ${source}_$rule ${pre}${rule}_all_autok_accuracy_fixedg ${pre}${rule}_all_autok_accuracy_autog \
      $src --rules $rule $extra --auto_k --auto_k_metric accuracy
  done
  for tau in $TAUS; do
    submit ${source}_saeuron_tau$tau ${pre}saeuron_all_tau${tau}_fixedg ${pre}saeuron_all_tau${tau}_autog \
      $src --rules saeuron --saeuron_tau $tau --saeuron_mask
  done
done
if [ -z "$ONLY" ] || [ "$ONLY" = dim ]; then
  submit dim dim_fixedg dim_autog --sae_source dim --rules dim
fi
