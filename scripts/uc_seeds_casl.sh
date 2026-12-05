#!/bin/bash
# CASL-Steer on the 5 eval seeds, with the hyperparameters that gave the best EPR in the paper-replication runs
# (casl_faces.py / casl_faces.ipynb: unconditional SDXL-Turbo on CelebA-HQ, the paper's attribute pairs and EPR). Best
# stage-1 EPR with a real edit (mean |target change| >= MIN_TARGET 0.5): turbo_noise_mid_lr1e-3_lc3 at 5,000 steps -
#   block mid_block.attentions.0, Adam, lr 1e-3, 5,000 steps, lambda_clip 3, lambda_recon 1
# (the one higher EPR, lr 1e-2 at 1,000 steps, barely moves the target: |change| 0.2, fire rate 0.0002). Trained the
# paper's way as scripts/uc_casl_steer_all.sh (--casl_direction paper, same 1,000-image pool, top-1 latent); 1 denoising
# step as every UnlearnCanvas run (the faces runs used 4), so the unedited answer images are the other methods'.
# Per alpha in $ALPHAS (each its own rows): removal at -alpha on the answer set, insertion at +alpha on the base copies.
# Eval as scripts/uc_seeds.sh: seeds 188 288 588 688 888, --base_seeds 5, --per_seed. Tables -> $OUTPUTS.
# 4 jobs (5 objects each, sharing the out_dir), ~1-2.5 h of training per object.
# Run from the repo root on the cluster: bash scripts/uc_seeds_casl.sh
#   DRY=1        only print the commands
#   ALPHAS=...   default "1 32 64 96 128" (the faces runs' best alpha was mostly 1)
#   RUNNER=...   the slurm wrapper (default runpygpu_chip.sh)

RUNNER=${RUNNER:-runpygpu_chip.sh}
ALPHAS=${ALPHAS:-"1 32 64 96 128"}
SEEDS="188 288 588 688 888"
BLOCK=mid_block.attentions.0
LR=1e-3
STEPS=5000
CLS_DIR=UnlearnCanvas/ckpts/cls_model_sdxl
OUTPUTS=evaluation/outputs_sdxlcls_ucbase_seeds5_casl
ROOT=inject_uc
RUN=evaluation/uc_auto
CACHE=evaluation/uc/cache
OUT=$RUN/casl_steer_all_paper_adam_lr${LR}_s${STEPS}   # uc_casl_steer_all.sh's naming
SHARDS=("Architectures Bears Birds Butterfly Cats" "Dogs Fishes Flame Flowers Frogs"
        "Horses Human Jellyfish Rabbits Sandwiches" "Sea Statues Towers Trees Waterfalls")

# as scripts/uc_seeds.sh
COMMON="--cache_dir $CACHE --object_discover_prompt_file prompt_dir/dream_prompts.txt --discover_seeds 0 \
  --target_styles --object_mask_methods sam --style_mask_methods --eval_scope all --eval_seeds $SEEDS \
  --n_random_controls 0 --inject_value checkpoint_mean --disable_clip --per_seed"
CKPTS="--style_ckpt $CLS_DIR/style_sdxl.pth --class_ckpt $CLS_DIR/class_sdxl.pth --tag sdxlcls"
TEST="$CKPTS --outputs_dir $OUTPUTS --strength_list \
  --base_prompt_file prompt_dir/base_prompts_uc.txt --base_subject_file prompt_dir/base_subjects_uc.txt \
  --base_cache_dir evaluation/uc/cache_ucbase --inject_root $ROOT --base_seeds 5"
CASL="--rules casl_steer --casl_steer_k 1 --casl_direction paper --casl_optimizer adam --casl_lr $LR \
  --casl_steps $STEPS --casl_lambda_clip 3 --casl_lambda_recon 1 --casl_alpha $ALPHAS --block_list $BLOCK"

if [ -z "$DRY" ]; then
  for f in $CLS_DIR/style_sdxl.pth $CLS_DIR/class_sdxl.pth; do
    [ -f "$f" ] || { echo "!! $f missing - run train_uc_classifier_sdxl.py first"; exit 1; }
  done
fi

mkdir -p slurm_chip/seeds_casl
for i in "${!SHARDS[@]}"; do
  echo "casl shard $i: ${SHARDS[$i]}"
  [ -n "$DRY" ] && continue
  sbatch -J seeds_casl --out=slurm_chip/seeds_casl/shard$i.out --err=slurm_chip/seeds_casl/shard$i.err \
    $RUNNER evaluate_unlearncanvas.py --out_dir $OUT $COMMON $TEST $CASL --target_objects ${SHARDS[$i]}
done
