#!/usr/bin/env bash
set -euo pipefail
: "${CONFIG:?Set CONFIG to the absolute path of your configuration file}"
source "$CONFIG"
mode=${1:?Use intens_p, uniform, rarity, rarity_only, error_weighted, or eval}
train_init=${TRAIN_INIT:-checkpoint}
case "$train_init" in
  checkpoint|scratch) ;;
  *) echo "Unknown TRAIN_INIT: $train_init" >&2; exit 1 ;;
esac
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT/runs"
[[ -r "$DATASET" && -r "$OUT/split.npy" && -r "$OUT/rarity_counts.npz" ]] || { echo 'Missing dataset, split or rarity table' >&2; exit 1; }
if [[ "$train_init" == checkpoint && ! -r ${INITIAL_CKPT:-} ]]; then
  echo 'Missing initial checkpoint' >&2
  exit 1
fi
[[ "$MAX_STEPS" -gt 0 && "$CHECKPOINT_EVERY" -gt 0 && $((MAX_STEPS % CHECKPOINT_EVERY)) -eq 0 ]] || { echo 'MAX_STEPS must be a positive multiple of CHECKPOINT_EVERY' >&2; exit 1; }
common=(
 --project_name "$OUT/runs" --dataset_pth "$DATASET" --split_mask_pth "$OUT/split.npy"
 --train_regime pre-training --train_objective mask_mz_hot --dformat A --model DreaMS
 --frac_masks 0.3 --mask_peaks --hot_mz_bin_size 0.05 --max_peaks_n 60 --prec_intens 1.1
 --ff_peak_depth 1 --ff_fourier_depth 5 --ff_fourier_d 512 --ff_out_depth 1
 --n_layers 7 --n_heads 8 --d_peak 44 --d_fourier 980 --fourier_strategy lin_float_int
 --no_transformer_bias --pre_norm --graphormer_mz_diffs --attn_mech dot-product
 --dropout 0.1 --att_dropout 0.1 --residual_dropout 0.1 --ff_dropout 0.1
 --focal_loss_gamma 5 --ret_order_loss_w 0.2 --weight_decay 0 --train_precision 32
 --mz_shift_aug_p 0.2 --mz_shift_aug_max 50 --batch_size "$BATCH_SIZE"
 --lr "$LR" --n_warmup_steps "$WARMUP_STEPS" --seed "$SEED" --num_workers_data "$WORKERS"
 --rarity_table_pth "$OUT/rarity_counts.npz" --rarity_alpha 0.5 --rarity_max_weight 10
 --max_steps "$MAX_STEPS" --max_epochs 3000 --checkpoint_every_n_steps "$CHECKPOINT_EVERY"
 --save_top_k 0 --log_every_n_steps 10 --no_wandb --no_val
)
if [[ "$mode" == eval ]]; then
  name=${2:?Use initial, intens_p, uniform, rarity, rarity_only, or error_weighted}
  eval_tag=${EVAL_TAG:-}
  [[ "$eval_tag" =~ ^[a-zA-Z0-9_]*$ ]] || { echo 'EVAL_TAG must contain only letters, numbers or underscores' >&2; exit 1; }
  case "$name" in
    initial) checkpoint=${INITIAL_CKPT:?Set INITIAL_CKPT to evaluate the published checkpoint} ;;
    intens_p|uniform|rarity|rarity_only|error_weighted) checkpoint="$OUT/runs/$name/last.ckpt" ;;
    *) echo 'Unknown evaluation checkpoint' >&2; exit 1 ;;
  esac
  [[ -r "$checkpoint" ]] || { echo "Missing $checkpoint" >&2; exit 1; }
  eval_name="eval_${name}${eval_tag}"
  [[ ! -e "$OUT/runs/$eval_name/evaluation.json" ]] || { echo "Evaluation already exists: $eval_name" >&2; exit 1; }
  if [[ -n ${EVAL_EXPECTED_STEP:-} ]]; then
    python - "$checkpoint" "$EVAL_EXPECTED_STEP" <<'PY'
import sys

import torch

path, expected = sys.argv[1:]
checkpoint = torch.load(path, map_location='cpu', weights_only=False)
step = checkpoint.get('global_step')
if step != int(expected):
    raise ValueError(f'{path} is at step {step}, expected {expected}.')
print(f'Verified evaluation checkpoint at step {step}.', flush=True)
PY
  fi
  eval_options=(--eval_only --eval_max_batches "$EVAL_BATCHES")
  if [[ ${EVAL_FREQUENCY_BANDS:-0} == 1 ]]; then eval_options+=(--eval_frequency_bands); fi
  python -m dreams.training.train "${common[@]}" --job_key "$eval_name" --run_name "$eval_name" \
    --num_devices 1 --pre_trained_pth "$checkpoint" "${eval_options[@]}"
elif [[ "$mode" =~ ^(intens_p|uniform|rarity|rarity_only|error_weighted)$ ]]; then
  extra=(--mask_intens_strategy "$mode")
  if [[ "$mode" == error_weighted ]]; then
    extra+=(--error_mask_warmup_steps "${ERROR_MASK_WARMUP_STEPS:-5000}"
      --error_mask_refresh_steps "${ERROR_MASK_REFRESH_STEPS:-500}")
  fi
  if [[ ${RESUME:-0} == 1 ]]; then
    checkpoint="$OUT/runs/$mode/last.ckpt"
    if [[ ! -e "$checkpoint" && -n ${RESUME_INPUT_DIR:-} ]]; then
      checkpoint="$RESUME_INPUT_DIR/$mode.ckpt"
    fi
    [[ -r "$checkpoint" ]] || { echo "No checkpoint to resume at $checkpoint" >&2; exit 1; }
    extra+=(--resume_ckpt_pth "$checkpoint")
  elif [[ -e "$OUT/runs/$mode/last.ckpt" ]]; then
    echo 'Run already exists. Set RESUME=1 or choose a new output directory.' >&2; exit 1
  fi
  if [[ "$train_init" == checkpoint ]]; then
    extra+=(--pre_trained_pth "$INITIAL_CKPT")
  else
    python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in the GPU job"'
  fi
  python -m dreams.training.train "${common[@]}" --job_key "$mode" --run_name "$mode" \
    --num_devices "$GPUS" "${extra[@]}"
else
  echo "Unknown mode: $mode" >&2; exit 1
fi
