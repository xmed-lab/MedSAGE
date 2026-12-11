#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
data="${DATA_ROOT:-$root/data}"
out="${OUTPUT_ROOT:-$root/outputs}"
python -m scripts.train_center_surround_rl \
    --data "${SAMPLER_TRAIN:-$data/sampler_train.jsonl}" \
    --medev-checkpoint "${REWARD_READER:-$root/weights/medsage-reader.safetensors}" \
    --clip-model "${CLIP_MODEL:-openai/clip-vit-large-patch14-336}" \
    --output-dir "${SAMPLER_OUTPUT:-$out/sampler}" --cache-dir "$out/clip_cache" \
    --candidate-mode 1fps_uniform --candidate-cap 40000 --uniform-pool-size 4096 \
    --num-centers 64 --center-nms-radius 32 --local-radius 64 \
    --time-prior-mode qtr_mixed --qtr-padding 8 --qtr-padding-ratio 0.05 \
    --qtr-fallback-ratio 0.15 --num-generations 8 --hit-tolerance-seconds 0.5 \
    --max-steps 600 --save-steps 100 --learning-rate 1e-4 --seed "${SAMPLER_SEED:-42}"
