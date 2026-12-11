#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
data="${DATA_ROOT:-$root/data}"
out="${OUTPUT_ROOT:-$root/outputs}"
common=(--qwen-model "${QWEN_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
        --dino-model "${DINO_MODEL:-facebook/dinov3-convnext-large-pretrain-lvd1689m}"
        --dino-backend dinov3 --no-siglip --text-encoder none --frame-source gt_evidence
        --num-frames 64 --dino-topk-patches 16 --adapter-dim 1024 --adapter-heads 8
        --prefix-tokens 64 --weight-decay 0.01 --freeze-llm --seed 20260616)
launch=(torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" --module scripts.train_medev_evidence_adapter)
"${launch[@]}" "${common[@]}" --train-data "$data/stage1_train.jsonl" --val-data "$data/stage1_val.jsonl" \
    --out-dir "$out/reader_stage1" --feature-cache-dir "$out/dino_cache" --max-text-len 768 \
    --epochs 1 --batch-size 4 --grad-accum 2 --max-steps 320 --lr 2e-4 --warmup-ratio 0.03 \
    --eval-steps 80 --save-steps 160 --eval-batches 64 --num-workers 0
"${launch[@]}" "${common[@]}" --train-data "$data/stage2_train.jsonl" --val-data "$data/stage2_val.jsonl" \
    --init-checkpoint "$out/reader_stage1/latest.pt" --out-dir "$out/reader_stage2" \
    --feature-cache-dir "$out/reader_stage2/cache" --max-text-len 512 --epochs 2 \
    --batch-size 1 --grad-accum 4 --max-steps 900 --lr 1e-4 --warmup-ratio 0.05 \
    --train-dino --visual-lr 1e-6 --save-visual --no-feature-cache --llm-lora-r 16 \
    --llm-lora-alpha 32 --llm-lora-dropout 0.05 --qwen-lr 5e-5 \
    --eval-steps 100 --save-steps 300 --eval-batches 64 --num-workers 1
