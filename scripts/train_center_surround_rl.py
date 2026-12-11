#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

METHOD_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(METHOD_ROOT))

from sampler.center_surround_policy import CenterSurroundPolicy, argmax_categorical, sample_categorical  # noqa: E402
from sampler.data_utils import (  # noqa: E402
    ClipFeatureStore,
    encode_texts,
    evidence_labels,
    evidence_probe_seconds,
    evidence_scores,
    fuse_scores_with_time_prior,
    qtr_mixed_scores,
    read_jsonl,
)
from sampler.medev_stage2_answerer import FrozenMedeVStage2Answerer  # noqa: E402
from scripts.weights import read_sampler_checkpoint

DEFAULT_CLIP = os.environ.get("CLIP_MODEL", "openai/clip-vit-large-patch14-336")
DEFAULT_DATA = METHOD_ROOT / "data/sampler_train.jsonl"
DEFAULT_OUT = METHOD_ROOT / "outputs/sampler"
DEFAULT_CACHE = METHOD_ROOT / "outputs/sampler/clip_cache_center_surround_uniform4096"


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / max(len(xs), 1)


def safe_row_type(row: dict[str, Any]) -> str:
    return "specific" if row.get("type") == "specific" and row.get("evidence_windows") else "general"


def row_text(row: dict[str, Any]) -> str:
    return row["question"] + "\n" + "\n".join(row.get("options", []))


def row_scaffold_key(row: dict[str, Any], args: argparse.Namespace) -> str:
    payload = {
        "id": row.get("id"),
        "video": row.get("video"),
        "text": row_text(row),
        "candidate_mode": args.candidate_mode,
        "candidate_frames": args.uniform_pool_size if args.candidate_mode == "1fps_uniform" else args.dense_candidate_frames,
        "candidate_cap": args.candidate_cap,
        "uniform_pool_size": args.uniform_pool_size,
        "num_centers": args.num_centers,
        "center_nms_radius": args.center_nms_radius,
        "local_radius": args.local_radius,
        "time_prior_mode": args.time_prior_mode,
        "time_prior_alpha": args.time_prior_alpha,
        "time_prior_single_radius": args.time_prior_single_radius,
        "time_prior_inside_weight": args.time_prior_inside_weight,
        "qtr_padding": args.qtr_padding,
        "qtr_padding_ratio": args.qtr_padding_ratio,
        "qtr_fallback_ratio": args.qtr_fallback_ratio,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def answer_reward(pred_letter: str | None, gold: str) -> float:
    return 1.0 if pred_letter is not None and pred_letter.upper() == str(gold).upper() else 0.0


def build_expanded_rows(rows: list[dict[str, Any]], specific_repeat: int, general_keep: float, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    expanded: list[dict[str, Any]] = []
    for row in rows:
        typ = safe_row_type(row)
        if typ == "specific":
            expanded.extend([row] * max(1, specific_repeat))
        elif general_keep >= 1.0 or rng.random() < general_keep:
            expanded.append(row)
    rng.shuffle(expanded)
    return expanded


def uniform_pool_from_data(data: dict[str, torch.Tensor], pool_size: int) -> torch.Tensor:
    n = int(data["frame_indices"].numel())
    if n <= 0:
        raise ValueError("empty candidate data")
    m = min(max(1, int(pool_size)), n)
    if n == m:
        return torch.arange(n, dtype=torch.long)
    return torch.tensor(np.linspace(0, n - 1, m, dtype=np.int64), dtype=torch.long)


def select_centers_by_score(
    scores_pool: torch.Tensor,
    num_centers: int,
    nms_radius: int,
) -> torch.Tensor:
    n = int(scores_pool.numel())
    if n <= 0:
        return torch.empty(0, dtype=torch.long)
    k = min(int(num_centers), n)
    order = torch.argsort(scores_pool.float(), descending=True).tolist()
    selected: list[int] = []
    for idx in order:
        if all(abs(idx - prev) > int(nms_radius) for prev in selected):
            selected.append(int(idx))
            if len(selected) >= k:
                break
    if len(selected) < k:
        seen = set(selected)
        for idx in order:
            if int(idx) not in seen:
                selected.append(int(idx))
                seen.add(int(idx))
                if len(selected) >= k:
                    break
    return torch.tensor(sorted(selected), dtype=torch.long)


def make_local_pools(num_pool: int, centers: torch.Tensor, radius: int) -> list[torch.Tensor]:
    pools: list[torch.Tensor] = []
    for center in centers.tolist():
        lo = max(0, int(center) - int(radius))
        hi = min(num_pool - 1, int(center) + int(radius))
        pools.append(torch.arange(lo, hi + 1, dtype=torch.long))
    return pools


def local_features(
    pool_idx: torch.Tensor,
    center_pos: int,
    scores_pool: torch.Tensor,
    frame_seconds_pool: torch.Tensor,
    center_rank: int,
    num_pool: int,
    radius: int,
    device: torch.device,
) -> torch.Tensor:
    idx = pool_idx.long()
    scores = scores_pool[idx].float()
    score_mean = scores_pool.float().mean()
    score_std = scores_pool.float().std(unbiased=False).clamp_min(1e-6)
    s_norm = (scores - score_mean) / score_std
    s_min = scores_pool.float().min()
    s_max = scores_pool.float().max()
    s_mm = (scores - s_min) / (s_max - s_min + 1e-6)
    rel_offset = (idx.float() - float(center_pos)) / max(float(radius), 1.0)
    abs_offset = rel_offset.abs()
    center_score = scores_pool[int(center_pos)].float()
    center_norm = ((center_score - score_mean) / score_std).expand_as(scores)
    center_rank_feat = torch.full_like(scores, float(center_rank) / 63.0 if center_rank >= 0 else 1.0)
    denom_t = (frame_seconds_pool.float().max() - frame_seconds_pool.float().min()).clamp_min(1e-6)
    time_pos = (frame_seconds_pool[idx].float() - frame_seconds_pool.float().min()) / denom_t
    local_rank = torch.argsort(torch.argsort(scores.float(), descending=True)).float() / max(float(idx.numel() - 1), 1.0)
    is_center = (idx == int(center_pos)).float()
    bias = torch.ones_like(scores)
    feats = torch.stack(
        [s_norm, s_mm, rel_offset, abs_offset, center_norm, center_rank_feat, time_pos, local_rank, is_center, bias],
        dim=1,
    )
    return feats.to(device)


def sample_one_subset(
    policy: CenterSurroundPolicy,
    centers: torch.Tensor,
    local_pools: list[torch.Tensor],
    scores_pool: torch.Tensor,
    frame_seconds_pool: torch.Tensor,
    num_pool: int,
    radius: int,
    temperature: float,
    device: torch.device,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    selected: list[int] = []
    logps: list[torch.Tensor] = []
    used: set[int] = set()
    duplicates = 0
    for rank, center_pos in enumerate(centers.tolist()):
        pool = local_pools[rank]
        feats = local_features(pool, int(center_pos), scores_pool, frame_seconds_pool, rank, num_pool, radius, device)
        logits = policy.logits(feats)
        if deterministic:
            local_choice, logp = argmax_categorical(logits)
        else:
            local_choice, logp = sample_categorical(logits, temperature=temperature)
        picked = int(pool[local_choice].item())
        if picked in used:
            duplicates += 1
            order = torch.argsort(logits.detach().float(), descending=True).cpu().tolist()
            replacement = None
            for cand_i in order:
                cand = int(pool[int(cand_i)].item())
                if cand not in used:
                    replacement = cand
                    local_choice = int(cand_i)
                    logp = torch.log_softmax(logits.float(), dim=0)[local_choice].to(logits.dtype)
                    break
            if replacement is not None:
                picked = replacement
        selected.append(picked)
        used.add(picked)
        logps.append(logp)

    # Fill any remaining duplicates with high-scored unused candidates so Qwen sees 64 unique frames when possible.
    if len(set(selected)) < len(selected):
        deduped: list[int] = []
        seen: set[int] = set()
        for x in selected:
            if x not in seen:
                deduped.append(x)
                seen.add(x)
        for idx in torch.argsort(scores_pool.float(), descending=True).tolist():
            if len(deduped) >= len(selected):
                break
            if int(idx) not in seen:
                deduped.append(int(idx))
                seen.add(int(idx))
        selected = deduped[: len(selected)]

    selected_t = torch.tensor(sorted(selected), dtype=torch.long)
    logp_t = torch.stack(logps).mean() if logps else torch.tensor(0.0, device=device)
    unique_count = len(set(int(x) for x in selected))
    duplicate_rate = 1.0 - unique_count / max(len(selected), 1)
    return selected_t, logp_t, unique_count, duplicate_rate


def subset_signature(frame_indices_pool: torch.Tensor, selected_pool_idx: torch.Tensor) -> tuple[int, ...]:
    return tuple(int(x) for x in frame_indices_pool[selected_pool_idx].tolist())


def save_checkpoint(path: Path, policy: CenterSurroundPolicy, args: argparse.Namespace, step: int, optimizer=None) -> None:
    ckpt = {
        "policy": policy.state_dict(),
        "agent": policy.state_dict(),  # compatibility with averaging utilities
        "config": {
            "method": "uniform4096_center_surround",
            "step": step,
            "clip_model": args.clip_model,
            "reward_backbone": "medev_stage2",
            "medev_checkpoint": str(args.medev_checkpoint) if args.medev_checkpoint else None,
            "candidate_mode": args.candidate_mode,
            "dense_candidate_frames": args.dense_candidate_frames,
            "candidate_cap": args.candidate_cap,
            "uniform_pool_size": args.uniform_pool_size,
            "num_centers": args.num_centers,
            "center_nms_radius": args.center_nms_radius,
            "local_radius": args.local_radius,
            "hit_tolerance_seconds": args.hit_tolerance_seconds,
            "num_generations": args.num_generations,
            "time_prior_mode": args.time_prior_mode,
            "time_prior_alpha": args.time_prior_alpha,
            "time_prior_single_radius": args.time_prior_single_radius,
            "time_prior_inside_weight": args.time_prior_inside_weight,
            "qtr_padding": args.qtr_padding,
            "qtr_padding_ratio": args.qtr_padding_ratio,
            "qtr_fallback_ratio": args.qtr_fallback_ratio,
        },
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)


def build_fixed_scaffold(
    row: dict[str, Any],
    args: argparse.Namespace,
    store: ClipFeatureStore,
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    device: torch.device,
) -> dict[str, Any]:
    data = store.get(row["video"], extra_seconds=None)
    full_features_cpu = data["image_features"]
    full_frame_indices = data["frame_indices"].long()
    full_frame_seconds = data["frame_seconds"].float()
    pool_full_idx = torch.arange(min(args.uniform_pool_size, int(full_frame_indices.numel())), dtype=torch.long)
    image_features_pool = full_features_cpu[pool_full_idx].to(device)
    frame_indices_pool = full_frame_indices[pool_full_idx]
    frame_seconds_pool = full_frame_seconds[pool_full_idx]
    text = row_text(row)
    text_feature = encode_texts(clip_model, clip_processor, [text], device)[0]
    clip_scores_pool = torch.matmul(image_features_pool.float(), text_feature.float()).detach().cpu()
    duration = float(data["num_frames"].item()) / max(float(data["fps"].item()), 1e-6)
    routing_mode = args.time_prior_mode
    if routing_mode == "qtr_mixed":
        scores_pool, time_window = qtr_mixed_scores(
            clip_scores_pool,
            frame_seconds_pool,
            text,
            num_select=args.num_centers,
            nms_radius=args.center_nms_radius,
            single_radius=args.time_prior_single_radius,
            padding=args.qtr_padding,
            padding_ratio=args.qtr_padding_ratio,
            fallback_ratio=args.qtr_fallback_ratio,
            duration=duration,
        )
    else:
        scores_pool, time_window = fuse_scores_with_time_prior(
            clip_scores_pool,
            frame_seconds_pool,
            text,
            mode=routing_mode,
            alpha=args.time_prior_alpha,
            single_radius=args.time_prior_single_radius,
            inside_weight=args.time_prior_inside_weight,
        )
    center_nms_radius = args.center_nms_radius
    if time_window is not None and time_window.get("mode") == "qtr_mixed":
        inside_count = int(time_window.get("inside_count", 0))
        center_nms_radius = min(center_nms_radius, max(0, inside_count // max(args.num_centers, 1) - 1))
    centers = select_centers_by_score(scores_pool, args.num_centers, center_nms_radius)
    local_pools = make_local_pools(int(scores_pool.numel()), centers, args.local_radius)
    if centers.numel() < 1:
        raise RuntimeError("no centers selected")
    return {
        "scores_pool": scores_pool,
        "centers": centers,
        "local_pools": local_pools,
        "frame_indices_pool": frame_indices_pool,
        "frame_seconds_pool": frame_seconds_pool,
        "time_window": time_window,
        "center_nms_radius": center_nms_radius,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--clip-model", default=DEFAULT_CLIP)
    parser.add_argument("--medev-checkpoint", type=Path, required=True)
    parser.add_argument("--medev-max-text-len", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--candidate-mode", choices=["uniform", "1fps", "1fps_uniform"], default="1fps_uniform")
    parser.add_argument("--dense-candidate-frames", type=int, default=4096)
    parser.add_argument("--candidate-cap", type=int, default=40000)
    parser.add_argument("--uniform-pool-size", type=int, default=4096)
    parser.add_argument("--num-centers", type=int, default=64)
    parser.add_argument("--center-nms-radius", type=int, default=32)
    parser.add_argument("--local-radius", type=int, default=64)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--tau-start", type=float, default=8.0)
    parser.add_argument("--tau-end", type=float, default=8.0)
    parser.add_argument("--temporal-weight", type=float, default=1.0)
    parser.add_argument("--distance-weight", type=float, default=0.2)
    parser.add_argument("--distance-sigma", type=float, default=10.0)
    parser.add_argument("--evidence-ce-weight", type=float, default=0.0)
    parser.add_argument("--hit-tolerance-seconds", type=float, default=0.5)
    parser.add_argument("--time-prior-mode", choices=["off", "add", "override", "qtr_mixed"], default="off")
    parser.add_argument("--time-prior-alpha", type=float, default=1.0)
    parser.add_argument("--time-prior-single-radius", type=float, default=15.0)
    parser.add_argument("--time-prior-inside-weight", type=float, default=0.1)
    parser.add_argument("--qtr-padding", type=float, default=8.0)
    parser.add_argument("--qtr-padding-ratio", type=float, default=0.05)
    parser.add_argument("--qtr-fallback-ratio", type=float, default=0.15)
    parser.add_argument("--specific-repeat", type=int, default=8)
    parser.add_argument("--general-keep", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-rows", type=int, default=None)
    parser.add_argument("--max-row-retries", type=int, default=20)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--reset-optimizer-on-resume", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")

    rows = read_jsonl(args.data)
    if args.limit_rows is not None:
        rows = rows[: args.limit_rows]
    expanded = build_expanded_rows(rows, args.specific_repeat, args.general_keep, args.seed)
    if not expanded:
        raise ValueError(f"no rows loaded from {args.data}")
    type_counts = {"general": 0, "specific": 0}
    for row in expanded:
        type_counts[safe_row_type(row)] += 1
    print(
        json.dumps(
            {
                "event": "startup",
                "rows": len(rows),
                "expanded_rows": len(expanded),
                "type_counts": type_counts,
                "reward_backbone": "medev_stage2",
                "medev_checkpoint": str(args.medev_checkpoint) if args.medev_checkpoint else None,
                "time_prior_mode": args.time_prior_mode,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    print(json.dumps({"event": "load_clip_start"}), flush=True)
    clip_model = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(args.clip_model)
    for p in clip_model.parameters():
        p.requires_grad_(False)
    print(json.dumps({"event": "load_clip_done", "projection_dim": int(clip_model.config.projection_dim)}), flush=True)

    print(json.dumps({"event": "load_reward_backbone_start", "reward_backbone": "medev_stage2"}, ensure_ascii=False), flush=True)
    answerer = FrozenMedeVStage2Answerer(
        checkpoint=args.medev_checkpoint,
        device=device,
        max_new_tokens=args.max_new_tokens,
        max_text_len=args.medev_max_text_len,
    )
    print(json.dumps({"event": "load_reward_backbone_done", "reward_backbone": "medev_stage2"}, ensure_ascii=False), flush=True)

    store = ClipFeatureStore(
        cache_dir=args.cache_dir,
        clip_model=clip_model,
        clip_processor=clip_processor,
        device=device,
        candidate_frames=args.uniform_pool_size if args.candidate_mode == "1fps_uniform" else args.dense_candidate_frames,
        candidate_mode=args.candidate_mode,
        candidate_cap=args.candidate_cap,
    )
    policy = CenterSurroundPolicy(feature_dim=10, hidden_dim=128).to(device)
    resume_start_step = 0
    resume_optimizer_state = None
    if args.resume_checkpoint is not None:
        ckpt = read_sampler_checkpoint(args.resume_checkpoint)
        state = ckpt.get("policy", ckpt.get("agent", ckpt))
        policy.load_state_dict(state)
        ckpt_config = ckpt.get("config") or {}
        if "step" not in ckpt_config and isinstance(ckpt_config.get("config"), dict):
            ckpt_config = ckpt_config["config"]
        resume_start_step = int(ckpt_config.get("step", 0))
        if not args.reset_optimizer_on_resume:
            resume_optimizer_state = ckpt.get("optimizer")
        print(json.dumps({"event": "resume_loaded", "checkpoint": str(args.resume_checkpoint), "resume_start_step": resume_start_step, "optimizer_state": bool(resume_optimizer_state)}, ensure_ascii=False), flush=True)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=0.01)
    if resume_optimizer_state is not None:
        opt.load_state_dict(resume_optimizer_state)

    metric_keys = ["loss", "pg_loss", "aux_loss", "reward", "ra", "rt", "hit_any", "coverage", "min_distance", "reward_std", "valid_pred", "qwen_error", "nonzero_adv", "unique_subsets", "selected_duplicate_rate", "center_hit_any", "local_oracle_hit_any"]
    window = {k: deque(maxlen=args.log_steps) for k in metric_keys}
    scaffold_cache: dict[str, dict[str, Any]] = {}
    start_time = time.time()
    log_path = args.output_dir / "train_rank0.jsonl"
    with log_path.open("a", encoding="utf-8") as rank_log:
        print(json.dumps({"event": "train_loop_start"}), flush=True)
        for local_step in range(1, args.max_steps + 1):
            step = resume_start_step + local_step
            tau = args.tau_start + (args.tau_end - args.tau_start) * (local_step - 1) / max(args.max_steps - 1, 1)
            row = rng.choice(expanded)
            row_type = safe_row_type(row)
            qwen_errors = 0
            scaffold_cache_hit = False
            for attempt in range(max(1, args.max_row_retries)):
                try:
                    scaffold_key = row_scaffold_key(row, args)
                    scaffold = scaffold_cache.get(scaffold_key)
                    scaffold_cache_hit = scaffold is not None
                    if scaffold is None:
                        scaffold = build_fixed_scaffold(row, args, store, clip_model, clip_processor, device)
                        scaffold_cache[scaffold_key] = scaffold
                    scores_pool = scaffold["scores_pool"]
                    centers = scaffold["centers"]
                    local_pools = scaffold["local_pools"]
                    frame_indices_pool = scaffold["frame_indices_pool"]
                    frame_seconds_pool = scaffold["frame_seconds_pool"]
                    time_window = scaffold.get("time_window")
                    routing_mode = "qtr_mixed" if time_window is not None and time_window.get("mode") == "qtr_mixed" else args.time_prior_mode
                    center_nms_radius = int(scaffold.get("center_nms_radius", args.center_nms_radius))
                    break
                except Exception as exc:
                    if attempt == max(1, args.max_row_retries) - 1:
                        raise
                    row = rng.choice(expanded)
                    row_type = safe_row_type(row)
                    scaffold_cache_hit = False
                    if attempt == 0:
                        print(json.dumps({"event": "row_retry", "step": step, "error": repr(exc)}), flush=True)

            center_ev = evidence_scores(frame_seconds_pool, centers, row.get("evidence_windows", []), hit_tolerance_seconds=args.hit_tolerance_seconds)
            local_union = torch.unique(torch.cat(local_pools)) if local_pools else torch.empty(0, dtype=torch.long)
            local_oracle_ev = evidence_scores(frame_seconds_pool, local_union, row.get("evidence_windows", []), hit_tolerance_seconds=args.hit_tolerance_seconds)

            logps = []
            rewards = []
            ra_values = []
            rt_values = []
            hit_values = []
            coverage_values = []
            min_dist_values = []
            valid_preds = []
            selected_signatures = []
            duplicate_rates = []
            generations_debug = []
            selected_debug = []
            for gen_i in range(args.num_generations):
                selected_pool_idx, logp, unique_count, duplicate_rate = sample_one_subset(
                    policy,
                    centers,
                    local_pools,
                    scores_pool,
                    frame_seconds_pool,
                    int(scores_pool.numel()),
                    args.local_radius,
                    tau,
                    device,
                    deterministic=False,
                )
                selected_frame_indices = frame_indices_pool[selected_pool_idx].tolist()
                selected_signatures.append(subset_signature(frame_indices_pool, selected_pool_idx))
                duplicate_rates.append(float(duplicate_rate))
                try:
                    completion, pred = answerer.answer_video_indices(
                        row["video"],
                        selected_frame_indices,
                        row["question"],
                        row["options"],
                        max_frames=args.num_centers,
                    )
                except Exception as exc:
                    completion, pred = f"ERROR: {exc!r}", None
                    qwen_errors += 1
                ra = answer_reward(pred, row["answer"])
                ev = evidence_scores(frame_seconds_pool, selected_pool_idx, row.get("evidence_windows", []), hit_tolerance_seconds=args.hit_tolerance_seconds)
                min_dist = ev.get("min_distance", math.inf)
                dist_reward = 0.0 if not math.isfinite(min_dist) else math.exp(-float(min_dist) / max(args.distance_sigma, 1e-6))
                rt = 0.5 * ev["coverage"] + 0.3 * ev["hit_any"] + args.distance_weight * dist_reward
                reward = ra + (args.temporal_weight * rt if row_type == "specific" else 1.0)
                logps.append(logp)
                rewards.append(float(reward))
                ra_values.append(float(ra))
                rt_values.append(float(rt))
                hit_values.append(float(ev["hit_any"]))
                coverage_values.append(float(ev["coverage"]))
                min_dist_values.append(float(min_dist) if math.isfinite(min_dist) else 1e9)
                valid_preds.append(1.0 if pred is not None else 0.0)
                if len(generations_debug) < 4:
                    generations_debug.append({"pred": pred, "gold": row["answer"], "reward": reward, "rt": float(rt), "hit": float(ev["hit_any"]), "coverage": float(ev["coverage"]), "min_distance": min_dist if math.isfinite(min_dist) else None, "text": completion[:80]})
                    selected_debug.append(selected_frame_indices)

            reward_t = torch.tensor(rewards, dtype=torch.float32, device=device)
            reward_std = reward_t.std(unbiased=False)
            adv = (reward_t - reward_t.mean()) / (reward_std + 1e-4)
            logp_t = torch.stack(logps)
            pg_loss = -(logp_t * adv.detach()).mean()
            aux_loss = torch.tensor(0.0, device=device)
            if args.evidence_ce_weight > 0 and row_type == "specific" and row.get("evidence_windows"):
                labels = evidence_labels(frame_seconds_pool, row["evidence_windows"], hit_tolerance_seconds=args.hit_tolerance_seconds).to(device)
                if labels.sum() > 0:
                    # Apply CE only to center scores through fixed local policy logits is not direct, so keep this disabled by default.
                    aux_loss = torch.tensor(0.0, device=device)
            loss = pg_loss + args.evidence_ce_weight * aux_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

            unique_selected = len(set(selected_signatures))
            mean_selected_jaccard = 0.0
            if len(selected_signatures) > 1:
                vals = []
                for ai in range(len(selected_signatures)):
                    aset = set(selected_signatures[ai])
                    for bi in range(ai + 1, len(selected_signatures)):
                        bset = set(selected_signatures[bi])
                        vals.append(len(aset & bset) / max(len(aset | bset), 1))
                mean_selected_jaccard = sum(vals) / max(len(vals), 1)
            cur_metrics = {
                "loss": float(loss.detach().cpu()),
                "pg_loss": float(pg_loss.detach().cpu()),
                "aux_loss": float(aux_loss.detach().cpu()),
                "reward": mean(rewards),
                "ra": mean(ra_values),
                "rt": mean(rt_values),
                "hit_any": mean(hit_values),
                "coverage": mean(coverage_values),
                "min_distance": mean(min_dist_values),
                "reward_std": float(reward_std.detach().cpu()),
                "valid_pred": mean(valid_preds),
                "qwen_error": float(qwen_errors),
                "nonzero_adv": float(abs(float(reward_std.detach().cpu())) > 1e-6),
                "unique_subsets": float(unique_selected),
                "selected_duplicate_rate": mean(duplicate_rates),
                "center_hit_any": float(center_ev["hit_any"]),
                "local_oracle_hit_any": float(local_oracle_ev["hit_any"]),
            }
            for k, v in cur_metrics.items():
                window[k].append(v)
            log_obj = {
                "step": step,
                "type": row_type,
                "tau": round(tau, 4),
                "row_id": row.get("id"),
                "uniform_pool_size": int(scores_pool.numel()),
                "num_centers": int(centers.numel()),
                "local_radius": args.local_radius,
                "time_prior_kind": None if time_window is None else time_window.get("kind"),
                "routing_mode": routing_mode,
                "effective_center_nms_radius": center_nms_radius,
                "unique_selected": unique_selected,
                "mean_selected_jaccard": round(mean_selected_jaccard, 6),
                "center_hit_any_raw": float(center_ev["hit_any"]),
                "center_coverage_raw": float(center_ev["coverage"]),
                "local_oracle_hit_any_raw": float(local_oracle_ev["hit_any"]),
                "local_oracle_coverage_raw": float(local_oracle_ev["coverage"]),
                "score_std": round(float(scores_pool.float().std(unbiased=False).item()), 6),
                "scaffold_cache_hit": float(scaffold_cache_hit),
                "scaffold_cache_size": len(scaffold_cache),
                "selected_debug": selected_debug,
                **{k: round(v, 6) for k, v in cur_metrics.items()},
                "generations": generations_debug,
            }
            rank_log.write(json.dumps(log_obj, ensure_ascii=False) + "\n")
            rank_log.flush()
            if step == 1 or step % args.log_steps == 0:
                print(json.dumps({"step": step, "elapsed_min": round((time.time() - start_time) / 60, 2), "tau": round(tau, 4), "type": row_type, **{k: round(mean(v), 4) for k, v in window.items()}}, ensure_ascii=False), flush=True)
            if local_step % args.save_steps == 0 or local_step == args.max_steps:
                save_checkpoint(args.output_dir / f"checkpoint_step{step}.pt", policy, args, step, opt)
                save_checkpoint(args.output_dir / "latest.pt", policy, args, step, opt)

    summary = {
        "data": str(args.data),
        "rows": len(rows),
        "max_steps": args.max_steps,
        "resume_start_step": resume_start_step,
        "final_step": resume_start_step + args.max_steps,
        "num_generations": args.num_generations,
        "candidate_cap": args.candidate_cap,
        "uniform_pool_size": args.uniform_pool_size,
        "num_centers": args.num_centers,
        "local_radius": args.local_radius,
        "hit_tolerance_seconds": args.hit_tolerance_seconds,
        "time_prior_mode": args.time_prior_mode,
        "qtr_padding": args.qtr_padding,
        "qtr_padding_ratio": args.qtr_padding_ratio,
        "qtr_fallback_ratio": args.qtr_fallback_ratio,
        "reward_backbone": "medev_stage2",
        "medev_checkpoint": str(args.medev_checkpoint) if args.medev_checkpoint else None,
        "latest": str(args.output_dir / "latest.pt"),
    }
    (args.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
