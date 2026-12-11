from __future__ import annotations

import hashlib
import os
import json
import re
from pathlib import Path
from typing import Any

import fcntl
import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader, cpu
from PIL import Image


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]


def load_torch(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def encode_texts(clip_model, clip_processor, texts: list[str], device: torch.device) -> torch.Tensor:
    inputs = clip_processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        feats = clip_model.get_text_features(**inputs)
    return F.normalize(feats.float(), dim=-1)


TIME_VALUE_RE = r"(?:\d{1,2}:\d{2}(?::\d{2})?|\d+\s*h\s*\d+\s*m(?:\s*\d+\s*s)?|\d+\s*m\s*\d+\s*s|\d+(?:\.\d+)?)"
OPTION_START_RE = re.compile(r"(?:^|\n)\s*[A-Da-d][\).]\s+")


def strip_options_for_time_parse(text: str) -> str:
    text = str(text).replace("<video>", " ")
    match = OPTION_START_RE.search(text)
    if match:
        text = text[: match.start()]
    text = re.sub(r"Answer with the option letter only\.?", " ", text, flags=re.IGNORECASE)
    return " ".join(text.replace("\n", " ").split())


def parse_time_to_seconds(value: str) -> float:
    value = str(value).strip().lower().replace(" ", "")
    match = re.fullmatch(r"(\d+)h(?:(\d+)m)?(?:(\d+)s)?", value)
    if match:
        return int(match.group(1)) * 3600 + int(match.group(2) or 0) * 60 + int(match.group(3) or 0)
    match = re.fullmatch(r"(\d+)m(?:(\d+)s)?", value)
    if match:
        return int(match.group(1)) * 60 + int(match.group(2) or 0)
    match = re.fullmatch(r"(\d+)s", value)
    if match:
        return int(match.group(1))
    if ":" in value:
        parts = [int(part) for part in value.split(":")]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return float(value)


def parse_question_time_window(text: str, single_radius: float = 15.0) -> dict[str, float | str] | None:
    """Parse explicit time hints from the question stem, never from answer options."""
    stem = strip_options_for_time_parse(text)
    interval_patterns = [
        (rf"from\s+second\s+({TIME_VALUE_RE})\s+to\s+second\s+({TIME_VALUE_RE})", "from_second_to_second"),
        (rf"spanning\s+from\s+second\s+({TIME_VALUE_RE})\s+to\s+second\s+({TIME_VALUE_RE})", "spanning_second_to_second"),
        (rf"between\s+seconds?\s+({TIME_VALUE_RE})\s+and\s+({TIME_VALUE_RE})", "between_seconds"),
        (rf"from\s+({TIME_VALUE_RE})\s+to\s+({TIME_VALUE_RE})(?:\s+seconds?)?", "from_to"),
        (rf"between\s+({TIME_VALUE_RE})\s+and\s+({TIME_VALUE_RE})", "between"),
        (rf"(?:interval|window|during|from)\s+({TIME_VALUE_RE})\s*(?:-|\u2013|\u2014|to)\s*({TIME_VALUE_RE})", "interval_dash"),
        (rf"({TIME_VALUE_RE})\s*(?:-|\u2013|\u2014)\s*({TIME_VALUE_RE})", "bare_dash"),
    ]
    for pattern, kind in interval_patterns:
        match = re.search(pattern, stem, flags=re.IGNORECASE)
        if not match:
            continue
        try:
            start = parse_time_to_seconds(match.group(1))
            end = parse_time_to_seconds(match.group(2))
        except Exception:
            continue
        if end < start:
            start, end = end, start
        if end > start:
            return {"start": max(0.0, float(start)), "end": max(0.0, float(end)), "kind": kind}

    single_patterns = [
        (rf"(?:at|around|approximately|approx\.?|about|near)\s+(?:the\s+)?(?:second\s+)?({TIME_VALUE_RE})(?:\s*(?:s|sec|secs|second|seconds))?", "single_around"),
        (rf"first\s+(?:becomes\s+)?visible\s+(?:at\s+)?(?:around|approximately|about)?\s*({TIME_VALUE_RE})(?:\s*(?:s|sec|secs|second|seconds))?", "single_first_visible"),
        (rf"visible\s+(?:at\s+)?(?:around|approximately|about)?\s*({TIME_VALUE_RE})(?:\s*(?:s|sec|secs|second|seconds))?", "single_visible"),
    ]
    for pattern, kind in single_patterns:
        match = re.search(pattern, stem, flags=re.IGNORECASE)
        if not match:
            continue
        end_pos = match.end()
        suffix = stem[end_pos : end_pos + 12].lower()
        if re.match(r"\s*(?:minutes?|mins?|m)\b", suffix):
            value = f"{match.group(1)}m"
        elif re.match(r"\s*(?:hours?|hrs?|h)\b", suffix):
            value = f"{match.group(1)}h"
        else:
            value = match.group(1)
        try:
            center = parse_time_to_seconds(value)
        except Exception:
            continue
        radius = max(float(single_radius), 0.0)
        return {"start": max(0.0, float(center) - radius), "end": max(0.0, float(center) + radius), "kind": kind}
    return None


def zscore_tensor(values: torch.Tensor) -> torch.Tensor:
    values = values.float()
    return (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-6)


def temporal_prior_scores(
    frame_seconds: torch.Tensor,
    time_window: dict[str, float | str],
    inside_weight: float = 0.1,
) -> torch.Tensor:
    frame_seconds = frame_seconds.float()
    start = float(time_window["start"])
    end = float(time_window["end"])
    if end < start:
        start, end = end, start
    center = (start + end) / 2.0
    half = max((end - start) / 2.0, 1.0)
    before = torch.clamp(start - frame_seconds, min=0)
    after = torch.clamp(frame_seconds - end, min=0)
    outside = torch.maximum(before, after)
    inside_center = torch.abs(frame_seconds - center) / half
    return -(outside + float(inside_weight) * inside_center)


def fuse_scores_with_time_prior(
    clip_scores: torch.Tensor,
    frame_seconds: torch.Tensor,
    text: str,
    mode: str = "off",
    alpha: float = 1.0,
    single_radius: float = 15.0,
    inside_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float | str] | None]:
    time_window = parse_question_time_window(text, single_radius=single_radius)
    if mode == "off" or time_window is None:
        return clip_scores.float(), time_window
    time_scores = temporal_prior_scores(frame_seconds, time_window, inside_weight=inside_weight)
    if mode == "override":
        return time_scores.float(), time_window
    if mode == "add":
        return zscore_tensor(clip_scores) + float(alpha) * zscore_tensor(time_scores), time_window
    raise ValueError(f"unknown time prior mode: {mode}")


def normalize_time_window(
    time_window: dict[str, float | str] | None,
    duration: float | None,
    padding: float = 8.0,
    padding_ratio: float = 0.05,
) -> dict[str, float | str] | None:
    if time_window is None:
        return None
    start = float(time_window["start"])
    end = float(time_window["end"])
    if end < start:
        start, end = end, start
    width = max(end - start, 1e-6)
    pad = max(float(padding), width * float(padding_ratio))
    out_start = max(0.0, start - pad)
    out_end = end + pad
    if duration is not None and duration > 0:
        out_end = min(float(duration), out_end)
    routed = dict(time_window)
    routed.update(
        {
            "raw_start": start,
            "raw_end": end,
            "start": out_start,
            "end": max(out_start, out_end),
            "padding": pad,
        }
    )
    return routed


def qtr_mixed_scores(
    clip_scores: torch.Tensor,
    frame_seconds: torch.Tensor,
    text: str,
    num_select: int = 64,
    nms_radius: int = 32,
    single_radius: float = 15.0,
    padding: float = 8.0,
    padding_ratio: float = 0.05,
    fallback_ratio: float = 0.15,
    outside_penalty: float = 1.0e4,
    duration: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Route explicit-time queries to their temporal window while preserving global fallback.

    The returned score vector keeps the same shape as ``clip_scores``. Frames inside
    the query-derived window retain CLIP scores; a small global fallback budget keeps
    the best out-of-window CLIP candidates available with a large negative offset.
    No-time queries return unmodified CLIP scores and ``None`` metadata.
    """
    time_window = parse_question_time_window(text, single_radius=single_radius)
    if time_window is None:
        return clip_scores.float(), None
    routed = normalize_time_window(time_window, duration=duration, padding=padding, padding_ratio=padding_ratio)
    if routed is None:
        return clip_scores.float(), None

    scores = clip_scores.float().clone()
    seconds = frame_seconds.float()
    inside = (seconds >= float(routed["start"])) & (seconds <= float(routed["end"]))
    if not bool(inside.any().item()):
        meta = dict(routed)
        meta.update({"mode": "qtr_mixed", "inside_count": 0, "fallback_count": int(scores.numel()), "fallback_ratio": float(fallback_ratio), "empty_inside": True})
        return scores, meta

    routed_scores = scores.new_full(scores.shape, -float(outside_penalty))
    routed_scores[inside] = scores[inside]

    fallback_budget = int(round(max(0.0, float(fallback_ratio)) * max(int(num_select), 1)))
    fallback_count = 0
    if fallback_budget > 0:
        outside_idx = torch.nonzero(~inside, as_tuple=False).flatten()
        if outside_idx.numel() > 0:
            k = min(fallback_budget, int(outside_idx.numel()))
            top_outside = outside_idx[torch.topk(scores[outside_idx], k=k).indices]
            routed_scores[top_outside] = scores[top_outside] - float(outside_penalty) / 2.0
            fallback_count = int(top_outside.numel())

    meta = dict(routed)
    meta.update(
        {
            "mode": "qtr_mixed",
            "inside_count": int(inside.sum().item()),
            "fallback_count": fallback_count,
            "fallback_ratio": float(fallback_ratio),
            "nms_radius": int(nms_radius),
        }
    )
    return routed_scores, meta


class ClipFeatureStore:
    def __init__(
        self,
        cache_dir: Path,
        clip_model,
        clip_processor,
        device: torch.device,
        candidate_frames: int = 256,
        image_batch_size: int = 32,
        candidate_mode: str = "uniform",
        candidate_cap: int | None = None,
    ):
        self.cache_dir = cache_dir
        self.clip_model = clip_model
        self.clip_processor = clip_processor
        self.device = device
        self.candidate_frames = candidate_frames
        self.image_batch_size = image_batch_size
        self.candidate_mode = candidate_mode
        self.candidate_cap = candidate_cap
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, dict[str, torch.Tensor]] = {}

    def _cache_path(self, video_path: str, extra_seconds: list[float] | None = None) -> Path:
        extra = ""
        if extra_seconds:
            extra = "|extra=" + ",".join(f"{x:.2f}" for x in sorted(set(extra_seconds)))
        cap = f"|cap={self.candidate_cap}" if self.candidate_cap is not None else ""
        key = safe_hash(f"{video_path}|{self.candidate_mode}|{self.candidate_frames}{cap}{extra}")
        return self.cache_dir / f"{key}.pt"

    def get(self, video_path: str, extra_seconds: list[float] | None = None) -> dict[str, torch.Tensor]:
        mem_key = f"{video_path}|{','.join(f'{x:.2f}' for x in sorted(set(extra_seconds or [])))}"
        if mem_key in self._mem:
            return self._mem[mem_key]
        cache_path = self._cache_path(video_path, extra_seconds)
        if cache_path.exists():
            data = load_torch(cache_path)
            self._mem[mem_key] = data
            return data

        # Shared cache dirs are used by multi-GPU workers; lock per cache file
        # and publish atomically so workers never read a half-written .pt.
        lock_path = cache_path.with_suffix(cache_path.suffix + ".lock")
        with lock_path.open("w") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            if cache_path.exists():
                data = load_torch(cache_path)
            else:
                if extra_seconds:
                    data = self._extract_with_extra(video_path, extra_seconds)
                else:
                    data = self._extract(video_path)
                tmp_path = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
                torch.save(data, tmp_path)
                os.replace(tmp_path, cache_path)
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        self._mem[mem_key] = data
        return data

    def _read_frame_features(self, video_path: str, frame_indices: list[int], fps: float, total: int) -> dict[str, torch.Tensor]:
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        frame_indices_np = np.array(sorted(set(frame_indices)), dtype=np.int64)
        feats = []
        for start in range(0, len(frame_indices_np), self.image_batch_size):
            cur_indices = frame_indices_np[start : start + self.image_batch_size].tolist()
            frames = vr.get_batch(cur_indices).asnumpy()
            batch = [Image.fromarray(x) for x in frames]
            inputs = self.clip_processor(images=batch, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                cur = self.clip_model.get_image_features(**inputs)
            feats.append(F.normalize(cur.float().cpu(), dim=-1))
        image_features = torch.cat(feats, dim=0)
        frame_indices_t = torch.tensor(frame_indices_np, dtype=torch.long)
        frame_seconds = frame_indices_t.float() / max(fps, 1e-6)
        return {
            "image_features": image_features,
            "frame_indices": frame_indices_t,
            "frame_seconds": frame_seconds,
            "fps": torch.tensor(fps, dtype=torch.float32),
            "num_frames": torch.tensor(total, dtype=torch.long),
        }

    def _extract(self, video_path: str) -> dict[str, torch.Tensor]:
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        total = len(vr)
        if total <= 0:
            raise ValueError(f"empty video: {video_path}")
        fps = float(vr.get_avg_fps())
        if self.candidate_mode in {"1fps", "1fps_uniform"}:
            stride = max(int(round(fps)), 1)
            base_indices = list(range(0, total, stride))
            if base_indices and base_indices[-1] != total - 1:
                base_indices.append(total - 1)
            if self.candidate_mode == "1fps_uniform" and self.candidate_cap and len(base_indices) > self.candidate_cap:
                keep = np.linspace(0, len(base_indices) - 1, self.candidate_cap, dtype=np.int64)
                base_indices = [base_indices[int(i)] for i in keep]
            if self.candidate_frames > 0 and len(base_indices) > self.candidate_frames:
                keep = np.linspace(0, len(base_indices) - 1, self.candidate_frames, dtype=np.int64)
                base_indices = [base_indices[int(i)] for i in keep]
        else:
            n = min(self.candidate_frames, total)
            base_indices = np.linspace(0, total - 1, n, dtype=np.int64).tolist()
        return self._read_frame_features(video_path, base_indices, fps, total)

    def _extract_with_extra(self, video_path: str, extra_seconds: list[float]) -> dict[str, torch.Tensor]:
        base = self.get(video_path, extra_seconds=None)
        fps = float(base["fps"].item())
        total = int(base["num_frames"].item())
        base_indices = set(base["frame_indices"].tolist())
        extra_indices = []
        for second in extra_seconds:
            idx = int(round(float(second) * fps))
            if 0 <= idx < total and idx not in base_indices:
                extra_indices.append(idx)
        extra_indices = sorted(set(extra_indices))
        if not extra_indices:
            return base
        extra = self._read_frame_features(video_path, extra_indices, fps, total)
        image_features = torch.cat([base["image_features"], extra["image_features"]], dim=0)
        frame_indices = torch.cat([base["frame_indices"], extra["frame_indices"]], dim=0)
        order = torch.argsort(frame_indices)
        frame_indices = frame_indices[order]
        image_features = image_features[order]
        frame_seconds = frame_indices.float() / max(fps, 1e-6)
        return {
            "image_features": image_features,
            "frame_indices": frame_indices,
            "frame_seconds": frame_seconds,
            "fps": base["fps"],
            "num_frames": base["num_frames"],
        }


def evidence_scores(
    frame_seconds: torch.Tensor,
    selected: torch.Tensor,
    windows: list[dict[str, Any]],
    hit_tolerance_seconds: float = 0.0,
) -> dict[str, float]:
    if not windows:
        return {"rt": 0.0, "hit_ratio": 0.0, "hit_any": 0.0, "coverage": 0.0, "min_distance": float("inf")}
    selected_seconds = frame_seconds[selected].float()
    hits = torch.zeros(len(selected_seconds), dtype=torch.bool)
    covered = 0
    min_distance = float("inf")
    for window in windows:
        start = float(window["start"]) - float(hit_tolerance_seconds)
        end = float(window["end"]) + float(hit_tolerance_seconds)
        if end < start:
            start, end = end, start
        cur = (selected_seconds >= start) & (selected_seconds <= end)
        hits |= cur
        covered += int(bool(cur.any().item()))
        if selected_seconds.numel():
            before = torch.clamp(start - selected_seconds, min=0)
            after = torch.clamp(selected_seconds - end, min=0)
            min_distance = min(min_distance, float(torch.maximum(before, after).min().item()))
    hit_ratio = float(hits.float().mean().item()) if hits.numel() else 0.0
    hit_any = float(bool(hits.any().item())) if hits.numel() else 0.0
    coverage = covered / max(len(windows), 1)
    rt = 0.5 * hit_ratio + 0.5 * coverage
    return {"rt": rt, "hit_ratio": hit_ratio, "hit_any": hit_any, "coverage": coverage, "min_distance": min_distance}


def evidence_labels(
    frame_seconds: torch.Tensor,
    windows: list[dict[str, Any]],
    hit_tolerance_seconds: float = 0.0,
) -> torch.Tensor:
    labels = torch.zeros(len(frame_seconds), dtype=torch.bool)
    for window in windows:
        start = float(window["start"]) - float(hit_tolerance_seconds)
        end = float(window["end"]) + float(hit_tolerance_seconds)
        if end < start:
            start, end = end, start
        labels |= (frame_seconds >= start) & (frame_seconds <= end)
    return labels.float()


def evidence_probe_seconds(windows: list[dict[str, Any]], probes_per_window: int = 5) -> list[float]:
    probes: list[float] = []
    for window in windows:
        start = float(window["start"])
        end = float(window["end"])
        if end < start:
            start, end = end, start
        if probes_per_window <= 1 or abs(end - start) < 1e-6:
            probes.append((start + end) / 2.0)
        else:
            for t in np.linspace(start, end, probes_per_window).tolist():
                probes.append(float(t))
    return probes


def option_proxy(
    image_features: torch.Tensor,
    selected: torch.Tensor,
    option_features: torch.Tensor,
    answer_index: int,
) -> dict[str, float | int]:
    selected_feat = F.normalize(image_features[selected].mean(dim=0), dim=0)
    scores = torch.matmul(option_features, selected_feat)
    pred = int(torch.argmax(scores).item())
    return {
        "ra": float(pred == int(answer_index)),
        "pred_index": pred,
        "gold_index": int(answer_index),
    }
