#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from decord import VideoReader, cpu
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    DINOv3ViTConfig,
    DINOv3ViTModel,
    Dinov2Model,
    Qwen3VLForConditionalGeneration,
    SiglipImageProcessor,
    SiglipModel,
)

try:
    from peft import LoraConfig, get_peft_model
except Exception:  # pragma: no cover - peft is optional for classifier-only diagnostics.
    LoraConfig = None
    get_peft_model = None

METHOD_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(METHOD_ROOT))

from scripts.weights import read_reader_checkpoint
from sampler.data_utils import parse_question_time_window, read_jsonl, safe_hash  # noqa: E402

DEFAULT_DATA = METHOD_ROOT / 'data/stage2_train.jsonl'
DEFAULT_VAL = METHOD_ROOT / 'data/stage2_val.jsonl'
DEFAULT_OUT = METHOD_ROOT / 'outputs/reader'
DEFAULT_SIGLIP = Path(os.environ.get('SIGLIP_MODEL', 'google/siglip-so400m-patch14-384'))
DEFAULT_DINOV2 = Path(os.environ.get('DINOV2_MODEL', 'facebook/dinov2-giant'))
DEFAULT_QWEN = Path(os.environ.get('QWEN_MODEL', 'Qwen/Qwen3-VL-8B-Instruct'))
LETTER_RE = re.compile(r'^[A-D]$')
HASH_TOKEN_RE = re.compile(r'[A-Za-z0-9]+|[^\sA-Za-z0-9]')


def get_rank() -> int:
    return int(os.environ.get('RANK', '0'))


def get_local_rank() -> int:
    return int(os.environ.get('LOCAL_RANK', os.environ.get('RANK', '0')))


def get_world_size() -> int:
    return int(os.environ.get('WORLD_SIZE', '1'))


def is_dist() -> bool:
    return get_world_size() > 1 and dist.is_available()


def is_main() -> bool:
    return get_rank() == 0


def log(msg: str) -> None:
    if is_main():
        print(msg, flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def question_text(row: dict[str, Any]) -> str:
    return str(row.get('question', '')).strip()


def stable_hash_int(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode('utf-8'), digest_size=8).digest(), 'little', signed=False)


def hash_text_features(texts: list[str], dim: int, device: torch.device) -> torch.Tensor:
    dim = max(1, int(dim))
    feats = torch.zeros((len(texts), dim), dtype=torch.float32)
    for row_idx, text in enumerate(texts):
        tokens = [t.lower() for t in HASH_TOKEN_RE.findall(str(text)) if t.strip()]
        if not tokens:
            continue
        # Word unigrams/bigrams keep the option encoder cheap without loading another text tower.
        items = tokens + [tokens[i] + '_' + tokens[i + 1] for i in range(len(tokens) - 1)]
        for tok in items:
            h = stable_hash_int(tok)
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            feats[row_idx, h % dim] += sign
    return F.normalize(feats.to(device), dim=-1)


def strip_option_letter(text: str) -> str:
    return re.sub(r'^\s*[A-Da-d]\s*[\.\)]\s*', '', str(text)).strip()


def rebuild_answer_prompt(row: dict[str, Any]) -> str:
    options = '\n'.join(row.get('options') or [])
    return (
        f'Question: {question_text(row)}\n'
        f'{options}\n'
        'Answer with the option letter only.\n'
        'Answer:'
    )


def maybe_shuffle_options(row: dict[str, Any], prob: float) -> dict[str, Any]:
    if prob <= 0.0 or row.get('objective') not in (None, 'answer'):
        return row
    options = list(row.get('options') or [])
    if len(options) != 4 or random.random() >= prob:
        return row
    old_answer = str(row.get('answer', 'A')).strip().upper()[:1]
    if old_answer not in 'ABCD':
        return row
    old_answer_idx = ord(old_answer) - ord('A')
    option_texts = list(row.get('option_texts') or [])
    if len(option_texts) != 4:
        option_texts = [strip_option_letter(x) for x in options]
    perm = list(range(4))
    random.shuffle(perm)
    # Avoid wasting the augmentation budget on identity permutations.
    if perm == [0, 1, 2, 3]:
        perm = [1, 2, 3, 0]
    new_answer_idx = perm.index(old_answer_idx)
    out = dict(row)
    out['option_texts'] = [option_texts[i] for i in perm]
    out['options'] = [f"{chr(ord('A') + i)}. {option_texts[src]}" for i, src in enumerate(perm)]
    out['answer'] = chr(ord('A') + new_answer_idx)
    out['answer_index'] = new_answer_idx
    out['target_text'] = out['answer']
    out['prompt_text'] = rebuild_answer_prompt(out)
    out['_option_shuffle_perm'] = perm
    return out


def answer_prompt(row: dict[str, Any]) -> str:
    if str(row.get('prompt_text') or '').strip():
        return str(row['prompt_text']).strip()
    options = '\n'.join(row.get('options') or [])
    return (
        'You are a medical video evidence reader. Use only the provided visual evidence tokens.\n'
        f'Question: {question_text(row)}\n'
        f'{options}\n'
        'Answer with the option letter only.\n'
        'Answer:'
    )


def support_prompt(row: dict[str, Any]) -> str:
    if str(row.get('prompt_text') or '').strip():
        return str(row['prompt_text']).strip()
    option = row.get('support_option') or row.get('options', [''])[int(row.get('support_option_index', 0))]
    return (
        'You are a medical video evidence reader. Decide whether the provided visual evidence supports the candidate option.\n'
        f'Question: {question_text(row)}\n'
        f'Candidate option: {option}\n'
        'Reply with yes or no.\n'
        'Answer:'
    )


def finding_prompt(row: dict[str, Any]) -> str:
    if str(row.get('prompt_text') or '').strip():
        return str(row['prompt_text']).strip()
    return (
        'You are a medical video evidence reader. Use only the provided visual evidence.\n'
        'Describe the evidence finding that answers the question.\n'
        f'Question: {question_text(row)}\n'
        'Answer:'
    )


def classifier_query_text(row: dict[str, Any]) -> str:
    if row.get('objective') == 'support':
        option = row.get('support_option') or row.get('options', [''])[int(row.get('support_option_index', 0))]
        return f"Question: {question_text(row)}\nCandidate option: {option}"
    if row.get('objective') == 'finding':
        return f"Question: {question_text(row)}"
    return f"Question: {question_text(row)}"


def classifier_option_texts(row: dict[str, Any]) -> list[str]:
    opts = list(row.get('options') or [])
    if len(opts) < 4:
        texts = list(row.get('option_texts') or [])
        opts = [f"{chr(ord('A') + i)}. {text}" for i, text in enumerate(texts[:4])]
    opts = (opts + [''] * 4)[:4]
    q = question_text(row)
    return [f"Question: {q}\nCandidate option: {opt}" for opt in opts]


def target_text(row: dict[str, Any]) -> str:
    custom = str(row.get('target_text') or '').strip()
    if custom:
        return custom if custom.startswith(' ') else ' ' + custom
    if row.get('objective') == 'support':
        return ' yes' if row.get('support_label') == 'supported' else ' no'
    if row.get('objective') == 'finding':
        return ' ' + str(row.get('target_finding') or row.get('answer_text') or '').strip()
    return ' ' + str(row.get('answer', 'A')).strip().upper()[:1]


def target_class_index(row: dict[str, Any]) -> int:
    if row.get('objective') == 'support':
        return 0 if row.get('support_label') == 'supported' else 1
    ans = str(row.get('answer', 'A')).strip().upper()[:1]
    return max(0, min(3, ord(ans) - ord('A'))) if ans else 0


def normalize_prompt_with_chat(tokenizer, content: str) -> str:
    messages = [
        {'role': 'system', 'content': 'You are a medical video analysis expert.'},
        {'role': 'user', 'content': content},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def uniform_indices(n: int, k: int) -> list[int]:
    if n <= 0:
        return []
    k = min(max(int(k), 1), n)
    if k == n:
        return list(range(n))
    vals = np.linspace(0, n - 1, k).round().astype(np.int64).tolist()
    out: list[int] = []
    seen = set()
    for v in vals:
        if int(v) not in seen:
            out.append(int(v)); seen.add(int(v))
    # Fill rare duplicates from linspace rounding.
    for v in range(n):
        if len(out) >= k:
            break
        if v not in seen:
            out.append(v); seen.add(v)
    return out[:k]


def seconds_to_frame_indices(video_path: str, windows: list[dict[str, Any]], num_frames: int, context: float = 2.0) -> list[int]:
    try:
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        total = len(vr)
        fps = float(vr.get_avg_fps()) or 1.0
    except Exception:
        return []
    candidates: list[int] = []
    for w in windows:
        start = max(0.0, float(w.get('start', 0.0)) - context)
        end = max(start, float(w.get('end', start)) + context)
        # Keep the complete evidence span but cap to requested frames.
        span = np.linspace(start, end, max(2, min(num_frames, int(math.ceil(end - start)) + 1))).tolist()
        for sec in span:
            candidates.append(min(max(int(round(sec * fps)), 0), total - 1))
    if not candidates:
        return uniform_indices(total, num_frames)
    uniq = sorted(set(candidates))
    if len(uniq) >= num_frames:
        return [uniq[i] for i in uniform_indices(len(uniq), num_frames)]
    # Fill with global uniform context so every item has the same token budget.
    seen = set(uniq)
    for idx in uniform_indices(total, num_frames):
        if idx not in seen:
            uniq.append(idx); seen.add(idx)
        if len(uniq) >= num_frames:
            break
    return sorted(uniq[:num_frames])


def row_evidence_windows(row: dict[str, Any]) -> list[dict[str, Any]]:
    windows = list(row.get('evidence_windows') or [])
    if windows:
        return windows
    tw = row.get('time_window')
    if isinstance(tw, dict) and 'start' in tw and 'end' in tw:
        return [{'start': float(tw['start']), 'end': float(tw['end']), 'source': 'time_window'}]
    parsed = parse_question_time_window(question_text(row), single_radius=15.0)
    if parsed is not None:
        return [{'start': float(parsed['start']), 'end': float(parsed['end']), 'source': 'parsed_question'}]
    return []


def gt_window_frame_indices(video_path: str, windows: list[dict[str, Any]], num_frames: int, context: float = 0.0) -> list[int]:
    try:
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        total = len(vr)
        fps = float(vr.get_avg_fps()) or 1.0
    except Exception:
        return []
    if total <= 0:
        return []
    segments: list[tuple[int, int, int]] = []
    for w in windows:
        start = max(0.0, float(w.get('start', 0.0)) - context)
        end = max(start, float(w.get('end', start)) + context)
        s = min(max(int(round(start * fps)), 0), total - 1)
        e = min(max(int(round(end * fps)), 0), total - 1)
        if e < s:
            s, e = e, s
        segments.append((s, e, max(1, e - s + 1)))
    if not segments:
        return uniform_indices(total, num_frames)
    total_len = sum(x[2] for x in segments)
    raw = [num_frames * (x[2] / max(1, total_len)) for x in segments]
    alloc = [max(1, int(math.floor(x))) for x in raw]
    while sum(alloc) < num_frames:
        remainders = [raw[i] - math.floor(raw[i]) for i in range(len(raw))]
        j = max(range(len(raw)), key=lambda i: remainders[i])
        alloc[j] += 1
    while sum(alloc) > num_frames and max(alloc) > 1:
        j = max(range(len(alloc)), key=lambda i: alloc[i])
        alloc[j] -= 1
    candidates: list[int] = []
    for (s, e, _), k in zip(segments, alloc):
        if k <= 1:
            candidates.append((s + e) // 2)
        else:
            candidates.extend(np.linspace(s, e, k).round().astype(np.int64).tolist())
    uniq = sorted({min(max(int(x), 0), total - 1) for x in candidates})
    if len(uniq) >= num_frames:
        return [uniq[i] for i in uniform_indices(len(uniq), num_frames)]
    lo = min(s for s, _, _ in segments)
    hi = max(e for _, e, _ in segments)
    # Fill short evidence spans with local context, not global sampler frames.
    step = max(1, int(round(fps)))
    while len(uniq) < min(num_frames, total) and (lo > 0 or hi < total - 1):
        lo = max(0, lo - step)
        hi = min(total - 1, hi + step)
        extra = np.linspace(lo, hi, min(num_frames, hi - lo + 1)).round().astype(np.int64).tolist()
        uniq = sorted({*uniq, *(int(x) for x in extra)})
        step *= 2
    if len(uniq) >= num_frames:
        return [uniq[i] for i in uniform_indices(len(uniq), num_frames)]
    return uniq


def selected_or_evidence_indices(row: dict[str, Any], num_frames: int, frame_source: str = 'selected_or_evidence', gt_context: float = 0.0) -> list[int]:
    if frame_source == 'gt_evidence':
        return gt_window_frame_indices(row['video'], row_evidence_windows(row), num_frames, context=gt_context)
    selected = row.get('selected_frame_indices')
    video = row['video']
    if isinstance(selected, list) and selected:
        vals = [int(x) for x in selected]
        if len(vals) >= num_frames:
            return [vals[i] for i in uniform_indices(len(vals), num_frames)]
        return vals + [x for x in seconds_to_frame_indices(video, row.get('evidence_windows') or [], num_frames) if x not in set(vals)][: max(0, num_frames - len(vals))]
    windows = row_evidence_windows(row)
    return seconds_to_frame_indices(video, windows, num_frames)


def read_frames(video_path: str, indices: list[int]) -> list[Image.Image]:
    try:
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        total = len(vr)
        safe = sorted(set(min(max(int(x), 0), total - 1) for x in indices))
        if not safe:
            safe = uniform_indices(total, 4)
        frames = vr.get_batch(safe).asnumpy()
        return [Image.fromarray(x).convert('RGB') for x in frames]
    except Exception:
        # Keep training moving on known corrupt videos; this row contributes neutral visual tokens.
        return [Image.new('RGB', (224, 224), (0, 0, 0)) for _ in range(max(1, len(indices) or 4))]


class EvidenceDataset(Dataset):
    def __init__(
        self,
        path: Path,
        tokenizer,
        num_frames: int,
        max_text_len: int,
        limit: int | None = None,
        seed: int = 42,
        frame_source: str = 'selected_or_evidence',
        gt_context_sec: float = 0.0,
        shuffle_options_prob: float = 0.0,
    ):
        rows = read_jsonl(path)
        if limit is not None and limit > 0:
            rng = random.Random(seed)
            rng.shuffle(rows)
            rows = rows[:limit]
        self.rows = rows
        self.tokenizer = tokenizer
        self.num_frames = num_frames
        self.max_text_len = max_text_len
        self.frame_source = frame_source
        self.gt_context_sec = gt_context_sec
        self.shuffle_options_prob = float(shuffle_options_prob or 0.0)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = maybe_shuffle_options(self.rows[idx], self.shuffle_options_prob)
        if row.get('objective') == 'support':
            content = support_prompt(row)
        elif row.get('objective') == 'finding':
            content = finding_prompt(row)
        else:
            content = answer_prompt(row)
        prompt = normalize_prompt_with_chat(self.tokenizer, content)
        target = target_text(row)
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        target_ids = self.tokenizer.encode(target, add_special_tokens=False)
        # Keep target intact. Left truncate prompt if necessary.
        budget = max(8, self.max_text_len - len(target_ids))
        prompt_ids = prompt_ids[-budget:]
        input_ids = torch.tensor(prompt_ids + target_ids, dtype=torch.long)
        labels = torch.tensor([-100] * len(prompt_ids) + target_ids, dtype=torch.long)
        frames = selected_or_evidence_indices(row, self.num_frames, frame_source=self.frame_source, gt_context=self.gt_context_sec)
        return {
            'row': row,
            'input_ids': input_ids,
            'labels': labels,
            'frame_indices': frames,
            'classifier_text': classifier_query_text(row),
            'classifier_option_texts': classifier_option_texts(row),
            'target': target.strip(),
            'target_index': target_class_index(row),
        }


def collate(batch: list[dict[str, Any]], tokenizer) -> dict[str, Any]:
    max_len = max(x['input_ids'].numel() for x in batch)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_ids = torch.full((len(batch), max_len), int(pad_id), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, item in enumerate(batch):
        n = item['input_ids'].numel()
        input_ids[i, :n] = item['input_ids']
        labels[i, :n] = item['labels']
        attention_mask[i, :n] = 1
    return {
        'input_ids': input_ids,
        'labels': labels,
        'attention_mask': attention_mask,
        'rows': [x['row'] for x in batch],
        'frame_indices': [x['frame_indices'] for x in batch],
        'classifier_texts': [x['classifier_text'] for x in batch],
        'classifier_option_texts': [x['classifier_option_texts'] for x in batch],
        'targets': [x['target'] for x in batch],
        'target_indices': torch.tensor([int(x['target_index']) for x in batch], dtype=torch.long),
    }


class FeatureCache:
    def __init__(self, cache_dir: Path, enabled: bool = True):
        self.cache_dir = cache_dir
        self.enabled = enabled
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def path(self, row: dict[str, Any], frames: list[int], tag: str) -> Path:
        frame_key = ','.join(str(int(x)) for x in sorted(set(frames)))
        key = safe_hash(row['video'] + '|' + frame_key + '|' + tag)
        return self.cache_dir / f'{key}.pt'

    def load(self, row: dict[str, Any], frames: list[int], tag: str):
        if not self.enabled:
            return None
        p = self.path(row, frames, tag)
        if p.exists():
            return torch.load(p, map_location='cpu', weights_only=True)
        return None

    def save(self, row: dict[str, Any], frames: list[int], tag: str, obj: dict[str, torch.Tensor]) -> None:
        if not self.enabled:
            return
        p = self.path(row, frames, tag)
        if p.exists():
            return
        tmp = p.with_suffix(p.suffix + f'.tmp.{os.getpid()}')
        torch.save({k: v.cpu() for k, v in obj.items()}, tmp)
        os.replace(tmp, p)


class VisualFeatureExtractor(nn.Module):
    def __init__(self, args, device: torch.device):
        super().__init__()
        self.args = args
        self.device = device
        self.use_siglip = not args.no_siglip
        self.use_dino = not args.no_dino
        self.train_siglip = bool(args.train_siglip or args.train_siglip_last_n > 0)
        self.train_dino = bool(args.train_dino or args.train_dino_last_n > 0)
        self.trainable_visual = self.train_siglip or self.train_dino
        if self.use_siglip:
            self.siglip = SiglipModel.from_pretrained(str(args.siglip_model), torch_dtype=torch.bfloat16).to(device)
            self.siglip_processor = SiglipImageProcessor.from_pretrained(str(args.siglip_model))
            self.siglip_tokenizer = AutoTokenizer.from_pretrained(str(args.siglip_model))
            self.siglip_dim = int(self.siglip.config.vision_config.hidden_size)
            for p in self.siglip.parameters():
                p.requires_grad_(False)
            self._activate_siglip_trainable()
            self.siglip.train(self.train_siglip)
        else:
            self.siglip = None; self.siglip_processor = None; self.siglip_tokenizer = None; self.siglip_dim = 0
        if self.use_dino:
            if args.dino_model and Path(args.dino_model).exists():
                self.dino = AutoModel.from_pretrained(str(args.dino_model), torch_dtype=torch.bfloat16).to(device)
                self.dino_processor = AutoImageProcessor.from_pretrained(str(args.dino_model))
                hidden_sizes = list(getattr(self.dino.config, 'hidden_sizes', []) or [])
                self.dino_dim = int(getattr(self.dino.config, 'hidden_size', hidden_sizes[-1] if hidden_sizes else 1536))
                self.dino_tag = Path(args.dino_model).name
            elif args.dino_backend == 'dinov2':
                self.dino = Dinov2Model.from_pretrained(str(args.dinov2_processor_model), torch_dtype=torch.bfloat16).to(device)
                self.dino_processor = AutoImageProcessor.from_pretrained(str(args.dinov2_processor_model))
                self.dino_dim = int(self.dino.config.hidden_size)
                self.dino_tag = f'dinov2_{Path(args.dinov2_processor_model).name}'
            else:
                cfg = DINOv3ViTConfig(
                    image_size=args.dino_image_size,
                    patch_size=args.dino_patch_size,
                    hidden_size=args.dino_hidden_size,
                    intermediate_size=args.dino_intermediate_size,
                    num_hidden_layers=args.dino_layers,
                    num_attention_heads=args.dino_heads,
                    num_register_tokens=args.dino_register_tokens,
                )
                self.dino = DINOv3ViTModel(cfg).to(device)
                self.dino_processor = AutoImageProcessor.from_pretrained(str(args.dinov2_processor_model))
                self.dino_dim = int(cfg.hidden_size)
                self.dino_tag = f'dinov3_rand_h{cfg.hidden_size}_l{cfg.num_hidden_layers}_r{cfg.num_register_tokens}'
            for p in self.dino.parameters():
                p.requires_grad_(False)
            self._activate_dino_trainable()
            if self.train_dino and hasattr(self.dino, 'gradient_checkpointing_enable') and getattr(self.dino, 'supports_gradient_checkpointing', False):
                self.dino.gradient_checkpointing_enable()
            self.dino.train(self.train_dino)
        else:
            self.dino = None; self.dino_processor = None; self.dino_dim = 0; self.dino_tag = 'nodino'
        self.text_mode = self._resolve_text_mode(args)
        if self.text_mode == 'siglip':
            self.siglip_text_dim = int(getattr(self.siglip.config, 'text_config').hidden_size)
        elif self.text_mode == 'hash':
            self.siglip_text_dim = int(args.text_hash_dim)
        else:
            self.siglip_text_dim = 0
        self.tag = f"sig{self.siglip_dim}_dino{self.dino_tag}_f{args.num_frames}_k{args.dino_topk_patches}"
        self.cache = FeatureCache(args.feature_cache_dir, enabled=(not args.no_feature_cache and not self.trainable_visual))
        self._eval_frame_cache_enabled = False
        self._eval_frame_cache: dict[tuple[str, int, str], dict[str, torch.Tensor]] = {}
        self._eval_frame_cache_hits = 0
        self._eval_frame_cache_misses = 0

    def _resolve_text_mode(self, args) -> str:
        if getattr(args, 'no_classifier_text_query', False) or args.text_encoder == 'none':
            return 'none'
        if args.text_encoder == 'hash':
            return 'hash'
        if args.text_encoder == 'siglip':
            return 'siglip' if self.use_siglip else 'none'
        if self.use_siglip:
            return 'siglip'
        return 'hash'

    def _last_blocks(self, model: nn.Module):
        candidates = [
            ('encoder', 'layer'),
            ('encoder', 'layers'),
            ('encoder', 'stages'),
            ('vision_model.encoder', 'layers'),
        ]
        for parent_path, attr in candidates:
            obj = model
            ok = True
            for part in parent_path.split('.'):
                obj = getattr(obj, part, None)
                if obj is None:
                    ok = False
                    break
            if ok and hasattr(obj, attr):
                blocks = getattr(obj, attr)
                if hasattr(blocks, '__len__'):
                    return blocks
        return None

    def _activate_siglip_trainable(self) -> None:
        if not self.use_siglip:
            return
        if self.args.train_siglip:
            # Keep SigLIP text features as a stable option/query encoder; tune the vision tower.
            for p in self.siglip.vision_model.parameters():
                p.requires_grad_(True)
        elif self.args.train_siglip_last_n > 0:
            blocks = self._last_blocks(self.siglip.vision_model)
            if blocks is not None:
                for block in blocks[-int(self.args.train_siglip_last_n):]:
                    for p in block.parameters():
                        p.requires_grad_(True)
            for mod_name in ('post_layernorm', 'head'):
                mod = getattr(self.siglip.vision_model, mod_name, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.use_siglip and self.siglip is not None:
            self.siglip.train(mode and self.train_siglip)
        if self.use_dino and self.dino is not None:
            self.dino.train(mode and self.train_dino)
        return self

    def _activate_dino_trainable(self) -> None:
        if not self.use_dino:
            return
        if self.args.train_dino:
            for p in self.dino.parameters():
                p.requires_grad_(True)
        elif self.args.train_dino_last_n > 0:
            blocks = self._last_blocks(self.dino)
            if blocks is not None:
                for block in blocks[-int(self.args.train_dino_last_n):]:
                    for p in block.parameters():
                        p.requires_grad_(True)
            for mod_name in ('layernorm', 'norm', 'pooler'):
                mod = getattr(self.dino, mod_name, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad_(True)

    @torch.no_grad()
    def encode_text_batch(self, texts: list[str]) -> torch.Tensor | None:
        if self.siglip_text_dim <= 0:
            return None
        if self.text_mode == 'hash':
            return hash_text_features(texts, self.siglip_text_dim, self.device)
        if not self.use_siglip or self.siglip_tokenizer is None:
            return None
        inp = self.siglip_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=min(64, int(getattr(self.siglip_tokenizer, 'model_max_length', 64) or 64)),
            return_tensors='pt',
        ).to(self.device)
        try:
            feats = self.siglip.get_text_features(**inp)
        except TypeError:
            feats = self.siglip.get_text_features(input_ids=inp['input_ids'], attention_mask=inp.get('attention_mask'))
        return F.normalize(feats.float(), dim=-1)

    def enable_eval_frame_cache(self) -> None:
        if self.training or any(parameter.requires_grad for parameter in self.parameters()):
            raise RuntimeError('per-frame feature caching is only valid for a frozen eval extractor')
        self._eval_frame_cache_enabled = True
        self.clear_eval_frame_cache(reset_stats=True)

    def clear_eval_frame_cache(self, reset_stats: bool = False) -> None:
        self._eval_frame_cache.clear()
        if reset_stats:
            self._eval_frame_cache_hits = 0
            self._eval_frame_cache_misses = 0

    def eval_frame_cache_stats(self) -> dict[str, int]:
        return {
            'hits': self._eval_frame_cache_hits,
            'misses': self._eval_frame_cache_misses,
            'resident_frames': len(self._eval_frame_cache),
        }

    def _encode_frames(self, row: dict[str, Any], frames: list[int], force_cpu: bool = False) -> dict[str, torch.Tensor]:
        images = read_frames(row['video'], frames)
        out: dict[str, torch.Tensor] = {}
        if self.use_siglip:
            inp = self.siglip_processor(images=images, return_tensors='pt').to(self.device)
            with torch.set_grad_enabled(self.train_siglip):
                sig = self.siglip.vision_model(pixel_values=inp['pixel_values'].to(torch.bfloat16), output_hidden_states=False)
            tokens = sig.last_hidden_state
            out['siglip_cls'] = tokens[:, 0]
            patches = tokens[:, 1:]
            k = min(4, patches.shape[1])
            idx = patches.float().norm(dim=-1).topk(k, dim=1).indices
            out['siglip_patch'] = torch.gather(patches, 1, idx.unsqueeze(-1).expand(-1, -1, patches.shape[-1]))
            if force_cpu or not self.train_siglip:
                out['siglip_cls'] = out['siglip_cls'].float().cpu()
                out['siglip_patch'] = out['siglip_patch'].float().cpu()
        if self.use_dino:
            inp = self.dino_processor(images=images, return_tensors='pt').to(self.device)
            with torch.set_grad_enabled(self.train_dino):
                dino = self.dino(pixel_values=inp['pixel_values'].to(torch.bfloat16))
            hidden = dino.last_hidden_state
            if hidden.dim() == 4:
                patches = hidden.permute(0, 2, 3, 1).reshape(hidden.shape[0], -1, hidden.shape[1])
                cls = getattr(dino, 'pooler_output', None)
                if cls is None:
                    cls = patches.mean(dim=1)
            else:
                cls = hidden[:, 0]
                patches = hidden[:, 1:]
            out['dino_cls'] = cls
            k = min(int(self.args.dino_topk_patches), patches.shape[1])
            idx = patches.float().norm(dim=-1).topk(k, dim=1).indices
            out['dino_patch'] = torch.gather(patches, 1, idx.unsqueeze(-1).expand(-1, -1, patches.shape[-1]))
            if force_cpu or not self.train_dino:
                out['dino_cls'] = out['dino_cls'].float().cpu()
                out['dino_patch'] = out['dino_patch'].float().cpu()
        return out

    def _encode_one_with_eval_frame_cache(self, row: dict[str, Any], frames: list[int]) -> dict[str, torch.Tensor]:
        ordered_frames = [int(frame) for frame in frames]
        missing = []
        for frame in ordered_frames:
            key = (str(row['video']), frame, self.tag)
            if key in self._eval_frame_cache:
                self._eval_frame_cache_hits += 1
            else:
                self._eval_frame_cache_misses += 1
                missing.append(frame)
        missing = sorted(set(missing))
        if missing:
            encoded = self._encode_frames(row, missing, force_cpu=True)
            for position, frame in enumerate(missing):
                self._eval_frame_cache[(str(row['video']), frame, self.tag)] = {
                    name: tensor[position].detach().float().cpu()
                    for name, tensor in encoded.items()
                }
        first = self._eval_frame_cache[(str(row['video']), ordered_frames[0], self.tag)]
        return {
            name: torch.stack(
                [
                    self._eval_frame_cache[(str(row['video']), frame, self.tag)][name]
                    for frame in ordered_frames
                ],
                dim=0,
            )
            for name in first
        }

    def encode_one(self, row: dict[str, Any], frames: list[int]) -> dict[str, torch.Tensor]:
        if self._eval_frame_cache_enabled:
            return self._encode_one_with_eval_frame_cache(row, frames)
        cached = self.cache.load(row, frames, self.tag)
        if cached is not None:
            return cached
        out = self._encode_frames(row, frames)
        self.cache.save(row, frames, self.tag, out)
        return out

    def forward(self, rows: list[dict[str, Any]], frame_indices: list[list[int]]) -> dict[str, torch.Tensor]:
        items = [self.encode_one(r, f) for r, f in zip(rows, frame_indices)]
        keys = items[0].keys()
        out = {}
        for k in keys:
            vals = [x[k] for x in items]
            max_frames = max(v.shape[0] for v in vals)
            padded = []
            for v in vals:
                if v.shape[0] < max_frames:
                    pad_shape = (max_frames - v.shape[0],) + tuple(v.shape[1:])
                    v = torch.cat([v, torch.zeros(pad_shape, dtype=v.dtype, device=v.device)], dim=0)
                padded.append(v)
            out[k] = torch.stack(padded, dim=0).to(self.device, dtype=torch.bfloat16)
        if self.siglip_text_dim > 0:
            text_query = self.encode_text_batch([classifier_query_text(r) for r in rows])
            option_texts = [t for r in rows for t in classifier_option_texts(r)]
            text_options = self.encode_text_batch(option_texts)
            if text_query is not None:
                out['text_query'] = text_query.to(self.device, dtype=torch.bfloat16)
            if text_options is not None:
                out['text_options'] = text_options.reshape(len(rows), 4, -1).to(self.device, dtype=torch.bfloat16)
        return out


class EvidenceQueryAdapter(nn.Module):
    def __init__(self, siglip_dim: int, dino_dim: int, llm_dim: int, adapter_dim: int, prefix_tokens: int, num_heads: int, dropout: float):
        super().__init__()
        self.prefix_tokens = prefix_tokens
        self.llm_dim = llm_dim
        self.parts = nn.ModuleDict()
        in_dims = []
        if siglip_dim > 0:
            self.parts['siglip_cls'] = nn.Linear(siglip_dim, adapter_dim)
            self.parts['siglip_patch'] = nn.Linear(siglip_dim, adapter_dim)
            in_dims.append(siglip_dim)
        if dino_dim > 0:
            self.parts['dino_cls'] = nn.Linear(dino_dim, adapter_dim)
            self.parts['dino_patch'] = nn.Linear(dino_dim, adapter_dim)
            in_dims.append(dino_dim)
        self.query = nn.Parameter(torch.randn(prefix_tokens, adapter_dim) * 0.02)
        layer = nn.TransformerDecoderLayer(d_model=adapter_dim, nhead=num_heads, dim_feedforward=adapter_dim * 4, dropout=dropout, batch_first=True, norm_first=True, activation='gelu')
        self.decoder = nn.TransformerDecoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(adapter_dim)
        self.out = nn.Sequential(nn.Linear(adapter_dim, adapter_dim * 2), nn.GELU(), nn.Linear(adapter_dim * 2, llm_dim))

    def forward(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        toks = []
        for k, proj in self.parts.items():
            if k not in feats:
                continue
            x = feats[k].float()
            if x.dim() == 3:
                # [B, F, D]
                x = proj(x)
            elif x.dim() == 4:
                # [B, F, K, D]
                b, f, kk, d = x.shape
                x = proj(x.reshape(b, f * kk, d))
            toks.append(x)
        memory = torch.cat(toks, dim=1)
        q = self.query.unsqueeze(0).expand(memory.shape[0], -1, -1)
        out = self.decoder(q, memory)
        return self.out(self.norm(out))


class EvidenceClassifier(nn.Module):
    def __init__(self, siglip_dim: int, dino_dim: int, text_dim: int, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.parts = nn.ModuleDict()
        if siglip_dim > 0:
            self.parts['siglip_cls'] = nn.Linear(siglip_dim, hidden_dim)
            self.parts['siglip_patch'] = nn.Linear(siglip_dim, hidden_dim)
        if dino_dim > 0:
            self.parts['dino_cls'] = nn.Linear(dino_dim, hidden_dim)
            self.parts['dino_patch'] = nn.Linear(dino_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4, dropout=dropout, batch_first=True, norm_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.text_query = nn.Linear(text_dim, hidden_dim) if text_dim > 0 else None
        self.text_option = nn.Linear(text_dim, hidden_dim) if text_dim > 0 else None
        self.option_pos = nn.Embedding(4, hidden_dim)
        self.query_emb = nn.Embedding(2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.answer_score = nn.Linear(hidden_dim, 1)
        self.answer_head = nn.Linear(hidden_dim, 4)
        self.support_head = nn.Linear(hidden_dim, 2)

    def forward(self, feats: dict[str, torch.Tensor], objective_ids: torch.Tensor) -> torch.Tensor:
        toks = []
        for k, proj in self.parts.items():
            if k not in feats:
                continue
            x = feats[k].float()
            if x.dim() == 3:
                x = proj(x)
            elif x.dim() == 4:
                b, f, kk, d = x.shape
                x = proj(x.reshape(b, f * kk, d))
            toks.append(x)
        memory = torch.cat(toks, dim=1)
        if self.text_option is not None and 'text_options' in feats:
            pos = torch.arange(4, device=memory.device).unsqueeze(0)
            opt = self.text_option(feats['text_options'].float()) + self.option_pos(pos)
            opt_out = self.encoder(torch.cat([opt, memory], dim=1))[:, :4]
            ans = self.answer_score(self.norm(opt_out)).squeeze(-1)
        else:
            q = self.query_emb(torch.zeros_like(objective_ids)).unsqueeze(1)
            out = self.encoder(torch.cat([q, memory], dim=1))[:, 0]
            ans = self.answer_head(self.norm(out))
        if self.text_query is not None and 'text_query' in feats:
            q = self.text_query(feats['text_query'].float()) + self.query_emb(objective_ids)
        else:
            q = self.query_emb(objective_ids)
        supp_out = self.encoder(torch.cat([q.unsqueeze(1), memory], dim=1))[:, 0]
        supp = self.support_head(self.norm(supp_out))
        return ans, supp


class MedeVReader(nn.Module):
    def __init__(self, args, device: torch.device):
        super().__init__()
        self.args = args
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(str(args.qwen_model), trust_remote_code=True)
        if args.classifier_only and args.no_llm_load:
            self.qwen = None
        else:
            self.qwen = Qwen3VLForConditionalGeneration.from_pretrained(str(args.qwen_model), dtype=torch.bfloat16).to(device)
            # We use only the text decoder with injected visual prefix tokens.
            if hasattr(self.qwen.model, 'visual'):
                self.qwen.model.visual.requires_grad_(False)
            self.qwen.config.use_cache = False
            self.qwen.model.language_model.gradient_checkpointing_enable()
            for p in self.qwen.model.language_model.parameters():
                p.requires_grad_(False)
            for p in self.qwen.lm_head.parameters():
                p.requires_grad_(False)
            if args.llm_lora_r > 0:
                if LoraConfig is None or get_peft_model is None:
                    raise RuntimeError('peft is required for --llm-lora-r > 0')
                lora_cfg = LoraConfig(
                    r=int(args.llm_lora_r),
                    lora_alpha=int(args.llm_lora_alpha),
                    lora_dropout=float(args.llm_lora_dropout),
                    bias='none',
                    target_modules=[x.strip() for x in args.llm_lora_targets.split(',') if x.strip()],
                )
                self.qwen.model.language_model = get_peft_model(self.qwen.model.language_model, lora_cfg)
            elif not args.freeze_llm and args.train_last_n_layers > 0:
                # Keep most of Qwen frozen; train the last N decoder blocks plus final norm/lm_head for stronger reader adaptation.
                layers = self.qwen.model.language_model.layers
                for layer in layers[-int(args.train_last_n_layers):]:
                    for p in layer.parameters():
                        p.requires_grad_(True)
                for p in self.qwen.model.language_model.norm.parameters():
                    p.requires_grad_(True)
                for p in self.qwen.lm_head.parameters():
                    p.requires_grad_(True)
            if args.activate_extra_layers > 0:
                # Activate additional frozen layers in forward pass to use spare memory/compute without optimizing them.
                extra = int(args.activate_extra_layers)
                keep_from = max(0, len(self.qwen.model.language_model.layers) - int(args.train_last_n_layers) - extra)
                for layer in self.qwen.model.language_model.layers[keep_from: -int(args.train_last_n_layers) if int(args.train_last_n_layers) > 0 else None]:
                    for p in layer.parameters():
                        p.requires_grad_(False)
        self.extractor = VisualFeatureExtractor(args, device)
        if args.classifier_only:
            self.adapter = EvidenceClassifier(self.extractor.siglip_dim, self.extractor.dino_dim, self.extractor.siglip_text_dim, args.adapter_dim, args.adapter_heads, args.dropout).to(device)
        else:
            llm_dim = int(self.qwen.config.text_config.hidden_size)
            self.adapter = EvidenceQueryAdapter(self.extractor.siglip_dim, self.extractor.dino_dim, llm_dim, args.adapter_dim, args.prefix_tokens, args.adapter_heads, args.dropout).to(device)

    def trainable_parameters(self):
        for p in self.adapter.parameters():
            yield p
        for p in self.extractor.parameters():
            if p.requires_grad:
                yield p
        if self.qwen is not None:
            for p in self.qwen.model.language_model.parameters():
                if p.requires_grad:
                    yield p
            for p in self.qwen.lm_head.parameters():
                if p.requires_grad:
                    yield p

    def forward(self, batch: dict[str, Any]) -> Any:
        if self.args.classifier_only:
            feats = self.extractor(batch['rows'], batch['frame_indices'])
            objective_ids = torch.tensor([1 if r.get('objective') == 'support' else 0 for r in batch['rows']], dtype=torch.long, device=self.device)
            target_indices = batch['target_indices'].to(self.device)
            ans_logits, supp_logits = self.adapter(feats, objective_ids)
            return ans_logits, supp_logits, objective_ids, target_indices
        input_ids = batch['input_ids'].to(self.device)
        labels = batch['labels'].to(self.device)
        attention_mask = batch['attention_mask'].to(self.device)
        feats = self.extractor(batch['rows'], batch['frame_indices'])
        prefix = self.adapter(feats).to(dtype=torch.bfloat16)
        text_emb = self.qwen.model.language_model.embed_tokens(input_ids)
        inputs_embeds = torch.cat([prefix, text_emb], dim=1)
        bsz = input_ids.shape[0]
        prefix_mask = torch.ones((bsz, prefix.shape[1]), dtype=attention_mask.dtype, device=self.device)
        attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)
        prefix_labels = torch.full((bsz, prefix.shape[1]), -100, dtype=labels.dtype, device=self.device)
        labels = torch.cat([prefix_labels, labels], dim=1)
        return self.qwen.model.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False), labels

    def zero_visual_feats(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows = batch['rows']
        frame_indices = batch.get('frame_indices') or [[] for _ in rows]
        bsz = len(rows)
        frame_count = max(1, max((len(x) for x in frame_indices), default=int(self.args.num_frames or 1)))
        feats: dict[str, torch.Tensor] = {}
        if self.extractor.use_siglip and int(self.extractor.siglip_dim or 0) > 0:
            dim = int(self.extractor.siglip_dim)
            feats['siglip_cls'] = torch.zeros((bsz, frame_count, dim), dtype=torch.bfloat16, device=self.device)
            feats['siglip_patch'] = torch.zeros((bsz, frame_count, 4, dim), dtype=torch.bfloat16, device=self.device)
        if self.extractor.use_dino and int(self.extractor.dino_dim or 0) > 0:
            dim = int(self.extractor.dino_dim)
            topk = max(1, int(getattr(self.args, 'dino_topk_patches', 1) or 1))
            feats['dino_cls'] = torch.zeros((bsz, frame_count, dim), dtype=torch.bfloat16, device=self.device)
            feats['dino_patch'] = torch.zeros((bsz, frame_count, topk, dim), dtype=torch.bfloat16, device=self.device)
        if not feats:
            raise RuntimeError('No visual tower is enabled; cannot build zero visual features.')
        return feats

    def prompt_tensors(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        input_ids = batch['input_ids']
        labels = batch['labels']
        prompt_lens = []
        for lab in labels:
            nz = torch.nonzero(lab != -100, as_tuple=False).flatten()
            prompt_lens.append(int(nz[0].item()) if nz.numel() else int(lab.numel()))
        max_prompt = max(prompt_lens)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        prompts = torch.full((len(prompt_lens), max_prompt), int(pad_id), dtype=torch.long)
        masks = torch.zeros_like(prompts)
        for i, n in enumerate(prompt_lens):
            prompts[i, :n] = input_ids[i, :n].cpu()
            masks[i, :n] = 1
        return prompts.to(self.device), masks.to(self.device), prompt_lens

    def choice_logits(self, batch: dict[str, Any], zero_visual: bool = False) -> torch.Tensor:
        if self.args.classifier_only:
            feats = self.zero_visual_feats(batch) if zero_visual else self.extractor(batch['rows'], batch['frame_indices'])
            objective_ids = torch.tensor([1 if r.get('objective') == 'support' else 0 for r in batch['rows']], dtype=torch.long, device=self.device)
            ans_logits, _ = self.adapter(feats, objective_ids)
            return ans_logits
        prompts, masks, prompt_lens = self.prompt_tensors(batch)
        feats = self.zero_visual_feats(batch) if zero_visual else self.extractor(batch['rows'], batch['frame_indices'])
        prefix = self.adapter(feats).to(dtype=torch.bfloat16)
        text_emb = self.qwen.model.language_model.embed_tokens(prompts)
        inputs_embeds = torch.cat([prefix, text_emb], dim=1)
        attn = torch.cat([torch.ones((len(prompt_lens), prefix.shape[1]), dtype=masks.dtype, device=self.device), masks], dim=1)
        hidden = self.qwen.model.language_model(inputs_embeds=inputs_embeds, attention_mask=attn, use_cache=False)
        logits = self.qwen.lm_head(hidden.last_hidden_state)
        pos = prefix.shape[1] + torch.tensor(prompt_lens, device=self.device) - 1
        next_logits = logits[torch.arange(len(prompt_lens), device=self.device), pos]
        ids = [self.tokenizer.encode(x, add_special_tokens=False)[0] for x in [' A', ' B', ' C', ' D']]
        return next_logits[:, ids].float()

    def shortcut_uniform_loss(self, batch: dict[str, Any]) -> torch.Tensor:
        logits = self.choice_logits(batch, zero_visual=True)
        answer_mask = torch.tensor(
            [r.get('objective') not in {'support', 'finding'} for r in batch['rows']],
            dtype=torch.bool,
            device=logits.device,
        )
        if not bool(answer_mask.any()):
            return logits.sum() * 0.0
        logits = logits[answer_mask]
        target = torch.full_like(logits, 1.0 / logits.shape[-1])
        return F.kl_div(F.log_softmax(logits, dim=-1), target, reduction='batchmean')

    def shortcut_random_ce_loss(self, batch: dict[str, Any]) -> torch.Tensor:
        logits = self.choice_logits(batch, zero_visual=True)
        answer_mask = torch.tensor(
            [r.get('objective') not in {'support', 'finding'} for r in batch['rows']],
            dtype=torch.bool,
            device=logits.device,
        )
        if not bool(answer_mask.any()):
            return logits.sum() * 0.0
        logits = logits[answer_mask]
        random_targets = torch.randint(0, logits.shape[-1], (logits.shape[0],), dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, random_targets)

    def visual_choice_loss(self, batch: dict[str, Any]) -> torch.Tensor:
        logits = self.choice_logits(batch, zero_visual=False)
        answer_mask = torch.tensor(
            [r.get('objective') not in {'support', 'finding'} for r in batch['rows']],
            dtype=torch.bool,
            device=logits.device,
        )
        if not bool(answer_mask.any()):
            return logits.sum() * 0.0
        return F.cross_entropy(logits[answer_mask], batch['target_indices'].to(logits.device)[answer_mask])

    def combined_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        main = self.loss(batch)
        parts = {'main_loss': float(main.detach().item())}
        total = main
        shortcut_weight = float(getattr(self.args, 'shortcut_kl_weight', 0.0) or 0.0)
        shortcut_random_weight = float(getattr(self.args, 'shortcut_random_ce_weight', 0.0) or 0.0)
        if shortcut_weight > 0.0 or shortcut_random_weight > 0.0:
            logits = self.choice_logits(batch, zero_visual=True)
            answer_mask = torch.tensor(
                [r.get('objective') not in {'support', 'finding'} for r in batch['rows']],
                dtype=torch.bool,
                device=logits.device,
            )
            logits = logits[answer_mask]
            if logits.numel() > 0 and shortcut_weight > 0.0:
                target = torch.full_like(logits, 1.0 / logits.shape[-1])
                shortcut = F.kl_div(F.log_softmax(logits, dim=-1), target, reduction='batchmean')
                total = total + shortcut_weight * shortcut
                parts['shortcut_kl'] = float(shortcut.detach().item())
            if logits.numel() > 0 and shortcut_random_weight > 0.0:
                random_targets = torch.randint(0, logits.shape[-1], (logits.shape[0],), dtype=torch.long, device=logits.device)
                shortcut_random = F.cross_entropy(logits, random_targets)
                total = total + shortcut_random_weight * shortcut_random
                parts['shortcut_random_ce'] = float(shortcut_random.detach().item())
        visual_choice_weight = float(getattr(self.args, 'visual_choice_ce_weight', 0.0) or 0.0)
        if visual_choice_weight > 0.0:
            visual_choice = self.visual_choice_loss(batch)
            total = total + visual_choice_weight * visual_choice
            parts['visual_choice_ce'] = float(visual_choice.detach().item())
        parts['total_loss'] = float(total.detach().item())
        return total, parts

    def loss(self, batch: dict[str, Any]) -> torch.Tensor:
        if self.args.classifier_only:
            feats = self.extractor(batch['rows'], batch['frame_indices'])
            objective_ids = torch.tensor([1 if r.get('objective') == 'support' else 0 for r in batch['rows']], dtype=torch.long, device=self.device)
            target_indices = batch['target_indices'].to(self.device)
            ans_logits, supp_logits = self.adapter(feats, objective_ids)
            ans_mask = objective_ids == 0
            supp_mask = objective_ids == 1
            losses = []
            if ans_mask.any():
                losses.append(F.cross_entropy(ans_logits[ans_mask], target_indices[ans_mask]))
            if supp_mask.any():
                losses.append(F.cross_entropy(supp_logits[supp_mask], target_indices[supp_mask].clamp(max=1)))
            return torch.stack(losses).mean()
        hidden, labels = self.forward(batch)
        logits = self.qwen.lm_head(hidden.last_hidden_state)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)

    @torch.no_grad()
    def predict_batch(self, batch: dict[str, Any]) -> list[str]:
        self.eval()
        if self.args.classifier_only:
            with torch.no_grad():
                feats = self.extractor(batch['rows'], batch['frame_indices'])
                objective_ids = torch.tensor([1 if r.get('objective') == 'support' else 0 for r in batch['rows']], dtype=torch.long, device=self.device)
                ans_logits, supp_logits = self.adapter(feats, objective_ids)
                out = []
                for i, row in enumerate(batch['rows']):
                    if row.get('objective') == 'support':
                        out.append(['yes', 'no'][int(supp_logits[i].argmax().item())])
                    else:
                        out.append(['A', 'B', 'C', 'D'][int(ans_logits[i].argmax().item())])
                return out
        input_ids = batch['input_ids'].to(self.device)
        # Strip target tokens for eval by cutting at first supervised label.
        prompts, masks, prompt_lens = self.prompt_tensors(batch)
        with torch.no_grad():
            feats = self.extractor(batch['rows'], batch['frame_indices'])
            prefix = self.adapter(feats).to(dtype=torch.bfloat16)
            text_emb = self.qwen.model.language_model.embed_tokens(prompts)
            inputs_embeds = torch.cat([prefix, text_emb], dim=1)
            attn = torch.cat([torch.ones((len(prompt_lens), prefix.shape[1]), dtype=masks.dtype, device=self.device), masks], dim=1)
            hidden = self.qwen.model.language_model(inputs_embeds=inputs_embeds, attention_mask=attn, use_cache=False)
            logits = self.qwen.lm_head(hidden.last_hidden_state)
            next_logits = logits[torch.arange(len(prompt_lens), device=self.device), prefix.shape[1] + torch.tensor(prompt_lens, device=self.device) - 1]
            if batch['rows'][0].get('objective') == 'support':
                cand = [' yes', ' no']
            else:
                cand = [' A', ' B', ' C', ' D']
            ids = [self.tokenizer.encode(x, add_special_tokens=False)[0] for x in cand]
            pred_idx = next_logits[:, ids].argmax(dim=-1).tolist()
            return [cand[i].strip() for i in pred_idx]


def evaluate(model: MedeVReader, loader: DataLoader, max_batches: int | None = None) -> dict[str, float]:
    correct = 0; total = 0; caption_total = 0; loss_sum = 0.0; loss_n = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            loss = model.loss(batch)
            loss_sum += float(loss.item()); loss_n += 1
            needs_discrete_pred = any(row.get('objective') != 'finding' for row in batch['rows'])
            preds = model.predict_batch(batch) if needs_discrete_pred else [''] * len(batch['rows'])
            for pred, target, row in zip(preds, batch['targets'], batch['rows']):
                if row.get('objective') == 'finding':
                    caption_total += 1
                    continue
                if row.get('objective') == 'support':
                    gold = 'yes' if row.get('support_label') == 'supported' else 'no'
                else:
                    gold = str(row.get('answer', '')).strip().upper()[:1]
                correct += int(pred.strip().lower() == gold.strip().lower())
                total += 1
    return {
        'loss': loss_sum / max(loss_n, 1),
        'acc': correct / max(total, 1),
        'correct': correct,
        'total': total,
        'caption_total': caption_total,
        'loss_sum': loss_sum,
        'loss_batches': loss_n,
    }


def reduce_eval_metrics(metrics: dict[str, float], device: torch.device) -> dict[str, float]:
    if not (get_world_size() > 1 and dist.is_initialized()):
        return metrics
    vals = torch.tensor(
        [
            float(metrics.get('correct', 0.0)),
            float(metrics.get('total', 0.0)),
            float(metrics.get('loss_sum', 0.0)),
            float(metrics.get('loss_batches', 0.0)),
        ],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(vals, op=dist.ReduceOp.SUM)
    correct, total, loss_sum, loss_batches = vals.tolist()
    return {
        'loss': loss_sum / max(loss_batches, 1.0),
        'acc': correct / max(total, 1.0),
        'correct': int(correct),
        'total': int(total),
        'loss_sum': loss_sum,
        'loss_batches': int(loss_batches),
    }


def lm_loss_from_hidden(model: MedeVReader, hidden: Any, labels: torch.Tensor) -> torch.Tensor:
    logits = model.qwen.lm_head(hidden.last_hidden_state)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)


def classifier_loss_from_outputs(outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    ans_logits, supp_logits, objective_ids, target_indices = outputs
    ans_mask = objective_ids == 0
    supp_mask = objective_ids == 1
    losses = []
    if ans_mask.any():
        losses.append(F.cross_entropy(ans_logits[ans_mask], target_indices[ans_mask]))
    if supp_mask.any():
        losses.append(F.cross_entropy(supp_logits[supp_mask], target_indices[supp_mask].clamp(max=1)))
    return torch.stack(losses).mean()


def save_checkpoint(model: MedeVReader, args, out_dir: Path, step: int, metrics: dict[str, Any] | None = None) -> None:
    if not is_main():
        return
    ckpt = out_dir / f'checkpoint-{step}'
    ckpt.mkdir(parents=True, exist_ok=True)
    adapter_state = model.adapter.module.state_dict() if hasattr(model.adapter, 'module') else model.adapter.state_dict()
    qwen_trainable = {}
    visual_trainable = {}
    if not args.classifier_only:
        for name, param in model.qwen.model.language_model.named_parameters():
            if param.requires_grad:
                qwen_trainable[f'language_model.{name}'] = param.detach().cpu()
        for name, param in model.qwen.lm_head.named_parameters():
            if param.requires_grad:
                qwen_trainable[f'lm_head.{name}'] = param.detach().cpu()
        if args.llm_lora_r > 0 and hasattr(model.qwen.model.language_model, 'save_pretrained'):
            model.qwen.model.language_model.save_pretrained(ckpt / 'llm_lora')
    if args.save_visual:
        for name, param in model.extractor.named_parameters():
            if param.requires_grad or getattr(args, 'save_frozen_visual', False):
                visual_trainable[name] = param.detach().cpu()
    payload = {
        'adapter': adapter_state,
        'qwen_trainable': qwen_trainable,
        'visual_trainable': visual_trainable,
        'args': vars(args),
        'metrics': metrics or {},
        'step': step,
    }
    torch.save(payload, ckpt / 'adapter.pt')
    model.tokenizer.save_pretrained(ckpt)
    (ckpt / 'summary.json').write_text(json.dumps({'step': step, 'metrics': metrics or {}, 'qwen_trainable_tensors': len(qwen_trainable), 'visual_trainable_tensors': len(visual_trainable), 'args': vars(args)}, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')
    latest = out_dir / 'latest.pt'
    torch.save(payload, latest)


def load_init_checkpoint(model: MedeVReader, ckpt_path: Path, load_qwen: bool = True, load_visual: bool = True) -> dict[str, Any]:
    payload = read_reader_checkpoint(ckpt_path)
    info: dict[str, Any] = {'path': str(ckpt_path)}
    if 'adapter' in payload:
        missing, unexpected = model.adapter.load_state_dict(payload['adapter'], strict=False)
        info['adapter_missing'] = len(missing)
        info['adapter_unexpected'] = len(unexpected)
    if load_qwen and model.qwen is not None and payload.get('qwen_trainable'):
        qwen_state = {}
        head_state = {}
        for name, tensor in payload['qwen_trainable'].items():
            if name.startswith('language_model.'):
                qwen_state[name[len('language_model.'):]] = tensor
            elif name.startswith('lm_head.'):
                head_state[name[len('lm_head.'):]] = tensor
        if qwen_state:
            missing, unexpected = model.qwen.model.language_model.load_state_dict(qwen_state, strict=False)
            info['qwen_missing'] = len(missing)
            info['qwen_unexpected'] = len(unexpected)
        if head_state:
            missing, unexpected = model.qwen.lm_head.load_state_dict(head_state, strict=False)
            info['lm_head_missing'] = len(missing)
            info['lm_head_unexpected'] = len(unexpected)
    if load_visual and payload.get('visual_trainable'):
        missing, unexpected = model.extractor.load_state_dict(payload['visual_trainable'], strict=False)
        info['visual_missing'] = len(missing)
        info['visual_unexpected'] = len(unexpected)
    info['source_step'] = payload.get('step')
    info['source_metrics'] = payload.get('metrics', {})
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-data', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--val-data', type=Path, default=DEFAULT_VAL)
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--siglip-model', type=Path, default=DEFAULT_SIGLIP)
    ap.add_argument('--dino-model', default=os.environ.get('DINO_MODEL', 'facebook/dinov3-convnext-large-pretrain-lvd1689m'))
    ap.add_argument('--dino-backend', choices=['dinov3', 'dinov2'], default='dinov2')
    ap.add_argument('--dinov2-processor-model', type=Path, default=DEFAULT_DINOV2)
    ap.add_argument('--qwen-model', type=Path, default=DEFAULT_QWEN)
    ap.add_argument('--feature-cache-dir', type=Path, default=METHOD_ROOT / 'outputs/features/medev_dinov3_siglip_qtr64_v1')
    ap.add_argument('--num-frames', type=int, default=64)
    ap.add_argument('--frame-source', choices=['selected_or_evidence', 'gt_evidence'], default='selected_or_evidence')
    ap.add_argument('--gt-context-sec', type=float, default=0.0)
    ap.add_argument('--dino-topk-patches', type=int, default=4)
    ap.add_argument('--dino-image-size', type=int, default=224)
    ap.add_argument('--dino-patch-size', type=int, default=16)
    ap.add_argument('--dino-hidden-size', type=int, default=768)
    ap.add_argument('--dino-intermediate-size', type=int, default=3072)
    ap.add_argument('--dino-layers', type=int, default=12)
    ap.add_argument('--dino-heads', type=int, default=12)
    ap.add_argument('--dino-register-tokens', type=int, default=4)
    ap.add_argument('--adapter-dim', type=int, default=1024)
    ap.add_argument('--adapter-heads', type=int, default=8)
    ap.add_argument('--prefix-tokens', type=int, default=128)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--max-text-len', type=int, default=768)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--max-steps', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--grad-accum', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--warmup-ratio', type=float, default=0.05)
    ap.add_argument('--num-workers', type=int, default=2)
    ap.add_argument('--log-steps', type=int, default=10)
    ap.add_argument('--eval-steps', type=int, default=200)
    ap.add_argument('--save-steps', type=int, default=200)
    ap.add_argument('--eval-batches', type=int, default=64)
    ap.add_argument('--train-limit', type=int, default=None)
    ap.add_argument('--val-limit', type=int, default=None)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--freeze-llm', action='store_true')
    ap.add_argument('--train-last-n-layers', type=int, default=0)
    ap.add_argument('--classifier-only', action='store_true')
    ap.add_argument('--no-llm-load', action='store_true')
    ap.add_argument('--train-dino', action='store_true')
    ap.add_argument('--train-dino-last-n', type=int, default=0)
    ap.add_argument('--train-siglip', action='store_true')
    ap.add_argument('--train-siglip-last-n', type=int, default=0)
    ap.add_argument('--llm-lora-r', type=int, default=0)
    ap.add_argument('--llm-lora-alpha', type=int, default=32)
    ap.add_argument('--llm-lora-dropout', type=float, default=0.05)
    ap.add_argument('--llm-lora-targets', default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj')
    ap.add_argument('--text-encoder', choices=['auto', 'siglip', 'hash', 'none'], default='auto')
    ap.add_argument('--text-hash-dim', type=int, default=1024)
    ap.add_argument('--visual-lr', type=float, default=0.0)
    ap.add_argument('--qwen-lr', type=float, default=0.0)
    ap.add_argument('--save-visual', action='store_true')
    ap.add_argument('--save-frozen-visual', action='store_true')
    ap.add_argument('--init-checkpoint', type=Path, default=None)
    ap.add_argument('--no-init-qwen', action='store_true')
    ap.add_argument('--no-init-visual', action='store_true')
    ap.add_argument('--no-classifier-text-query', action='store_true')
    ap.add_argument('--activate-extra-layers', type=int, default=0)
    ap.add_argument('--no-feature-cache', action='store_true')
    ap.add_argument('--no-siglip', action='store_true')
    ap.add_argument('--no-dino', action='store_true')
    ap.add_argument('--shuffle-options-prob', type=float, default=0.0)
    ap.add_argument('--shortcut-kl-weight', type=float, default=0.0)
    ap.add_argument('--shortcut-random-ce-weight', type=float, default=0.0)
    ap.add_argument('--visual-choice-ce-weight', type=float, default=0.0)
    args = ap.parse_args()

    set_seed(args.seed + get_rank())
    if get_world_size() > 1 and not dist.is_initialized():
        dist.init_process_group(backend='nccl', timeout=timedelta(hours=6))
    if torch.cuda.is_available():
        torch.cuda.set_device(get_local_rank())
    device = torch.device('cuda', get_local_rank()) if torch.cuda.is_available() else torch.device('cpu')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'args.json').write_text(json.dumps(vars(args), indent=2, default=str) + '\n')
    model = MedeVReader(args, device)
    if args.init_checkpoint is not None:
        init_info = load_init_checkpoint(model, args.init_checkpoint, load_qwen=not args.no_init_qwen, load_visual=not args.no_init_visual)
        log(json.dumps({'event': 'loaded_init_checkpoint', **init_info}, ensure_ascii=False, default=str))
    train_ds = EvidenceDataset(
        args.train_data,
        model.tokenizer,
        args.num_frames,
        args.max_text_len,
        args.train_limit,
        args.seed,
        args.frame_source,
        args.gt_context_sec,
        shuffle_options_prob=args.shuffle_options_prob,
    )
    if args.num_shards > 1:
        train_ds.rows = [r for i, r in enumerate(train_ds.rows) if i % args.num_shards == args.shard_id]
    val_ds = EvidenceDataset(args.val_data, model.tokenizer, args.num_frames, args.max_text_len, args.val_limit, args.seed, args.frame_source, args.gt_context_sec)
    if args.num_shards > 1:
        val_ds.rows = [r for i, r in enumerate(val_ds.rows) if i % args.num_shards == args.shard_id]
    train_sampler = DistributedSampler(train_ds, num_replicas=get_world_size(), rank=get_rank(), shuffle=True, seed=args.seed) if get_world_size() > 1 else None
    val_sampler = DistributedSampler(val_ds, num_replicas=get_world_size(), rank=get_rank(), shuffle=False, seed=args.seed) if get_world_size() > 1 else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=(train_sampler is None), sampler=train_sampler, num_workers=args.num_workers, collate_fn=lambda b: collate(b, model.tokenizer), pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, sampler=val_sampler, num_workers=max(0, min(args.num_workers, 2)), collate_fn=lambda b: collate(b, model.tokenizer), pin_memory=True)

    adapter_params = [p for p in model.adapter.parameters() if p.requires_grad]
    visual_params = [p for p in model.extractor.parameters() if p.requires_grad]
    qwen_params = []
    if model.qwen is not None:
        qwen_params = [p for p in list(model.qwen.model.language_model.parameters()) + list(model.qwen.lm_head.parameters()) if p.requires_grad]
    params = adapter_params + visual_params + qwen_params
    param_groups = []
    if adapter_params:
        param_groups.append({'params': adapter_params, 'lr': args.lr, 'weight_decay': args.weight_decay})
    if visual_params:
        param_groups.append({'params': visual_params, 'lr': args.visual_lr if args.visual_lr > 0 else args.lr, 'weight_decay': args.weight_decay})
    if qwen_params:
        param_groups.append({'params': qwen_params, 'lr': args.qwen_lr if args.qwen_lr > 0 else args.lr, 'weight_decay': args.weight_decay})
    opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    train_model = model
    if get_world_size() > 1:
        train_model = DDP(model, device_ids=[get_local_rank()], output_device=get_local_rank(), find_unused_parameters=bool(args.classifier_only))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(len(train_loader) * args.epochs / max(args.grad_accum, 1))
    warmup = int(total_steps * args.warmup_ratio)
    def lr_lambda(step: int):
        if step < warmup:
            return max(1e-3, step / max(warmup, 1))
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    log(json.dumps({
        'event': 'startup',
        'train_rows': len(train_ds),
        'val_rows': len(val_ds),
        'trainable_params': sum(p.numel() for p in params),
        'adapter_trainable_params': sum(p.numel() for p in adapter_params),
        'visual_trainable_params': sum(p.numel() for p in visual_params),
        'qwen_trainable_params': sum(p.numel() for p in qwen_params),
        'total_steps': total_steps,
        'device': str(device),
        'world_size': get_world_size(),
        'rank': get_rank(),
    }, ensure_ascii=False))
    metrics_path = args.out_dir / 'train_metrics.jsonl'
    step = 0; accum = 0; running = 0.0; running_n = 0; start = time.time()
    running_parts: dict[str, float] = {}
    use_combined_loss = bool(args.shortcut_kl_weight > 0.0 or args.shortcut_random_ce_weight > 0.0 or args.visual_choice_ce_weight > 0.0)
    if use_combined_loss and get_world_size() > 1:
        raise RuntimeError('shortcut suppression continuation currently supports single-process training only.')
    train_model.train()
    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        for batch in train_loader:
            if get_world_size() > 1:
                if args.classifier_only:
                    loss = classifier_loss_from_outputs(train_model(batch)) / max(args.grad_accum, 1)
                else:
                    hidden, labels = train_model(batch)
                    loss = lm_loss_from_hidden(model, hidden, labels) / max(args.grad_accum, 1)
            else:
                if use_combined_loss:
                    raw_loss, parts = model.combined_loss(batch)
                    for k, v in parts.items():
                        running_parts[k] = running_parts.get(k, 0.0) + float(v)
                    loss = raw_loss / max(args.grad_accum, 1)
                else:
                    loss = model.loss(batch) / max(args.grad_accum, 1)
            loss.backward()
            running += float(loss.item()) * max(args.grad_accum, 1)
            running_n += 1
            accum += 1
            if accum % args.grad_accum != 0:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_steps == 0 or step == 1:
                rec = {'step': step, 'epoch': epoch, 'loss': running / max(running_n, 1), 'lr': sched.get_last_lr()[0], 'elapsed': time.time() - start}
                if running_parts:
                    for k, v in sorted(running_parts.items()):
                        rec[k] = v / max(running_n, 1)
                    running_parts = {}
                running = 0.0; running_n = 0
                if torch.cuda.is_available():
                    rec['gpu_mem_gb'] = torch.cuda.max_memory_allocated() / 1024**3
                if is_main():
                    with metrics_path.open('a', encoding='utf-8') as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    log(json.dumps(rec, ensure_ascii=False))
            if step % args.eval_steps == 0 or step == total_steps:
                model.eval()
                val = reduce_eval_metrics(evaluate(model, val_loader, max_batches=args.eval_batches), device)
                if is_main():
                    rec = {'step': step, **{f'val_{k}': v for k, v in val.items() if k not in {'loss_sum', 'loss_batches'}}}
                    with metrics_path.open('a', encoding='utf-8') as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    log(json.dumps(rec, ensure_ascii=False))
                train_model.train()
            if step % args.save_steps == 0 or step == total_steps:
                save_checkpoint(model, args, args.out_dir, step, {'step': step})
            if step >= total_steps:
                break
        if step >= total_steps:
            break
    if get_world_size() > 1:
        dist.barrier()
    model.eval()
    final = reduce_eval_metrics(evaluate(model, val_loader, max_batches=None), device)
    save_checkpoint(model, args, args.out_dir, step, final)
    log(json.dumps({'event': 'done', 'step': step, 'final': final}, ensure_ascii=False))
    if get_world_size() > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
