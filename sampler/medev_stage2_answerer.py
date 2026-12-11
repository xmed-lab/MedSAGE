from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch

from scripts.reader import load_model  # noqa: E402
from scripts.train_medev_evidence_adapter import (  # noqa: E402
    answer_prompt,
    normalize_prompt_with_chat,
    target_class_index,
    target_text,
)


def _uniform_pick(values: list[int], max_items: int | None) -> list[int]:
    if max_items is None or len(values) <= max_items:
        return values
    if max_items <= 0:
        return []
    if max_items == 1:
        return [values[len(values) // 2]]
    idx = torch.linspace(0, len(values) - 1, max_items).round().to(torch.long).tolist()
    out: list[int] = []
    seen = set()
    for i in idx:
        val = values[int(i)]
        if val not in seen:
            out.append(val)
            seen.add(val)
    for val in values:
        if len(out) >= max_items:
            break
        if val not in seen:
            out.append(val)
            seen.add(val)
    return out[:max_items]


class FrozenMedeVStage2Answerer:
    """Stage2 DINOv3+Qwen evidence adapter used as a frozen sampler-RL reward model."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: torch.device | str = "cuda",
        max_new_tokens: int = 8,
        max_text_len: int | None = None,
    ):
        del max_new_tokens  # Stage2 predicts A/B/C/D from next-token logits.
        self.device = torch.device(device)
        self.model = load_model(Path(checkpoint), self.device)
        self.tokenizer = self.model.tokenizer
        cfg = self.model._eval_cfg  # type: ignore[attr-defined]
        self.max_text_len = int(max_text_len or getattr(cfg, "max_text_len", 1024))

    def _make_batch(self, row: dict, frame_indices: list[int]) -> dict:
        content = answer_prompt(row)
        prompt = normalize_prompt_with_chat(self.tokenizer, content)
        target = target_text(row)
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        target_ids = self.tokenizer.encode(target, add_special_tokens=False)
        budget = max(8, self.max_text_len - len(target_ids))
        prompt_ids = prompt_ids[-budget:]
        input_ids = torch.tensor(prompt_ids + target_ids, dtype=torch.long).unsqueeze(0)
        labels = torch.tensor([-100] * len(prompt_ids) + target_ids, dtype=torch.long).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "rows": [row],
            "frame_indices": [frame_indices],
            "classifier_texts": [f"Question: {row.get('question', '')}"],
            "classifier_option_texts": [[str(x) for x in (row.get("options") or [])]],
            "targets": [target.strip()],
            "target_indices": torch.tensor([target_class_index(row)], dtype=torch.long),
        }

    @torch.inference_mode()
    def answer_video_indices(
        self,
        video_path: str,
        frame_indices: Iterable[int],
        question: str,
        options: Iterable[str],
        max_frames: int | None = None,
    ) -> tuple[str, str | None]:
        indices = sorted({int(x) for x in frame_indices})
        indices = _uniform_pick(indices, max_frames)
        row = {
            "video": str(video_path),
            "question": str(question).replace("<video>", "").replace("<image>", "").strip(),
            "options": [str(x) for x in options],
            "answer": "A",
            "objective": "answer",
            "target_text": "A",
            "selected_frame_indices": indices,
        }
        batch = self._make_batch(row, indices)
        pred = self.model.predict_batch(batch)[0].strip().upper()[:1]
        if pred not in {"A", "B", "C", "D"}:
            return pred, None
        return pred, pred
