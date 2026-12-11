"""Read release tensors or a local checkpoint produced by the training scripts."""
import json
import os
from pathlib import Path, PosixPath
import torch
from safetensors.torch import load_file


def _training_checkpoint(path):
    with torch.serialization.safe_globals([Path, PosixPath]):
        return torch.load(path, map_location='cpu', weights_only=True)


def read_reader_checkpoint(path):
    path = Path(path)
    if path.suffix == '.safetensors':
        payload = json.loads(path.with_suffix('.json').read_text())
        groups = {'adapter': {}, 'qwen_trainable': {}, 'visual_trainable': {}}
        for name, tensor in load_file(str(path)).items():
            group, key = name.split('.', 1)
            groups[group][key] = tensor
        payload.update(groups)
    else:
        payload = _training_checkpoint(path)
    for key, variable in [('qwen_model', 'QWEN_MODEL'), ('dino_model', 'DINO_MODEL')]:
        if os.environ.get(variable):
            payload['args'][key] = os.environ[variable]
    return payload


def read_sampler_checkpoint(path):
    path = Path(path)
    if path.suffix == '.safetensors':
        return {'policy': load_file(str(path)), 'config': json.loads(path.with_suffix('.json').read_text())}
    return _training_checkpoint(path)
