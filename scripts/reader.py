"""Restore the MedSAGE reader and its trained parameter groups."""
from argparse import Namespace
from pathlib import Path
from scripts.train_medev_evidence_adapter import MedeVReader
from scripts.weights import read_reader_checkpoint


def _restore_parameters(module, parameters):
    expected = dict(module.named_parameters())
    unknown = parameters.keys() - expected.keys()
    if unknown:
        raise ValueError(f'Checkpoint contains unrecognized parameters: {sorted(unknown)[:4]}')
    module.load_state_dict(parameters, strict=False)


def load_model(checkpoint, device):
    saved = read_reader_checkpoint(checkpoint)
    config = Namespace(**saved['args'])
    config.feature_cache_dir = Path(config.feature_cache_dir)
    config.freeze_llm = True
    model = MedeVReader(config, device)
    model.adapter.load_state_dict(saved['adapter'], strict=True)
    _restore_parameters(model.qwen, {'model.' + k if k.startswith('language_model.') else k: v
                                     for k, v in saved['qwen_trainable'].items()})
    _restore_parameters(model.extractor, saved['visual_trainable'])
    model.requires_grad_(False)
    model.eval()
    model._eval_cfg = config
    return model
