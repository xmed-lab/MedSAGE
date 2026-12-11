"""Select evidence frames and answer one four-choice question on a source video."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import CLIPModel, CLIPProcessor

from sampler.center_surround_policy import CenterSurroundPolicy
from sampler.data_utils import ClipFeatureStore
from sampler.medev_stage2_answerer import FrozenMedeVStage2Answerer
from scripts.train_center_surround_rl import build_fixed_scaffold, sample_one_subset
from scripts.weights import read_sampler_checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--question', required=True)
    parser.add_argument('--options', nargs=4, required=True, metavar=('A', 'B', 'C', 'D'))
    parser.add_argument('--weights', type=Path, default=Path('weights'))
    parser.add_argument('--cache', type=Path, default=Path('outputs/clip_cache'))
    parser.add_argument('--clip-model', default=os.environ.get('CLIP_MODEL', 'openai/clip-vit-large-patch14-336'))
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source = str(args.video.resolve(strict=True))
    options = [f'{letter}. {text}' for letter, text in zip('ABCD', args.options)]
    checkpoint = read_sampler_checkpoint(args.weights / 'medsage-sampler.safetensors')
    config = SimpleNamespace(**checkpoint['config'])
    clip = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)
    store = ClipFeatureStore(args.cache, clip, processor, device, config.dense_candidate_frames,
                             candidate_mode=config.candidate_mode, candidate_cap=config.candidate_cap)
    policy = CenterSurroundPolicy().to(device).eval()
    policy.load_state_dict(checkpoint['policy'])
    row = {'video': source, 'question': args.question, 'options': options}
    scaffold = build_fixed_scaffold(row, config, store, clip, processor, device)
    positions, _, _, _ = sample_one_subset(
        policy, scaffold['centers'], scaffold['local_pools'], scaffold['scores_pool'],
        scaffold['frame_seconds_pool'], len(scaffold['scores_pool']), config.local_radius,
        1.0, device, deterministic=True,
    )
    indices = sorted(set(scaffold['frame_indices_pool'][positions].tolist()))
    del store, clip, policy
    reader = FrozenMedeVStage2Answerer(args.weights / 'medsage-reader.safetensors', device)
    answer, _ = reader.answer_video_indices(source, indices, args.question, options)
    print(json.dumps({'answer': answer, 'selected_frame_indices': indices}))


if __name__ == '__main__':
    main()
