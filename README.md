# MedSAGE (AAAI 2027)

**Sampling Evidence Units and Grounding Answers for Long Medical Video Understanding**  
Bodong Du†, Bowen Liu†, Xinpeng Ding, and Xiaomeng Li. † Equal contribution.

MedSAGE selects question-relevant frames from a long medical video and uses an evidence-trained reader to answer a four-choice question. This repository includes both reader training stages, the local frame-selection policy, and single-video inference.

## Install and load the weights

Use Linux, Python 3.10 or 3.11, and a CUDA-enabled PyTorch build matched to your GPU. Install the dependencies from the repository root.

~~~bash
python -m pip install -r "$PWD/requirements.txt"
~~~

The v1.0.0 archive contains the evidence reader and the SAGE Sampler. [Download the model weights](https://github.com/xmed-lab/MedSAGE/releases/download/v1.0.0/MedSAGE-weights.zip)

~~~bash
curl -fL --retry 3 https://github.com/xmed-lab/MedSAGE/releases/download/v1.0.0/MedSAGE-weights.zip -o "$PWD/MedSAGE-weights.zip"
unzip "$PWD/MedSAGE-weights.zip" -d "$PWD"
(cd "$PWD/weights" && sha256sum -c SHA256SUMS)
~~~

The release combines the trained evidence adapter, Qwen LoRA updates, fine-tuned DINOv3 parameters, and the frame-selection policy. The loader obtains Qwen3-VL-8B-Instruct, DINOv3 ConvNeXt-Large, and CLIP ViT-L/14@336 through Transformers. Obtain access to the DINOv3 backbone from its model page before the first run. To use local snapshots, set `QWEN_MODEL`, `DINO_MODEL`, and `CLIP_MODEL` to their directories. [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) · [DINOv3](https://huggingface.co/facebook/dinov3-convnext-large-pretrain-lvd1689m) · [CLIP](https://huggingface.co/openai/clip-vit-large-patch14-336)

For a source video, supply four choices in A–D order. The command prints a predicted option letter and zero-based indices in the original video.

~~~bash
python -m scripts.predict --video "$VIDEO" --question "$QUESTION" \
    --options "$OPTION_A" "$OPTION_B" "$OPTION_C" "$OPTION_D" --weights "$PWD/weights"
~~~

## Train

Set `DATA_ROOT` to a directory containing the two reader splits and the sampler training data. Use JSONL with one record per line. Each video path should resolve on the training machine. Evidence-window times are seconds from the start of that video.

| Split filenames | Required fields |
| --- | --- |
| `stage1_train.jsonl`, `stage1_val.jsonl` | `video`, `question`, `objective: "finding"`, `target_finding`, `evidence_windows` |
| `stage2_train.jsonl`, `stage2_val.jsonl` | `video`, `question`, four `options` prefixed A–D, `answer` as a letter, `evidence_windows` |
| `sampler_train.jsonl` | `video`, `question`, four labeled `options`, `answer`, `type` (`specific` or `general`), `evidence_windows` as a list of objects with `start` and `end` |

~~~bash
bash "$PWD/examples/train_reader.sh"
bash "$PWD/examples/train_sampler.sh"
~~~

Stage 1 trains the evidence query adapter for 320 steps. Stage 2 initializes from Stage 1 and updates the adapter, DINOv3, and rank-16 Qwen LoRA parameters. The Stage 2 schedule allows 900 steps and saves at 300-step intervals. The released reader is from step 300. Set `NPROC_PER_NODE` to the number of GPUs for distributed reader training and `OUTPUT_ROOT` to redirect outputs.

The sampler launcher runs one worker for 600 steps with a frozen reward reader and eight frame subsets per question. `REWARD_READER` selects the reward checkpoint. The launcher defaults to the released reader. The archived policy used a separate earlier step-900 reward reader and averaged eight independently trained shard workers. The repository also includes the round-robin split and checkpoint averaging utilities. Training and validation videos and annotations must be supplied separately.

The [model card](MODEL_CARD.md) lists the released checkpoint components and their training provenance.

## Licenses

The repository license covers the project-authored code. The DINOv3-derived visual weights follow the DINOv3 License. The Qwen language-model updates accompany the Apache 2.0 terms. Copies of both upstream licenses are included with the weights.
