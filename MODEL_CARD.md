# MedSAGE model card

MedSAGE selects evidence frames from a procedure video and predicts one of four answer choices. These checkpoints support research on evidence selection and medical video question answering.

## Components

| Component | Training provenance |
| --- | --- |
| Evidence reader | Stage 2, optimization step 300. Contains the evidence query adapter, 504 Qwen3-VL-8B LoRA parameter tensors, and 342 fine-tuned DINOv3 ConvNeXt-Large parameter tensors. The frozen Qwen backbone and tokenizer load from the upstream model. |
| SAGE sampler | Mean of eight independently trained worker policies at 600 steps each. Ten tensors encode the local selection network. Frozen CLIP similarity and time routing build candidate pools. The policy selects one frame per center with a target budget of 64. |

The export copies the original trained tensors at their stored precision. Each SafeTensors file has a JSON sidecar with its loading configuration. The release includes checksums for verifying the extracted files. The weights contain no optimizer states, training examples, or patient videos.

## Video input

The prediction example reads selected frames directly from the source video. The archived benchmark pipeline evaluated preselected, re-encoded clips. Video decoding and preprocessing can affect the resulting predictions.

## Backbone terms

The visual encoder was initialized from Meta DINOv3 and fine-tuned. The DINOv3 License accompanies the derivative visual weights. The language-model updates were trained against Qwen3-VL-8B-Instruct, whose model card specifies Apache 2.0. CLIP is obtained from its upstream model repository. [DINOv3](https://github.com/facebookresearch/dinov3) · [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) · [CLIP](https://github.com/openai/CLIP)

## Component licensing

The project license applies to the MedSAGE evidence adapter and sampler. The fine-tuned visual encoder is a derivative of DINOv3 under the DINOv3 License. The Qwen LoRA updates accompany the Apache 2.0 terms. The weight archive contains the applicable notices and license texts.
