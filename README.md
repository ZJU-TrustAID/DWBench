# DWBench: Holistic Evaluation of Watermark for Dataset Copyright Auditing

Official implementation of **DWBench**, accepted at ACM CCS 2026. DWBench
provides a unified pipeline for evaluating image dataset watermarking methods
in classification and text-to-image generation tasks.

## Authors

Xiao Ren<sup>\*</sup>, Xinyi Yu<sup>\*</sup>, Linkang Du<sup>&dagger;</sup>, Min Chen,
Yuanchao Shu, Zhou Su, Yunjun Gao, and Zhikun Zhang<sup>&dagger;</sup>

- Zhejiang University: Xiao Ren, Yuanchao Shu, Yunjun Gao, Zhikun Zhang
- Xi'an Jiaotong University: Xinyi Yu, Linkang Du, Zhou Su
- Vrije Universiteit Amsterdam: Min Chen

<sup>*</sup>Equal contribution. <sup>&dagger;</sup>Corresponding authors.

Contacts: `linkangd@xjtu.edu.cn`, `zhikun@zju.edu.cn`

## Overview

DWBench follows a publisher-trainer-auditor workflow and contains:

- watermark injection and verification interfaces;
- classification and generation pipelines;
- pre-training and post-training evasion modules;
- classification models and diffusion fine-tuning utilities;
- sample scripts for individual runs and experiment grids;
- bundled auxiliary weights and resources used by Diagnosis and DiffusionShield.

The benchmark covers the following methods:

| Task | Methods |
| --- | --- |
| Classification | WANet, DVBW, AntiNeuron, DataIsotope, UBWP, DYTMark, LabelConsistent, ImgDuplicate, RadioActive, SleeperAgent |
| Generation | DiagnoB, DiagnoM, EnTruth, GaussWM, DwtWM, AdvWM, DiffShield, DwctWM, SSL, RivaGAN, GenWM, RIW, Siren, FTShield, ArtiGAN |

The paper evaluates CIFAR-10, CIFAR-100, and TinyImageNet for classification,
and Pokemon BLIP Captions, CelebA with LLaVA captions, and WikiArt for
generation. The evaluated model families are ResNet-18, VGG-16, ViT, Stable
Diffusion v1.4, Stable Diffusion XL, and Kandinsky 2.2.

## Repository Layout

```text
.
|-- Makefile
|-- requirements.txt
|-- samples/
|   |-- classification_task_sample.py
|   |-- generation_task_sample.py
|   |-- classification_task_framework.py
|   `-- generation_task_framework.py
`-- wbench/
    |-- evaders/
    |-- models/
    |-- pipeline/
    |-- utils/
    `-- watermarks/
```

Datasets, experiment outputs, paper-development files, and method checkpoints
other than the bundled Diagnosis and DiffusionShield resources are
intentionally excluded.

## Installation

The reference environment uses Python 3.10 and CUDA-capable PyTorch.

```bash
conda create -n dwbench python=3.10 -y
conda activate dwbench
python -m pip install -r requirements.txt
```

Several generation methods use gated model weights. Authenticate with Hugging
Face and accept the corresponding model terms when prompted.

## Quick Start

Run all commands from the repository root.

For a CIFAR-10 classification example using DVBW:

```bash
make run-classification
```

This downloads CIFAR-10 and CIFAR-100, converts them to ImageFolder layout
under `data/`, trains a model, and stores outputs under `outputs/`.

For a Pokemon text-to-image example using the Diagnosis implementation:

```bash
make run-generation
```

The generation example downloads the public dataset and Stable Diffusion v1.4
weights. It is a full training example rather than a short CPU smoke test.

The two framework scripts expose editable experiment catalogs:

```bash
python samples/classification_task_framework.py --help
python samples/generation_task_framework.py --help
```

External method checkpoints are read from `checkpoints/` by default and can be
set in the relevant catalog entry.

Runtime paths can be changed without editing the sample files:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DWBENCH_DATA_ROOT` | `data/` | Classification and local generation datasets |
| `DWBENCH_ASSET_ROOT` | `checkpoints/` | Method-specific external checkpoints |
| `DWBENCH_OUTPUT_ROOT` | `outputs/` | Output root for the two single-run samples |

`DWBENCH_CLASSIFICATION_EPOCHS` and `DWBENCH_GENERATION_EPOCHS` can override
the default epoch counts for smoke runs. Framework output paths are selected
with their required `--output_dir` argument.

## Optional MarkNull evaluation

The MarkNull adapter lets you apply a local image-processing backend before
auditing generated images. It supports saved DiagnoB images and preserves
their prompts and order. The audit can export per-image detection scores
for a paired comparison with the original images.

See the [MarkNull audit guide](samples/MARKNULL_AUDIT.md) for setup and
the [integration plan](samples/MARKNULL_PLAN.md) for validation results.

## Data and Model Sources

- CIFAR-10/100: <https://www.cs.toronto.edu/~kriz/cifar.html>
- TinyImageNet: <https://cs231n.stanford.edu/tiny-imagenet-200.zip>
- Pokemon BLIP Captions: <https://huggingface.co/datasets/reach-vb/pokemon-blip-captions>
- CelebA with LLaVA Captions: <https://huggingface.co/datasets/irodkin/celeba_with_llava_captions>
- WikiArt: <https://huggingface.co/datasets/huggan/wikiart>
- WikiArt Captions: <https://huggingface.co/datasets/NikolaiSkripko/wikiart-captions>
- Stable Diffusion v1.4: <https://huggingface.co/CompVis/stable-diffusion-v1-4>
- Stable Diffusion XL: <https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0>
- Kandinsky 2.2: <https://huggingface.co/kandinsky-community/kandinsky-2-2-decoder>

Dataset and model terms are available from the sources above. Licenses for
upstream watermark implementations are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@inproceedings{ren2026dwbench,
  title     = {DWBench: Holistic Evaluation of Watermark for Dataset Copyright Auditing},
  author    = {Ren, Xiao and Yu, Xinyi and Du, Linkang and Chen, Min and Shu, Yuanchao and Su, Zhou and Gao, Yunjun and Zhang, Zhikun},
  booktitle = {Proceedings of the ACM SIGSAC Conference on Computer and Communications Security},
  year      = {2026}
}
```

The citation will be updated with the publisher DOI and final proceedings
metadata when they become available.

## Acknowledgments

DWBench integrates independent reimplementations and adaptations of prior
watermarking methods. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
the source headers for provenance. Corrections from original method authors
are welcome.
