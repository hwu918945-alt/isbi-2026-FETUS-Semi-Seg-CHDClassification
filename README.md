# FETUS2026: Fetal Heart Ultrasound Segmentation and Diagnosis

Research code for a two-stage fetal echocardiography pipeline developed for the
[FETUS 2026 Challenge](http://119.29.231.17:90/). The system predicts cardiac
anatomy segmentation masks and seven congenital heart disease labels from a
single standard-view ultrasound image.

Official resources:

- [FETUS 2026 challenge website](http://119.29.231.17:90/)
- [Official FETUS 2026 baseline repository](https://github.com/Cola-shao/FETUS-Challenge-ISBI2026)
- [Official challenge rules](http://119.29.231.17:90/rules.html)
- [Meta DINOv3 repository](https://github.com/facebookresearch/dinov3)

> This repository contains research software, not a medical device. It is not
> intended for clinical diagnosis or treatment decisions.

## Method

The inference pipeline has two stages:

1. **Anatomical segmentation.** A plan-configured 2D UNet predicts fetal
   cardiac structures from a `512 x 512` RGB ultrasound image.
2. **Disease classification.** A DINOv3 ViT-B/16 backbone processes eight
   anatomy-guided local patches and one global image. Position and segmentation
   statistics condition the features through FiLM layers. Local/global vote
   aggregation and view-specific class gating produce seven probabilities.

The classification checkpoint stores the complete fine-tuned DINOv3 backbone.
Consequently, inference does not download or load a separate DINOv3 pretrained
checkpoint. The original DINOv3 checkpoint is required only when training the
classifier from its pretrained initialization.

## Disease Classes

The output order follows the official challenge definition:

| Index | Class |
| ---: | --- |
| 0 | Ventricular septal defect |
| 1 | Atrioventricular valve stenosis/atresia |
| 2 | Aortic hypoplasia |
| 3 | Aortic valve stenosis |
| 4 | Double outlet right ventricle |
| 5 | Pulmonary artery stenosis/hypoplasia |
| 6 | Right aortic arch |

## Installation

The tested environment uses Python 3.10, PyTorch 2.5.1, CUDA 12.1, and an
NVIDIA GPU with at least 8 GB of memory.

```bash
conda create -n fetus2026 python=3.10 -y
conda activate fetus2026

# Select the PyTorch index that matches your CUDA installation.
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

For CPU-only installation or another CUDA version, use the command generated
by the [PyTorch installation selector](https://pytorch.org/get-started/locally/)
before installing the remaining requirements.

## Model Weights

Model binaries are not tracked by Git. Create the paths below and place each
checkpoint at its expected location:

| Use | Path | SHA-256 | Download |
| --- | --- | --- | --- |
| Segmentation inference | `weights/seg/best.pth` | `3df058271a24fe9e1cc551d86bf034379126a9c45e5873688fd2390a33eacd30` | Pending GitHub/Hugging Face release |
| Classification inference | `weights/cls/best_fc_stage1_k4.pt` | `f807da7511f7a49ebe1aa2e72b4eb3af12717dbca06fcd237d5c1175d12ebf07` | Pending GitHub/Hugging Face release |
| Classifier initialization | `weights/dino/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` | `73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c` | [Official DINOv3 access instructions](https://github.com/facebookresearch/dinov3#pretrained-models) |

The first two files are sufficient for inference. See
[`weights/README.md`](weights/README.md) for the same manifest in a compact
form.

## Data Format

Challenge data must be obtained from the organizers after accepting the Data
Use Agreement. Do not add challenge images, labels, case lists, or derived
label mappings to this repository.

Each input file is an HDF5 file:

```text
<case_id>.h5
├── image   uint8 [H, W, 3]
└── view    int32/int64 [1]
```

The four view IDs are `1=4CH`, `2=LVOT`, `3=RVOT/Other`, and `4=3VT`.

For `inference.py`, provide a JSON list containing image paths:

```json
[
  "/absolute/path/to/images/0001.h5",
  {"image": "/absolute/path/to/images/0002.h5"}
]
```

Each output file contains:

```text
<case_id>.h5
├── mask    uint8   [H, W]
├── label   uint8   [7]
└── prob    float32 [7]
```

## Inference

After installing the environment and placing the two project checkpoints:

```bash
python inference.py \
  --data-json /path/to/cases.json \
  --out-dir /path/to/predictions
```

Optional checkpoint overrides:

```bash
python inference.py \
  --data-json /path/to/cases.json \
  --out-dir /path/to/predictions \
  --seg-ckpt weights/seg/best.pth \
  --cls-ckpt weights/cls/best_fc_stage1_k4.pt
```

`--cls-weights` remains accepted for compatibility with older commands, but is
not used during inference because the classification checkpoint contains the
full backbone.

## Training

Training requires authorized challenge data. The repository intentionally
ships an empty disease-class template at
`cls_index_find/disease_cases.json`; create a private JSON file with the same
ordered keys and authorized case IDs for classifier training.

### Segmentation

```bash
python prepare/train_unet_chd.py \
  --data_dir /path/to/authorized/segmentation_data \
  --save_dir outputs/segmentation \
  --nnunet_plan prepare/nnUNetPlans.json \
  --preset nnunet
```

### Classification

The vendored DINOv3 package is a minimal subset, so expose its package root
before running the classifier trainer:

```bash
export PYTHONPATH="$PWD/prepare/dinov3:${PYTHONPATH}"

python prepare/train_fc_patch_fullimg_film_v2_localweight_rarepatch_revise_vote_v2.py \
  --images /path/to/authorized/images \
  --labels /path/to/authorized/labels \
  --disease-json /path/to/private/disease_cases.json \
  --weights weights/dino/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
  --output-dir outputs/classification \
  --balance-batch \
  --locals-total 8 \
  --locals-greedy 8
```

PowerShell equivalent:

```powershell
$env:PYTHONPATH = "$PWD\prepare\dinov3"
```

Run `python <script> --help` for the complete set of optimization, sampling,
FiLM, vote, and view-gating options.

## Repository Layout

```text
.
├── inference.py                         # Local inference entry point
├── run_infer.py                         # Challenge-style mounted I/O entry point
├── prepare/
│   ├── run_val_inference_unet_chd_combined.py
│   ├── infer_full_pos7_hist_rel_v2_revise_vote_v2.py
│   ├── train_unet_chd.py
│   ├── train_fc_patch_fullimg_film_v2_localweight_rarepatch_revise_vote_v2.py
│   ├── nnUNetPlans.json
│   └── dinov3/                          # Licensed minimal upstream subset
├── cls_index_find/disease_cases.json    # Public class-order template
├── weights/README.md                    # Checkpoint manifest
└── requirements.txt
```

## Data and Competition Compliance

The challenge rules require participants to sign a Data Use Agreement and
state that the provided dataset must not be shared. This repository therefore
excludes:

- ultrasound images and segmentation labels;
- train/validation/test case lists;
- case-to-disease mappings;
- model checkpoints until separately published by their owner.

Only the ordered disease-class template is public. Users are responsible for
complying with the challenge rules and the terms attached to any downloaded
weights.

## Acknowledgements

This work uses the FETUS 2026 challenge data and task definition. The ViT
backbone is derived from
[DINOv3](https://github.com/facebookresearch/dinov3). The vendored subset is
pinned to upstream commit
`91ffb6803c74aeb6927209b82560142743763dd7` and retains Meta's original
copyright headers.

## Citation

When publishing results produced with this repository, cite this project paper,
the official FETUS 2026 challenge/data paper as required by the organizers, and
the DINOv3 paper:

```bibtex
@inproceedings{wu2026semi,
  title     = {Semi-Supervised Learning for Congenital Heart Disease Prediction in Fetal Echocardiography},
  author    = {Wu, Haoyu and Sun, Yujie and Fan, Zexuan and Sun, Xiaowu},
  booktitle = {2026 IEEE International Symposium on Biomedical Imaging (ISBI)},
  year      = {2026},
  doi       = {10.1109/ISBI61048.2026.11515567},
  url       = {https://ieeexplore.ieee.org/document/11515567}
}

@article{simeoni2025dinov3,
  title   = {DINOv3},
  author  = {Sim{\'e}oni, Oriane and others},
  journal = {arXiv preprint arXiv:2508.10104},
  year    = {2025}
}
```

## License

Project-authored code is released under the [MIT License](LICENSE).

Files under `prepare/dinov3/` are redistributed under Meta's
[DINOv3 License](prepare/dinov3/LICENSE.md), which is separate from the MIT
License. Review that license before use or redistribution.
