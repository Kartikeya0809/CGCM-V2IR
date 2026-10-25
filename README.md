# ControlNet-Guided Consistency Models for Visible-to-Infrared Image Translation

**Kartikeya Sehgal\*, Saurav Mehra\*, A. V. Subramanyam**
Indraprastha Institute of Information Technology Delhi
*ICVGIP 2026 — 17th Indian Conference on Computer Vision, Graphics and Image Processing*

\* Equal contribution

[Paper (ACM DL)](#) <!-- TODO: add link once published -->

---

## Overview

Translating visible (RGB) images into thermal infrared (IR) is hard: the domain gap is large, and the mapping is one-to-many. Diffusion models give good quality but need many sampling steps; GANs are fast but less stable.

This repository contains the official implementation of:

- **CGCM (ControlNet-Guided Consistency Model)** — our main method. A ControlNet-style branch encodes the RGB image and injects its features into every encoder level of a consistency-model UNet through zero-initialized convolutions. CGCM generates an IR image in a **single step (0.55 s/image, ~6× faster than diffusion baselines)** and achieves the best FID on M3FD, FLIR and NII-CU against reproduced GAN, diffusion and flow-matching baselines.
- **SGCM (Semantic-Guided Consistency Model)** — a diagnostic input-level variant that conditions on the RGB image plus a segmentation mask (SAM), a depth map (MiDaS) and a teacher IR prediction from a pretrained translator.

<p align="center">
  <img src="assets/cgcm_architecture.png" width="90%" alt="CGCM architecture">
</p>
<p align="center"><em>CGCM: a ControlNet encoder extracts multi-scale features from the RGB image and injects them into every encoder level of the consistency model through zero convolutions. At inference, an IR image is generated from noise in a single step.</em></p>

### Qualitative results (M3FD)

<p align="center">
  <img src="assets/qualitative_m3fd.png" width="100%" alt="Qualitative comparison on M3FD">
</p>

### Quantitative results (FID ↓, 256×256)

| Method | M3FD | FLIR | NII-CU |
|---|---|---|---|
| pix2pixHD | 164.72 | 143.77 | 122.01 |
| VQGAN | 119.13 | 109.79 | 109.59 |
| DiffV2IR (diffusion) | 76.67 | – | – |
| ThermalGen (flow matching) | – | 82.79 | 76.16 |
| **CGCM (ours)** | **70.06** | **70.80** | **69.08** |
| SGCM (ours)† | 66.53 | 75.78 | 67.55 |

† SGCM uses a teacher IR prediction (DiffV2IR on M3FD, ThermalGen on FLIR/NII-CU) as an extra input, so it is not protocol-matched to the baselines.

### Inference speed (256×256, batch size 1)

| Method | Time (s/image) |
|---|---|
| DiffV2IR | 3.53 |
| ThermalGen | 2.88 |
| **CGCM (ours)** | **0.55** |
| SGCM (excl. / incl. preprocessing) | 1.01 / ~6 |

See the paper for full comparisons, ablations and zero-shot results.

---

## Installation

Python ≥ 3.8.10. We recommend a fresh virtual environment.

```bash
git clone https://github.com/Kartikeya0809/CGCM-V2IR.git
cd CGCM-V2IR
pip install -r requirements.txt
```

Only needed for SGCM preprocessing (segmentation masks):

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

---

## Data preparation

We use paired, spatially aligned RGB–IR datasets: **M3FD** (manual split of DiffV2IR), **FLIR (aligned)**, **NII-CU**, and **TNO / SMOD** for zero-shot evaluation. Datasets are not redistributed here; please download them from their original sources and follow their licenses.

<!-- TODO: add dataset links -->

Organise each dataset as:

```
datasets/
├── train/
│   ├── rgb/
│   ├── ir/
│   ├── depth_maps/           # SGCM and CGCM+Depth only
│   ├── segmentation_masks/   # SGCM only
│   └── sota_outputs/         # SGCM only
└── test/
    └── (same sub-folders)
```

RGB and IR images of a pair must share the same filename. Images are resized to 256×256 internally.

### Extra inputs (SGCM / CGCM+Depth only)

Run these from inside the dataset root (`datasets/`):

```bash
cd datasets

# Depth maps (MiDaS DPT-Hybrid, downloaded automatically via torch.hub)
python ../dataset/depthmap.py

# Segmentation masks (SAM ViT-B) — download the checkpoint first
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
python ../dataset/segmask.py
```

`sota_outputs/` holds the teacher IR predictions used by SGCM (DiffV2IR on M3FD; ThermalGen on FLIR and NII-CU), centre-cropped to 256×256 and named like the RGB images.

---

## Model variants

| `--model` | Paper name | Extra inputs |
|---|---|---|
| `cgcm` | **CGCM** (main method) | — |
| `reduced_cgcm` | CGCM (Reduced Params) | — |
| `cgcm_depthmap` | CGCM + Depth Map | depth maps |
| `sgcm` | SGCM | depth maps, masks, teacher outputs |
| `rgb_only` | RGB only | — |
| `dual_decoder` | RGB + Decoder | — |
| `rgb_with_distill` | RGB + Distill. | — |
| `cgcm_tfmr`, `unet_tfmr` | transformer-block variants (not reported in the paper) | — |

---

## Training

```bash
python train.py \
  --dataset ./datasets \
  --model cgcm \
  --ckpt_dir ./checkpoints \
  --logs_dir ./logs \
  --batch_size 4 \
  --max_steps 200000 \
  --save_every_n_steps 5000
```

Resume with `--ckpt_path <checkpoint.ckpt>`. `run_example.sh` runs a 10-step smoke test.

## Inference

All checkpoints in a directory:

```bash
python inference.py \
  --model cgcm \
  --dataset_root ./datasets \
  --checkpoint_dir ./checkpoints \
  --output_dir ./generations
```

A specific checkpoint (add `--max_images N` to limit the number of images):

```bash
python inference.py \
  --model cgcm \
  --dataset_root ./datasets \
  --checkpoint_dir ./checkpoints \
  --ckpt_path ./checkpoints/epoch=120-step=50000.ckpt \
  --output_dir ./generations
```

## Evaluation

Computes LPIPS, PSNR, SSIM and FID:

```bash
python metrics.py \
  --gt_path ./datasets/test/ir \
  --gen_path ./generations/ckpt_50000 \
  --gpu 0
```

---

## Citation

```bibtex
@inproceedings{sehgal2026cgcm,
  title     = {ControlNet-Guided Consistency Models for Visible-to-Infrared Image Translation},
  author    = {Sehgal, Kartikeya and Mehra, Saurav and Subramanyam, A. V.},
  booktitle = {Proceedings of the Indian Conference on Computer Vision, Graphics and Image Processing (ICVGIP)},
  year      = {2026}
}
```

## Acknowledgements

This codebase builds on [Kinyugo/consistency_models](https://github.com/Kinyugo/consistency_models). We also use [Segment Anything](https://github.com/facebookresearch/segment-anything) and [MiDaS](https://github.com/isl-org/MiDaS) for SGCM's auxiliary inputs.
