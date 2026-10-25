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

### Results (256×256)

| Dataset | Method | LPIPS ↓ | PSNR ↑ | SSIM ↑ | FID ↓ |
|---|---|---|---|---|---|
| M3FD | CGCM | 0.21 | 20.48 | 0.73 | 70.06 |
| FLIR | CGCM | 0.32 | 18.86 | 0.54 | 70.80 |
| NII-CU | CGCM | 0.20 | 25.20 | 0.92 | 69.08 |

See the paper for full comparisons, ablations and zero-shot results.

---

## Installation

Python ≥ 3.8.10. We recommend a fresh virtual environment.

```bash
git clone https://github.com/<your-username>/CGCM.git
cd CGCM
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
