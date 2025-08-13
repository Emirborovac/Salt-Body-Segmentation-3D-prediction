## AI-Assisted Salt Segmentation and 3D Reconstruction

Fast, consistent delineation of subsurface salt from seismic inlines, with interactive 3D mesh outputs for review and presentations.

![Hero 1](image1.png)
![Hero 2](image2.png)
![Hero 3](image3.png)

### Why this matters

- **Accelerate interpretation**: Automates salt picking across full surveys.
- **Consistency**: Stable output quality versus interpreter-to-interpreter variability.
- **Shareable deliverables**: Clean 3D meshes (HTML/PNG/PLY) for geoscientists and management.

## What’s included

- **Segmentation models**
  - UNet 2D baseline trained on TGS: `runs/tgs_unet/best.pt`
  - UNet 2.5D for SEG Salt (center inline + neighbors): `runs/seg_salt_25d_tgs/best.pt`
- **Inference → 3D outputs**
  - Predicted 3D mask (NumPy): `runs/seg_salt_25d_tgs/pred_volume_salt_a2/salt_mask_3d.npy`
  - Interactive 3D HTML + PNG views + PLY mesh: `runs/seg_salt_25d_tgs/viz3d_salt_a2_pro/`
- **Reproducible scripts** (see `scripts/`)
  - Data prep, training, 2.5D inference, and 3D visualization

## Data used

- **TGS Salt Identification (Kaggle)**: 2D inline image/mask pairs, resized to 256×256.
  - After prep: `data/processed/tgs/patches/...`

- **SEG Salt Model 3D**: SEGY volumes (`ClassicA/salt-a1.segy`, `ClassicA/salt-a2.segy`, `ClassicB/salt-b1.segy`).
  - Inlines exported to PNG: `data/processed/seg_salt_full/3-D_Salt_Model/.../inlines/iline_*.png`
  - 3D salt masks derived from SALTF velocity grid (Vp ≈ 4000 m/s threshold) and fixed orientations: `data/processed/seg_salt_mask_slices/.../inlines/iline_*.png`

- **Penobscot (HDF5)**: used briefly for pretraining experiments.

### Download datasets

Here are the dataset links we actually used in this project (copy these into your README):

* **TGS Salt Identification Challenge (Kaggle)** — data (requires Kaggle account):
  `https://www.kaggle.com/competitions/tgs-salt-identification-challenge/data`.
  Context/reference: Kaggle discussion referencing the challenge.

* **SEG/EAGE 3D Salt Model (Classic A/B)** — overview & docs:
  `https://wiki.seg.org/wiki/SEG/EAGE_Salt_and_Overthrust_Models` (SEG Wiki) ([GitHub][1])
  **Download (full package mirror)**:
  `https://s3.amazonaws.com/open.source.geoscience/3D/SEG_EAGE_Salt_Model.tar.gz` (community mirror noted in GitHub issue) ([GitHub][1])

* **Penobscot 3D / Penobscot Interpretation Dataset** — dataset paper (describes public data + labeled slices):
  `https://arxiv.org/abs/1903.12060`. ([arXiv][2])

> Notes:
>
> * The SEG/EAGE model we used includes the SEGY volumes (e.g., `ClassicA/salt-a2.segy`) and velocity grids (e.g., `VEL_GRIDS/SALTF.ZIP`) from which we derived masks. ([GitHub][1])
> * Kaggle’s TGS page is the canonical source for the TGS train/test zips. You’ll need to accept the competition rules to download.

[1]: https://github.com/fatiando/rockhound/issues/50?utm_source=chatgpt.com "[DATASET] SEG/EAGE Salt Dome Model · Issue #50"
[2]: https://arxiv.org/abs/1903.12060?utm_source=chatgpt.com "Penobscot Dataset: Fostering Machine Learning Development for Seismic Interpretation"

## Methods in brief

- **UNet (2D)** on TGS to learn robust salt edges. Checkpoint: `runs/tgs_unet/best.pt`.
- **Fine-tuning 2D on SEG Salt** with class balance: improved slightly but not sufficient alone.
- **UNet (2.5D)** on SEG Salt: input is center inline plus k neighbors on each side (default k=2) → large quality jump. Checkpoint: `runs/seg_salt_25d_tgs/best.pt`.
- **3D reconstruction**: apply model across volume → stack predictions → marching cubes → interactive HTML + PNGs + PLY mesh.

## Benchmarks (IoU on held-out val)

- **TGS UNet (2D)**: 0.79 IoU (`runs/tgs_unet/best.pt`)
- **SEG Salt fine-tune (2D)**: ~0.18 IoU
- **SEG Salt UNet (2.5D)**: 0.69 IoU (`runs/seg_salt_25d_tgs/best.pt`)

## Quick start (minimum to get a 3D proposal)

1) Predict a full 3D salt mask from inlines (2.5D inference):

```powershell
python scripts/predict_inlines_25d_to_volume.py `
  --ckpt runs/seg_salt_25d_tgs/best.pt `
  --inlines_dir data/processed/seg_salt_full/3-D_Salt_Model/ClassicA/salt-a2/inlines `
  --out runs/seg_salt_25d_tgs/pred_volume_salt_a2 `
  --k 2 --ps 256 --stride 128 --th 0.5
```

2) Turn the volume into interactive HTML, PNG angles, and a PLY mesh:

```powershell
python scripts/make_salt_3d_viz_pro_views.py `
  --mask_npy runs/seg_salt_25d_tgs/pred_volume_salt_a2/salt_mask_3d.npy `
  --out_dir  runs/seg_salt_25d_tgs/viz3d_salt_a2_pro `
  --iso 0.55 --down 1 --close 1 --open 0 --theme realistic_light
```

Open the interactive 3D in your browser:

```powershell
start "" ".\runs\seg_salt_25d_tgs\viz3d_salt_a2_pro\salt_3d_pro_views.html"
```

### Optional: preview inline overlays for QC

```powershell
python scripts/viz_preds_25d_inlines.py `
  --ckpt runs/seg_salt_25d_tgs/best.pt `
  --images_root data/processed/seg_salt_full/3-D_Salt_Model `
  --masks_root  data/processed/seg_salt_mask_slices `
  --out runs/seg_salt_25d_tgs/preview_inlines `
  --k 2 --ps 256 --stride 128 --n 12
```

## How to adapt to a new survey

- Export inlines from SEGY to PNGs (or use provided PNGs).
- If labels exist: align masks to images. If not: run the pretrained 2.5D model to get an initial proposal.
- (Optional) Patchify and fine-tune the 2.5D model on a few labeled inlines.
- Predict the full volume → `salt_mask_3d.npy`.
- Generate interactive HTML + PNGs + PLY for review and sharing.

## Training outline

### 1) TGS 2D baseline (to learn edges)

```powershell
python scripts/train_unet.py `
  --train_images data/processed/tgs/patches/train/images `
  --train_masks  data/processed/tgs/patches/train/masks  `
  --val_images   data/processed/tgs/patches/val/images   `
  --val_masks    data/processed/tgs/patches/val/masks    `
  --epochs 40 --batch 16 --lr 1e-3 `
  --out runs/tgs_unet
```

### 2) 2.5D training on SEG Salt

```powershell
python scripts/train_unet_25d_from_inlines.py `
  --images_root data/processed/seg_salt_full/3-D_Salt_Model `
  --masks_root  data/processed/seg_salt_mask_slices `
  --ps 256 --stride 256 --k 2 --neg_ratio 1.0 --epochs 30 --batch 8 --lr 1e-4 `
  --out runs/seg_salt_25d_tgs `
  --init_ckpt runs/tgs_unet/best.pt
```

Notes:
- For `--k`, the input channels are \(C = 2k + 1\): center inline + k neighbors either side.
- Balanced sampling and modest augmentations help stabilize results.

## Key preprocessing

- TGS: unzip → pair images/masks → resize to 256 → train/val split (see `scripts/tgs_prep.py`).
- SEG Salt:
  1. Export inlines from SEGY to PNG (`scripts/seg_salt_export_slices_from_cube.py`).
  2. Build 3D salt mask from SALTF velocity grid (Vp ≈ 4000 m/s) (`scripts/seg_salt_make_mask_from_saltf.py`).
  3. Auto-tag and fix orientations; verify counts; fill missing masks (scripts under `scripts/seg_salt_*`).
  4. Normalize inline widths where needed for consistent batching (`scripts/normalize_inline_widths*.py`).
  5. Patchify with class balance for training (`scripts/seg_salt_patchify.py`).

## Limitations

- No absolute spatial georeferencing in the demo (SEGY geometry not re-projected).
- Inline width normalization on A2 was a practical harmonization step for batching.
- Thresholds (0.5–0.55) and light morphology affect surface smoothness; defaults chosen for visual clarity.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Presenting this work

- Open the interactive 3D HTML and rotate the model; show the PNG angles.
- Optionally include 2–3 inline overlays to illustrate local fit.
- Emphasize that 2.5D context is critical on SEG Salt (0.69 IoU vs ~0.18 for plain 2D fine-tune).

## Recommended light cleanup before publishing (non-destructive)

If you are pushing to a public repo, consider keeping code and small samples only:

- Do not commit large datasets under `data/raw` and `data/processed`.
- Keep only a small subset of artifacts from `runs/seg_salt_25d_tgs/viz3d_salt_a2_pro/` for the deck.
- If needed, remove clearly unrelated stray folders accidentally included under raw datasets.

Example PowerShell (use with care):

```powershell
# Remove obvious non-project stray directories that might have been unzipped into raw TGS images
Remove-Item -Recurse -Force "data/raw/tgs/tgs-salt-identification-challenge/train/images/KH_1.5_2.5" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "data/raw/tgs/tgs-salt-identification-challenge/train/images/Legendary Animes" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "data/raw/tgs/tgs-salt-identification-challenge/train/images/ML Journey" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "data/raw/tgs/tgs-salt-identification-challenge/train/images/Porn" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "data/raw/tgs/tgs-salt-identification-challenge/train/images/Pymiere API" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "data/raw/tgs/tgs-salt-identification-challenge/train/images/SteamLibrary" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "data/raw/tgs/tgs-salt-identification-challenge/train/images/Wondershare" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "data/raw/tgs/tgs-salt-identification-challenge/train/images/Gemini_testing" -ErrorAction SilentlyContinue
```

Also ensure your `.gitignore` excludes large paths like `data/**`, `runs/**`, and temporary files if you want a lightweight repo.

## References

- Ronneberger et al., U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015. [arXiv link](https://arxiv.org/abs/1505.04597)
- TGS Salt Identification Challenge (Kaggle). [challenge page](https://www.kaggle.com/c/tgs-salt-identification-challenge)
- SEG Open Data — 3D Salt Model. [dataset overview](https://wiki.seg.org/wiki/SEG_Open_Data)
- Lorensen & Cline, Marching Cubes: A High Resolution 3D Surface Construction Algorithm. SIGGRAPH 1987. [paper](https://dl.acm.org/doi/10.1145/37402.37422)


