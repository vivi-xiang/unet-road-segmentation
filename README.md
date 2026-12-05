# UNet-based Road Extraction from High-Resolution Remote Sensing Imagery

An end-to-end pipeline for extracting road networks from high-resolution satellite imagery
(e.g. GaoFen-2, 4-band 16-bit GeoTIFF). A semantic segmentation network predicts road
probabilities, which are then stitched, cleaned, and converted into both a raster road mask
and a vector centerline Shapefile.

> **Note on data**: The training/inference imagery used in this project is proprietary and
> **not included** in this repository. Pre-trained weights are also withheld. This repository
> documents the **methodology** and provides the complete, runnable processing code.

## Method Overview

```
 GaoFen-2 scene (.tif)
        │
        ▼
 [0] Preprocessing          16-bit BGRN → 8-bit RGB, 1–99% linear stretch,
     tiling & histogram      optional histogram matching, 4096-px tiles
     matching
        │
        ▼
 [1] Inference              UNet / UNet++ / SegNet prediction on 1024-px windows
     (sliding window +       with 256-px overlap, Hann-window probability blending,
      TTA fusion)            multi-scale TTA (0.75 / 1.0 / 1.25), Otsu binarization
        │
        ▼
 [2] Probability mosaic      (optional) stitch per-tile probabilities into a
                             full-scene probability GeoTIFF
        │
        ▼
 [3] Mask mosaic             Stitch binary masks into a scene-level mask;
                             source-footprint clipping, black-fill corner
                             cleanup, 2-px erosion to remove seams
        │
        ▼
 [4] Small-patch cleanup    Remove connected components < 300 px, fill holes
                             ≤ 30 px (8-connectivity), re-encode as road class
        │
        ▼
 [5] Vectorization          Morphological skeleton → line features,
                             min-length filter, simplification; output Shapefile
```

### Segmentation models (`src/models/`)

| Model | File | Notes |
|---|---|---|
| **UNet** (default) | `src/models/unet.py` | Encoder-decoder with skip connections |
| **UNet++** | `src/models/nested_unet.py` | Nested, dense skip pathways |
| **SegNet** | `src/models/segnet.py` | Encoder-decoder with pooling indices |

Training (`src/trainer.py`) uses BCE + Dice loss with early stopping, and is monitored by
pixel accuracy and F1 score.

### Key inference techniques

- **Sliding-window inference with Hann-window blending** — overlapping predictions are
  weighted by a 2-D Hann window to suppress tile-edge artifacts.
- **Multi-scale test-time augmentation** — predictions at 0.75× / 1.0× / 1.25× are fused.
- **Automatic thresholding** — Otsu, fixed, or target-ratio threshold modes.
- **Footprint-aware mosaicking** — the final mask is clipped to the valid footprint of the
  source scene, with per-band black-fill detection to remove padded corners.

## Repository Structure

```
├── main.py                      # One-command entry point for the full pipeline
├── code/                        # Pipeline scripts (stage 0 → 5)
│   ├── 0_auto_tile_convert_match.py    # Preprocessing: stretch, tile, histogram match
│   ├── 1_predict_tiles_overlap_fused.py# Sliding-window inference + TTA + fusion
│   ├── 2_stitch_probs_to_geotiff.py   # Stitch tile probabilities → GeoTIFF
│   ├── 3_stitch_masks_to_geotiff.py   # Stitch binary masks → scene road mask
│   ├── 4_remove_small_patches.py      # Remove small blobs, fill small holes
│   └── 5_raster_to_shp.py             # Raster mask → centerline Shapefile
├── src/                         # Model & utility library (imported by code/)
│   ├── models/                  # UNet / UNet++ / SegNet
│   ├── trainer.py               # Training loop (early stopping, history logging)
│   ├── datasets.py              # PyTorch Dataset utilities
│   ├── data_augmentation.py     # Training-time augmentation
│   ├── loss.py                  # Dice loss
│   ├── metrics.py               # Accuracy / F1
│   ├── predicter.py             # Batch prediction utilities
│   ├── postprocessing.py        # Prediction post-processing
│   ├── submission.py            # Mask → submission-format helpers
│   ├── plot_utils.py            # Training curves, image grids
│   └── path.py                  # Centralized path management
├── input/                       # Place input scenes (*.tif) here
├── models/                      # Place model weights (*.pt) here (not included)
└── results/                     # Pipeline output directory
```

## Installation

Requires **Python 3.8+**.

```bash
git clone https://github.com/xw891801-512/unet-road-segmentation.git
cd unet-road-segmentation
pip install -r requirements.txt
```

`rasterio` and `fiona` are best installed via conda-forge if pip wheels are unavailable:

```bash
conda install -c conda-forge rasterio fiona shapely
```

## Usage

1. Place full-scene GeoTIFF images into `input/`.
2. Place a trained model weight file (e.g. `model-20250821.pt`) into `models/`.
3. Adjust the configuration block at the top of `main.py` (tile sizes, overlap, TTA
   scales, thresholds, cleanup parameters, …) if needed.
4. Run:

```bash
python main.py
```

Each scene in `input/` is processed automatically, producing in `results/<scene_name>/`:

- `<scene_name>_road.tif` — single-band road raster (`0` = background, `60` = road)
- `<scene_name>_road.shp` — line vector centerlines with attribute `code = "0600"`

Individual pipeline stages can also be run standalone; each script in `code/` exposes
its own `argparse` interface (`python code/4_remove_small_patches.py --help`).

## Outputs & Encoding

Road pixels are encoded with class value `60` (raster) / `"0600"` (vector attribute),
following the project's land-cover classification scheme. The vector output keeps the
georeferencing (CRS) of the source imagery.

## License

Code provided for methodology demonstration. The imagery and trained weights used in the
original project are proprietary and are not distributed with this repository.
