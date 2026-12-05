#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, argparse, warnings
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_origin, array_bounds, rowcol

def list_tiles(tile_dir):
    exts = (".tif", ".tiff")
    return sorted([p for p in Path(tile_dir).rglob("*") if p.suffix.lower() in exts])

def compute_canvas_from_tiles(tiles):
    if not tiles:
        raise RuntimeError("No tile geotiff found.")
    with rasterio.open(tiles[0]) as ds0:
        crs = ds0.crs
        t0 = ds0.transform
        resx = abs(t0.a); resy = abs(t0.e)

    minx = miny = float("inf")
    maxx = maxy = float("-inf")
    for p in tiles:
        with rasterio.open(p) as ds:
            h, w = ds.height, ds.width
            ymin, xmin, ymax, xmax = array_bounds(h, w, ds.transform)
            minx = min(minx, xmin)
            miny = min(miny, ymin)
            maxx = max(maxx, xmax)
            maxy = max(maxy, ymax)

    out_w = int(round((maxx - minx) / resx))
    out_h = int(round((maxy - miny) / resy))
    out_transform = from_origin(minx, maxy, resx, resy)
    return crs, out_transform, out_h, out_w

def get_ul_corner(ds):
    return ds.transform.c, ds.transform.f

def ensure_size_float(arr, h, w):
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr
    import PIL.Image as PImage
    im = PImage.fromarray((arr * 255).astype(np.uint8)).resize((w, h), PImage.NEAREST)
    return np.array(im, dtype=np.float32) / 255.0

def stitch_prob(tile_dir, pred_dir, out_tif, prob_suffix="_prob.npy", ref_tif=None):
    tile_paths = list_tiles(tile_dir)
    if not tile_paths:
        raise FileNotFoundError(f"No tiles found under {tile_dir}")

    # 画布：优先使用 ref_tif（原始大图），否则回退到用切块推算
    if ref_tif:
        with rasterio.open(ref_tif) as ref:
            crs = ref.crs
            out_transform = ref.transform
            out_h, out_w = ref.height, ref.width
    else:
        crs, out_transform, out_h, out_w = compute_canvas_from_tiles(tile_paths)

    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "width": out_w,
        "height": out_h,
        "crs": crs,
        "transform": out_transform,
        "compress": "LZW",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "interleave": "band",
        "nodata": 0.0,
    }

    out_path = Path(out_tif)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 先创建全 0，再 r+ 打开以便读写融合
    with rasterio.open(out_path, "w", **profile) as dst_w:
        dst_w.write(np.zeros((1, out_h, out_w), dtype=np.float32))

    with rasterio.open(out_path, "r+") as dst:
        for p in tile_paths:
            base = Path(p).stem
            prob_path = Path(pred_dir) / (base + prob_suffix)
            if not prob_path.exists():
                warnings.warn(f"Prob not found for tile: {base}")
                continue

            prob = np.load(prob_path).astype(np.float32)  # [0,1]
            with rasterio.open(p) as ds:
                th, tw = ds.height, ds.width
                ulx, uly = get_ul_corner(ds)

            prob = ensure_size_float(prob, th, tw)

            r0, c0 = rowcol(out_transform, ulx, uly, op=lambda x: int(np.floor(x)))
            win = Window(c0, r0, tw, th)

            existing = dst.read(1, window=win)
            h, w = existing.shape
            prob = prob[:h, :w]
            merged = np.maximum(existing, prob)  # 重叠取最大
            dst.write(merged, 1, window=win)

    print(f"✅ Stitched PROB GeoTIFF saved to: {out_path}")

def main():
    ap = argparse.ArgumentParser(description="Stitch per-tile *_prob.npy into a single float32 probability GeoTIFF (aligned to ref tif if provided).")
    ap.add_argument("--tile-dir", required=True, help="GeoTIFF 切块目录（带CRS）")
    ap.add_argument("--pred-dir", required=True, help="预测目录（含 *_prob.npy）")
    ap.add_argument("--out-tif", required=True, help="输出概率 GeoTIFF 路径")
    ap.add_argument("--prob-suffix", default="_prob.npy")
    ap.add_argument("--ref-tif", type=str, default=None, help="参考大图（强烈推荐：原始 Tile1.tif）")
    args = ap.parse_args()

    stitch_prob(
        tile_dir=args.tile_dir,
        pred_dir=args.pred_dir,
        out_tif=args.out_tif,
        prob_suffix=args.prob_suffix,
        ref_tif=args.ref_tif
    )

if __name__ == "__main__":
    main()
