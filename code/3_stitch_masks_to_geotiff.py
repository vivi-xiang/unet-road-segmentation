#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, argparse, warnings, shutil, glob
from pathlib import Path
import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_origin, array_bounds, rowcol

try:
    from scipy.ndimage import binary_erosion
    _has_scipy = True
except Exception:
    _has_scipy = False


def list_tiles(tile_dir):
    exts = (".tif", ".tiff")
    return sorted([p for p in Path(tile_dir).rglob("*") if p.suffix.lower() in exts])


def read_bin_png(path_png, tagval):
    im = Image.open(path_png).convert("L")
    arr = np.array(im)
    return np.where(arr > 127, tagval, 0).astype(np.uint8)


def read_prob_npy(path_npy, thr, tagval):
    arr = np.load(path_npy).astype(np.float32)  # [0,1]
    return (arr > thr).astype(np.uint8) * tagval


def ensure_size(arr, h, w):
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr
    im = Image.fromarray(arr)
    im = im.resize((w, h), Image.NEAREST)
    return np.array(im, dtype=np.uint8)


def compute_canvas_from_tiles(tiles):
    if not tiles:
        raise RuntimeError("No tile geotiff found.")
    with rasterio.open(tiles[0]) as ds0:
        crs = ds0.crs
        t0 = ds0.transform
        resx = abs(t0.a)
        resy = abs(t0.e)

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


def get_ul_corner(ds: rasterio.io.DatasetReader):
    return ds.transform.c, ds.transform.f


def safe_rm(pathlike):
    p = Path(pathlike)
    if not p.exists():
        return
    try:
        if p.is_dir():
            shutil.rmtree(p)
            print(f"🧹 Removed dir: {p}")
        else:
            p.unlink()
            print(f"🧹 Removed file: {p}")
    except Exception as e:
        warnings.warn(f"Failed to remove {p}: {e}")


def build_footprint_mask(ref_path, nodata=None):
    """
    从 src/ref 影像生成全幅有效掩膜（True=有效）；优先使用 nodata；
    若无 nodata，则将“多波段全 0”视为无效。
    """
    with rasterio.open(ref_path) as src:
        profile = src.profile.copy()
        arr = src.read()  # (C,H,W)
        nd = src.nodata if src.nodata is not None else nodata
        if nd is not None:
            invalid = np.all(arr == nd, axis=0)
        else:
            invalid = np.all(arr == 0, axis=0)
        valid = ~invalid
        return valid.astype(np.uint8), profile


def apply_footprint_to_mask(mask_arr, valid_mask, erode=0):
    """
    将二值道路结果限定在有效区；erode>0 时向内腐蚀以去掉缝/黑边
    """
    m = (mask_arr > 0) & (valid_mask > 0)
    if erode and erode > 0:
        if _has_scipy:
            border = ~m
            for _ in range(erode):
                border = binary_erosion(border)
            m = m & (~border)
        else:
            m[0, :] = 0
            m[-1, :] = 0
            m[:, 0] = 0
            m[:, -1] = 0
    return m.astype(np.uint8)


def build_local_valid_mask(ds, perband_black_thr=None):
    """
    对单个 tile 构建本地有效掩膜（True=有效，False=无效/填充区）。
    优先使用 dataset_mask() 或 nodata；否则用逐波段阈值判断“全黑”像素。
    """
    # 1) 优先：dataset_mask（Alpha/掩膜）
    try:
        m = ds.dataset_mask()
        if m.ndim == 3:
            m = m[0]
        return (m > 0)
    except Exception:
        pass

    # 2) 其次：按 nodata 判断
    nb = ds.count
    idx = list(range(1, min(3, nb) + 1))
    bands = ds.read(indexes=idx)
    nd = ds.nodata
    if nd is not None:
        invalid = np.all(bands == nd, axis=0)
        return ~invalid

    # 3) 兜底：逐波段黑阈（例如 <=3 视为“黑填充”）
    thr = float(perband_black_thr) if perband_black_thr is not None else 0.0
    return ~np.all(bands <= thr, axis=0)


def stitch_and_export(
    tile_dir,
    pred_dir,
    out_tif,
    png_suffix="_bin.png",
    use_prob=False,
    prob_suffix="_prob.npy",
    prob_thr=0.5,
    ref_tif=None,
    tagval=60,
    set_colormap=None,
    clean=False,
    clip_to_ref=True,
    bg_white_thr=None,
    bg_black_thr=None,
    perband_white_thr=None,
    perband_black_thr=None,
    src_tif=None,
    src_nodata=None,
    erode=0,
):
    tile_paths = list_tiles(tile_dir)
    if not tile_paths:
        raise FileNotFoundError(f"No tiles found under {tile_dir}")

    # 画布：优先 src_tif -> ref_tif -> 从切片推断
    if src_tif:
        with rasterio.open(src_tif) as ref:
            crs = ref.crs
            out_transform = ref.transform
            out_h, out_w = ref.height, ref.width
            canvas_from = "src_tif"
    elif ref_tif:
        with rasterio.open(ref_tif) as ref:
            crs = ref.crs
            out_transform = ref.transform
            out_h, out_w = ref.height, ref.width
            canvas_from = "ref_tif"
    else:
        crs, out_transform, out_h, out_w = compute_canvas_from_tiles(tile_paths)
        canvas_from = "tiles"
    print(f"🧭 Canvas from: {canvas_from} ({out_w}x{out_h})")

    profile = {
        "driver": "GTiff",
        "dtype": "uint8",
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
        "nodata": 0,
        "BIGTIFF": "IF_SAFER",
    }

    out_path = Path(out_tif)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(out_path, "w", **profile) as dst_w:
        dst_w.write(np.zeros((1, out_h, out_w), dtype=np.uint8))

    # === 回写前：对每个 tile 做“本地有效区遮蔽”，杜绝在填充 0 区出现道路 ===
    with rasterio.open(out_path, "r+") as dst:
        for p in tile_paths:
            base = Path(p).stem
            pred_png = Path(pred_dir) / (base + png_suffix)
            pred_npy = Path(pred_dir) / (base + prob_suffix)

            if use_prob:
                if pred_npy.exists():
                    pred = read_prob_npy(pred_npy, prob_thr, tagval)
                elif pred_png.exists():
                    pred = read_bin_png(pred_png, tagval)
                else:
                    warnings.warn(f"Prediction not found for tile: {base}")
                    continue
            else:
                if pred_png.exists():
                    pred = read_bin_png(pred_png, tagval)
                elif pred_npy.exists():
                    pred = read_prob_npy(pred_npy, prob_thr, tagval)
                else:
                    warnings.warn(f"Prediction not found for tile: {base}")
                    continue

            with rasterio.open(p) as ds:
                th, tw = ds.height, ds.width
                ulx, uly = get_ul_corner(ds)

                # 本地有效掩膜（优先 dataset_mask/nodata，兜底逐波段≤阈值判黑）
                valid_local = build_local_valid_mask(ds, perband_black_thr=perband_black_thr)

            pred = ensure_size(pred, th, tw)
            if valid_local.shape != (th, tw):
                valid_local = valid_local[:th, :tw]
            # 关键：tile 内无效/填充区域清零，防止写入矩形四角
            pred[~valid_local] = 0

            r0, c0 = rowcol(out_transform, ulx, uly, op=lambda x: int(np.floor(x)))
            win = Window(c0, r0, tw, th)

            existing = dst.read(1, window=win)
            h, w = existing.shape
            pred = pred[:h, :w]
            merged = np.maximum(existing, pred)
            dst.write(merged, 1, window=win)

        try:
            dst.build_overviews([2, 4, 8, 16], rasterio.enums.Resampling.nearest)
            dst.update_tags(ns="rio_overview", resampling="nearest")
        except Exception as e:
            warnings.warn(f"Build overviews failed: {e}")

    # 调色板（0 透明，tagval 着色）
    if set_colormap:
        r, g, b = set_colormap
        with rasterio.open(out_path, "r+") as dst:
            cm = {0: (0, 0, 0, 0), int(tagval): (int(r), int(g), int(b), 255)}
            dst.write_colormap(1, cm)

    # === 全幅 footprint 遮蔽 + 数据集掩膜（Alpha）写入 ===
    mask_ref = src_tif if src_tif else (ref_tif if ref_tif and clip_to_ref else None)
    if mask_ref:
        try:
            valid_mask, ref_profile = build_footprint_mask(mask_ref, nodata=src_nodata)
            with rasterio.open(out_path, "r+") as dst:
                full = dst.read(1)
                H, W = full.shape
                out_clean = np.zeros_like(full)

                vh, vw = valid_mask.shape
                hh, ww = min(H, vh), min(W, vw)

                masked = apply_footprint_to_mask(
                    full[:hh, :ww], valid_mask[:hh, :ww], erode=erode
                )
                out_clean[:hh, :ww] = masked
                dst.write(out_clean, 1)

                # 写 dataset mask：有效区=255，其它=0，GIS 显示更“听话”
                mask_full = np.zeros((H, W), dtype=np.uint8)
                mask_full[:hh, :ww] = (valid_mask[:hh, :ww] > 0).astype(np.uint8) * 255
                try:
                    dst.write_mask(mask_full)
                except Exception as e:
                    warnings.warn(f"write_mask failed: {e}")

            # 下面为可选二次清理（与以往一致）
            with rasterio.open(mask_ref) as ref, rasterio.open(out_path, "r+") as dst:
                data = dst.read(1)
                ref_h, ref_w = ref.height, ref.width
                data = data[:ref_h, :ref_w]

                try:
                    ref_mask = ref.dataset_mask()
                    if ref_mask.ndim == 3:
                        ref_mask = ref_mask[0]
                    valid = ref_mask[: data.shape[0], : data.shape[1]] > 0
                    data[~valid] = 0
                except Exception as e:
                    warnings.warn(f"dataset_mask failed, skip: {e}")

                if (perband_white_thr is not None) or (perband_black_thr is not None):
                    try:
                        nb = ref.count
                        idx = list(range(1, min(3, nb) + 1))
                        bands = ref.read(indexes=idx).astype(np.float32)
                        bands = bands[:, : data.shape[0], : data.shape[1]]

                        valid2 = np.ones_like(data, dtype=bool)
                        if perband_white_thr is not None:
                            valid2 &= ~np.all(bands >= float(perband_white_thr), axis=0)
                        if perband_black_thr is not None:
                            valid2 &= ~np.all(bands <= float(perband_black_thr), axis=0)
                        data[~valid2] = 0
                    except Exception as e:
                        warnings.warn(f"per-band masking failed: {e}")

                if (bg_white_thr is not None) or (bg_black_thr is not None):
                    try:
                        nb = min(3, ref.count)
                        bands = ref.read(indexes=list(range(1, nb + 1))).astype(np.float32)
                        bmin = bands.reshape(nb, -1).min(axis=1)[:, None, None]
                        bmax = bands.reshape(nb, -1).max(axis=1)[:, None, None]
                        denom = np.maximum(bmax - bmin, 1.0)
                        bands = (bands - bmin) / denom * 255.0
                        meanL = bands.mean(axis=0)[: data.shape[0], : data.shape[1]]
                        valid3 = np.ones_like(meanL, dtype=bool)
                        if bg_white_thr is not None:
                            valid3 &= meanL < float(bg_white_thr)
                        if bg_black_thr is not None:
                            valid3 &= meanL > float(bg_black_thr)
                        data[~valid3] = 0
                    except Exception as e:
                        warnings.warn(f"brightness masking failed: {e}")

                dst.write(data, 1)

            print("✂️  Clipped & masked to src/ref (tile-local + footprint + optional rules).")
        except Exception as e:
            warnings.warn(f"Clip/mask to src/ref failed: {e}")

    print(f"✅ Stitched GeoTIFF saved to: {out_path}")

    if clean:
        safe_rm(pred_dir)
        safe_rm(tile_dir)
        for f in glob.glob(str(Path(out_tif).parent / "*_prob_merged.tif")):
            if Path(f).resolve() != Path(out_tif).resolve():
                safe_rm(f)


def parse_rgb(s):
    if s is None:
        return None
    parts = s.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentError(None, "--rgb expects R,G,B")
    return tuple(int(x) for x in parts)


def main():
    ap = argparse.ArgumentParser(description="Stitch to GeoTIFF (no SHP) with clip & masking.")
    ap.add_argument("--tile-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out-tif", required=True)
    ap.add_argument("--png-suffix", default="_bin.png")
    ap.add_argument("--use-prob", action="store_true")
    ap.add_argument("--prob-suffix", default="_prob.npy")
    ap.add_argument("--prob-thr", type=float, default=0.5)
    ap.add_argument("--ref-tif", type=str, default=None, help="旧：可作为裁剪/掩膜参考")
    ap.add_argument("--src-tif", type=str, default=None, help="新：指向 input/ 下的原始影像，作为回拼与有效区 footprint 参考（推荐）")
    ap.add_argument("--src-nodata", type=float, default=None, help="显式指定 src_tif 的 nodata（覆盖文件头）")
    ap.add_argument("--erode", type=int, default=0, help="有效区向内腐蚀像素数，清缝/黑边（0/1/2/3）")
    ap.add_argument("--tagval", type=int, default=60)
    ap.add_argument("--rgb", type=str, default=None, help="调色板 R,G,B")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--no-clip-to-ref", action="store_true")
    ap.add_argument("--bg-white-thr", type=int, default=None)
    ap.add_argument("--bg-black-thr", type=int, default=None)
    ap.add_argument("--perband-white-thr", type=float, default=None, help="所有波段>=该值判为白背景清零（如 250）")
    ap.add_argument("--perband-black-thr", type=float, default=None, help="所有波段<=该值判为黑背景清零（如 3）")

    args = ap.parse_args()
    set_colormap = parse_rgb(args.rgb) if args.rgb else None

    stitch_and_export(
        tile_dir=args.tile_dir,
        pred_dir=args.pred_dir,
        out_tif=args.out_tif,
        png_suffix=args.png_suffix,
        use_prob=args.use_prob,
        prob_suffix=args.prob_suffix,
        prob_thr=args.prob_thr,
        ref_tif=args.ref_tif,
        tagval=args.tagval,
        set_colormap=set_colormap,
        clean=args.clean,
        clip_to_ref=not args.no_clip_to_ref,
        bg_white_thr=args.bg_white_thr,
        bg_black_thr=args.bg_black_thr,
        perband_white_thr=args.perband_white_thr,
        perband_black_thr=args.perband_black_thr,
        src_tif=args.src_tif,
        src_nodata=args.src_nodata,
        erode=args.erode,
    )


if __name__ == "__main__":
    main()
