#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, warnings
from pathlib import Path
import numpy as np
import cv2
from tqdm import tqdm
from skimage import exposure

import rasterio
from rasterio.windows import Window
from rasterio.windows import transform as win_transform

# ---------- 基础工具 ----------

def list_inputs(in_path, exts=(".tif", ".tiff")):
    p = Path(in_path)
    if p.is_file():
        return [p]
    return sorted([q for q in p.rglob("*") if q.suffix.lower() in exts])

def percentile(v, p_low=1, p_high=99):
    v = v.astype(np.float32)
    lo = np.percentile(v, p_low)
    hi = np.percentile(v, p_high)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        if hi <= lo:
            lo, hi = 0.0, 1.0
    return lo, hi

def stretch_to_uint8(arr, lo, hi):
    x = (arr.astype(np.float32) - lo) / (hi - lo + 1e-6)
    x = np.clip(x, 0, 1)
    return (x * 255.0).astype(np.uint8)

def pick_rgb_indices(band_order="BGRN", src_count=4):
    order = band_order.upper()
    assert all(ch in order for ch in "RGB"), f"band_order '{band_order}' 必须包含 R/G/B"
    # 1-based 索引
    idx = {order[i]: i + 1 for i in range(min(len(order), src_count))}
    # 若源波段不足，回退使用1通道
    r = idx.get("R", 1)
    g = idx.get("G", 1)
    b = idx.get("B", 1)
    return r, g, b

def write_geotiff_rgb8(dst_path: Path, rgb_uint8: np.ndarray, crs, transform):
    h, w, _ = rgb_uint8.shape
    profile = {
        "driver": "GTiff",
        "dtype": "uint8",
        "count": 3,
        "width": w,
        "height": h,
        "crs": crs,
        "transform": transform,
        "compress": "LZW",
        "photometric": "RGB",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "interleave": "pixel",
        "nodata": 0
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(np.transpose(rgb_uint8, (2, 0, 1)))  # (C,H,W)

def read_ref_rgb_images(ref_dir):
    """读取参考图（可为 tif/jpg/png），统一成 uint8 RGB 列表。"""
    if ref_dir is None:
        return []
    exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
    paths = sorted([p for p in Path(ref_dir).rglob("*") if p.suffix.lower() in exts])
    refs = []
    for p in paths:
        if p.suffix.lower() in (".tif", ".tiff"):
            try:
                with rasterio.open(p) as ds:
                    c = ds.count
                    if c >= 3:
                        arr = ds.read([1,2,3])  # 简单取前三波段
                    else:
                        arr = np.stack([ds.read(1)]*3, axis=0)
                    arr = np.transpose(arr, (1,2,0))
                    # 拉伸到 8 位以便做匹配
                    lo, hi = percentile(arr, 1, 99)
                    refs.append(stretch_to_uint8(arr, lo, hi))
            except Exception as e:
                warnings.warn(f"读取参考 tif 失败 {p}: {e}")
        else:
            im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if im is None: 
                continue
            if im.ndim == 2: im = np.stack([im]*3, axis=-1)
            if im.shape[2] == 4: im = im[:,:,:3]
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            if im.dtype != np.uint8:
                lo, hi = percentile(im, 1, 99)
                im = stretch_to_uint8(im, lo, hi)
            refs.append(im)
    return refs

def style_match(img_rgb_u8, ref_list_u8, blend=1.0):
    if not ref_list_u8 or blend <= 0:
        return img_rgb_u8
    matched = []
    for ref in ref_list_u8:
        ref_rsz = cv2.resize(ref, (img_rgb_u8.shape[1], img_rgb_u8.shape[0]), interpolation=cv2.INTER_AREA)
        m = exposure.match_histograms(img_rgb_u8, ref_rsz, channel_axis=2)
        matched.append(m.astype(np.float32))
    avg = np.mean(matched, axis=0)
    out = (blend * avg + (1 - blend) * img_rgb_u8).clip(0, 255).astype(np.uint8)
    return out

# ---------- 单文件处理：转换 + 切块 + 匹配 ----------

def process_one(in_path: Path, out_dir: Path, tile_size=512, stride=512,
                band_order="BGRN", p_low=1, p_high=99, refs=None, blend=0.0):

    with rasterio.open(in_path) as src:
        W, H, C = src.width, src.height, src.count
        crs, transform = src.crs, src.transform

        # 选择 R/G/B 源波段；若源不足3，复制单波段
        if C >= 3:
            r_id, g_id, b_id = pick_rgb_indices(band_order, C)
        else:
            r_id = g_id = b_id = 1

        # 计算全图的拉伸阈值（每通道），保证各 tile 颜色一致
        r_full = src.read(r_id)
        g_full = src.read(g_id)
        b_full = src.read(b_id)
        r_lo, r_hi = percentile(r_full, p_low, p_high)
        g_lo, g_hi = percentile(g_full, p_low, p_high)
        b_lo, b_hi = percentile(b_full, p_low, p_high)
        del r_full, g_full, b_full

        name = in_path.stem
        out_img_dir = out_dir / "tiles"
        out_img_dir.mkdir(parents=True, exist_ok=True)

        meta = []
        idx = 0
        for top in tqdm(range(0, H, stride), desc=f"Processing {name}"):
            h_eff = min(tile_size, H - top)
            for left in range(0, W, stride):
                w_eff = min(tile_size, W - left)
                window = Window(left, top, w_eff, h_eff)
                T = win_transform(window, transform)

                # 读到窗口
                r = src.read(r_id, window=window)
                g = src.read(g_id, window=window)
                b = src.read(b_id, window=window)

                # 统一按全图阈值拉伸到 uint8（避免拼接色差）
                r8 = stretch_to_uint8(r, r_lo, r_hi)
                g8 = stretch_to_uint8(g, g_lo, g_hi)
                b8 = stretch_to_uint8(b, b_lo, b_hi)
                rgb = np.stack([r8, g8, b8], axis=-1)  # (h,w,3)

                # 可选直方图匹配
                if refs and blend > 0:
                    rgb = style_match(rgb, refs, blend=blend)

                # 写 GeoTIFF（带空间参考）
                out_path = out_img_dir / f"{name}_rgb_{top}_{left}.tif"
                write_geotiff_rgb8(out_path, rgb, crs, T)

                meta.append({
                    "src": str(in_path),
                    "dst": str(out_path),
                    "xywh": [left, top, int(w_eff), int(h_eff)]
                })
                idx += 1

    with open(out_dir / f"{name}_tile_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

# ---------- 主入口 ----------

def main(args):
    inputs = list_inputs(args.in_path)
    if len(inputs) == 0:
        raise FileNotFoundError(f"在 {args.in_path} 未找到 .tif/.tiff")

    refs = read_ref_rgb_images(args.ref_dir) if args.ref_dir else []

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for tif in inputs:
        sub_out = out_root / tif.stem   # 每幅影像一个子目录
        process_one(
            tif, sub_out,
            tile_size=args.tile_size, stride=args.stride,
            band_order=args.band_order,
            p_low=args.p_low, p_high=args.p_high,
            refs=refs, blend=args.blend
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Auto pipeline: GF-2 4-band→RGB(8-bit) + optional histogram matching + GeoTIFF tiling (with CRS)."
    )
    parser.add_argument("--in_path", type=str, required=True,
                        help="输入路径：单个 GeoTIFF 文件或包含多幅 GeoTIFF 的目录")
    parser.add_argument("--out_dir", type=str, required=True, help="输出根目录")
    parser.add_argument("--band_order", type=str, default="BGRN",
                        help="输入多光谱波段顺序（如 BGRN / RGBN / GBRN）")
    parser.add_argument("--p_low", type=float, default=1.0, help="16→8 位百分位拉伸下界")
    parser.add_argument("--p_high", type=float, default=99.0, help="16→8 位百分位拉伸上界")
    parser.add_argument("--tile_size", type=int, default=512, help="切块大小（像素）")
    parser.add_argument("--stride", type=int, default=512, help="步长（像素）；小于 tile_size 可产生重叠")
    parser.add_argument("--ref_dir", type=str, default=None,
                        help="可选：参考风格图目录（tif/jpg/png），用于直方图匹配")
    parser.add_argument("--blend", type=float, default=0.0,
                        help="直方图匹配强度 0~1（0=不匹配，1=完全匹配）")
    args = parser.parse_args()

    main(args)
