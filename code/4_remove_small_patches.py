#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, warnings
from pathlib import Path
import numpy as np
import rasterio

# SciPy（连通域/形态学/填洞）
try:
    from scipy import ndimage as ndi
    from scipy.ndimage import binary_erosion
    _has_scipy = True
except Exception:
    _has_scipy = False

# ================= 工具函数 =================

def px_area(transform):
    return abs(transform.a) * abs(transform.e)

def pixels_from_area_m2(m2, transform):
    a = px_area(transform)
    return int(np.ceil(float(m2) / a)) if a > 0 else None

def remove_small_objects(mask, min_pixels=0, connectivity=8):
    if min_pixels <= 1 or not _has_scipy:
        return mask
    st = np.ones((3, 3), bool) if connectivity == 8 else np.array([[0,1,0],[1,1,1],[0,1,0]], bool)
    lab, num = ndi.label(mask, structure=st)
    if num == 0:
        return mask
    cnt = np.bincount(lab.ravel())
    small = (cnt < int(min_pixels)); small[0] = False
    mask[small[lab]] = False
    return mask

def fill_small_holes(mask, max_hole_pixels=0, connectivity=8):
    if max_hole_pixels <= 0 or not _has_scipy:
        return mask
    filled = ndi.binary_fill_holes(mask)
    holes = filled & (~mask)
    st = np.ones((3, 3), bool) if connectivity == 8 else np.array([[0,1,0],[1,1,1],[0,1,0]], bool)
    lab, num = ndi.label(holes, structure=st)
    if num == 0:
        return mask
    cnt = np.bincount(lab.ravel())
    small = (cnt <= int(max_hole_pixels)); small[0] = False
    add = small[lab]
    mask2 = mask.copy(); mask2[add] = True
    return mask2

def build_footprint_mask(src_path, nodata=None, perband_black_thr=None):
    """
    生成全幅有效区（True=有效）。
    优先 dataset_mask（且必须非全0）；否则 nodata；再否则逐波段黑阈；最后全0判无效。
    """
    with rasterio.open(src_path) as ref:
        # 1) dataset_mask（必须非全0）
        try:
            m = ref.dataset_mask()
            if m.ndim == 3: m = m[0]
            if m.max() > 0:
                return (m > 0).astype(np.uint8)
        except Exception:
            pass
        # 2) 回退：nodata / 逐波段黑阈 / 全0
        arr = ref.read()  # (C,H,W)
        nd = ref.nodata if ref.nodata is not None else nodata
        if nd is not None:
            valid = ~np.all(arr == nd, axis=0)
        else:
            if perband_black_thr is not None:
                valid = ~np.all(arr <= float(perband_black_thr), axis=0)
            else:
                valid = ~np.all(arr == 0, axis=0)
        return valid.astype(np.uint8)

def erode_valid_mask(valid_mask, erode=0):
    if erode and erode > 0 and _has_scipy:
        border = ~(valid_mask > 0)
        for _ in range(int(erode)):
            border = binary_erosion(border)
        valid_mask = ((~border) & (valid_mask > 0)).astype(np.uint8)
    return valid_mask

# ================= 主流程 =================

def main():
    ap = argparse.ArgumentParser(
        description="Remove small patches/holes from a road mask. Optionally re-clip to valid footprint."
    )
    ap.add_argument("--in-tif", required=True, help="输入道路掩膜 GeoTIFF（0/1、0/60 等均可）")
    ap.add_argument("--out-tif", required=True, help="输出清理后的 GeoTIFF")

    # 识别与编码
    ap.add_argument("--tagval", type=int, default=60, help="输出道路像素值（默认60）")
    ap.add_argument("--any-positive-as-road", action="store_true",
                    help="把所有 >0 当作道路进行处理，但写回统一编码为 --tagval（兼容 0/1、0/60、0/255）")

    # 去小斑块 / 填洞
    ap.add_argument("--min-area-px", type=int, default=0)
    ap.add_argument("--min-area-m2", type=float, default=None)
    ap.add_argument("--fill-holes-px", type=int, default=0)
    ap.add_argument("--fill-holes-m2", type=float, default=None)
    ap.add_argument("--connectivity", type=int, default=8, choices=[4, 8])
    ap.add_argument("--keep-largest", type=int, default=0, help="仅保留最大的N个连通域（0=不启用）")

    # footprint 裁剪（可选）
    ap.add_argument("--src-tif", type=str, default=None, help="原始大图，用于生成有效区footprint（可选）")
    ap.add_argument("--src-nodata", type=float, default=None, help="显式 nodata（覆盖文件头）")
    ap.add_argument("--perband-black-thr", type=float, default=None, help="逐波段黑阈（如 3），辅助识别四角黑填充")
    ap.add_argument("--erode", type=int, default=0, help="有效区向内腐蚀像素数（0/1/2/3）")
    ap.add_argument("--skip-footprint", action="store_true",
                    help="强制跳过 footprint 遮蔽（即使提供了 --src-tif 也不裁剪）")

    ap.add_argument("--set-colormap", type=str, default=None, help="R,G,B；0透明，tagval着色")

    args = ap.parse_args()

    in_path = Path(args.in_tif); out_path = Path(args.out_tif)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(in_path) as src:
        prof = src.profile.copy()
        prof.update(driver="GTiff", dtype="uint8", count=1, nodata=0,
                    compress=prof.get("compress", "LZW"), tiled=True, BIGTIFF="IF_SAFER")
        arr = src.read(1)
        transform = src.transform
        try:
            ds_mask0 = src.dataset_mask()
            if ds_mask0.ndim == 3: ds_mask0 = ds_mask0[0]
        except Exception:
            ds_mask0 = None
        try:
            src_cmap = src.colormap(1)
        except Exception:
            src_cmap = None

    tagval = int(args.tagval)
    if tagval == 0:
        warnings.warn("tagval=0 可能导致输出全0，不建议使用。")

    # —— 道路判定（容错） ——
    if args.any_positive_as_road:
        road = (arr > 0)
    else:
        road = (arr == tagval)

    # —— 像素/面积阈值换算 ——
    min_px = int(args.min_area_px) if args.min_area_px else 0
    if args.min_area_m2 is not None:
        px_from_m2 = pixels_from_area_m2(args.min_area_m2, transform)
        if px_from_m2 is not None:
            min_px = max(min_px, px_from_m2)

    hole_px = int(args.fill_holes_px) if args.fill_holes_px else 0
    if args.fill_holes_m2 is not None:
        px_from_m2 = pixels_from_area_m2(args.fill_holes_m2, transform)
        if px_from_m2 is not None:
            hole_px = max(hole_px, px_from_m2)

    # —— 去小斑块 / 保留最大N块 / 填小洞 ——
    road = remove_small_objects(road, min_pixels=min_px, connectivity=args.connectivity)

    if args.keep_largest and _has_scipy:
        st = np.ones((3, 3), bool) if args.connectivity == 8 else np.array([[0,1,0],[1,1,1],[0,1,0]], bool)
        lab, num = ndi.label(road, structure=st)
        if num > args.keep_largest:
            cnt = np.bincount(lab.ravel())
            order = np.argsort(cnt[1:])[::-1] + 1
            keep_ids = set(order[:args.keep_largest].tolist())
            road = np.isin(lab, list(keep_ids))

    if hole_px > 0:
        road = fill_small_holes(road, max_hole_pixels=hole_px, connectivity=args.connectivity)

    # —— 写回统一编码 0/tagval ——
    out = np.zeros_like(arr, dtype=np.uint8)
    out[road] = np.uint8(tagval)

    H, W = out.shape

    # == footprint 遮蔽（仅当提供了 src 且未要求跳过时才执行） ==
    did_mask = False
    mask_full = None
    if (args.src_tif is not None) and (not args.skip_footprint):
        valid = build_footprint_mask(args.src_tif, nodata=args.src_nodata,
                                     perband_black_thr=args.perband_black_thr)
        valid = erode_valid_mask(valid, erode=args.erode)
        vh, vw = valid.shape
        hh, ww = min(H, vh), min(W, vw)

        valid_final = np.zeros((H, W), dtype=bool)
        valid_final[:hh, :ww] = (valid[:hh, :ww] > 0)
        out[~valid_final] = 0
        mask_full = (valid_final.astype(np.uint8) * 255)
        did_mask = True

    # 写文件
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(out, 1)
        # 调色板：0透明
        try:
            if args.set_colormap:
                r, g, b = (int(x) for x in args.set_colormap.split(","))
                dst.write_colormap(1, {0: (0,0,0,0), int(tagval): (r, g, b, 255)})
            elif src_cmap:
                dst.write_colormap(1, src_cmap)
        except Exception as e:
            warnings.warn(f"write_colormap failed: {e}")

        # 只有做了 footprint 才写 dataset mask；否则完全不写，确保“不裁剪”
        try:
            if did_mask and (mask_full is not None):
                dst.write_mask(mask_full)
        except Exception as e:
            warnings.warn(f"write_mask failed: {e}")

    msg = "✅ Cleaned & re-masked GeoTIFF saved to: " + str(out_path) if did_mask \
          else "✅ Cleaned GeoTIFF saved (no footprint masking): " + str(out_path)
    print(msg)

if __name__ == "__main__":
    main()
