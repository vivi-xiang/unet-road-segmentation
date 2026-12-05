#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, warnings
from pathlib import Path
import numpy as np
import rasterio
from rasterio import features
from rasterio.transform import xy
import fiona
from shapely.geometry import shape, mapping, Polygon, LineString, MultiPolygon, MultiLineString
from shapely.ops import unary_union

# 可选：骨架提取（导线时更像中心线）
try:
    from skimage.morphology import skeletonize
    _has_skimage = True
except Exception:
    _has_skimage = False

# ===================== 工具函数 =====================

def px_area(transform):
    return abs(transform.a) * abs(transform.e)

def px_to_m(px, transform):
    resx, resy = abs(transform.a), abs(transform.e)
    return float(px) * max(resx, resy)

def polygonize_mask(mask, transform):
    polys = []
    for geom, val in features.shapes(mask.astype(np.uint8), mask=mask, transform=transform):
        if val != 1:
            continue
        try:
            shp = shape(geom)
            if shp.is_empty:
                continue
            if isinstance(shp, Polygon):
                polys.append(shp)
            elif isinstance(shp, MultiPolygon):
                polys.extend([p for p in shp.geoms if isinstance(p, Polygon)])
        except Exception:
            continue
    return polys

# ---------- 骨架像素 → 折线 ----------
NB8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

def _neighbors8(rr, cc, H, W, skel):
    for dr, dc in NB8:
        r, c = rr + dr, cc + dc
        if 0 <= r < H and 0 <= c < W and skel[r, c]:
            yield r, c

def build_lines_from_skeleton(skel, transform, min_len_px=0):
    H, W = skel.shape
    deg = np.zeros_like(skel, dtype=np.uint8)
    rr, cc = np.where(skel)
    for r, c in zip(rr, cc):
        deg[r, c] = sum(1 for _ in _neighbors8(r, c, H, W, skel))

    nodes = {(r, c) for r, c in zip(rr, cc) if deg[r, c] != 2}
    visited = set()
    lines = []

    def to_xy(r, c):
        x, y = xy(transform, r, c, offset='center')
        return (x, y)

    for s in list(nodes):
        r0, c0 = s
        for n in _neighbors8(r0, c0, H, W, skel):
            if (s, n) in visited or (n, s) in visited:
                continue
            if not skel[n]:
                continue

            path = [s]
            prev, cur = s, n
            while True:
                path.append(cur)
                visited.add((prev, cur)); visited.add((cur, prev))
                if deg[cur] != 2:
                    break
                nxt = [p for p in _neighbors8(cur[0], cur[1], H, W, skel) if p != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]

            if len(path) >= max(2, int(min_len_px)):
                coords = [to_xy(r, c) for r, c in path]
                try:
                    ls = LineString(coords)
                    if ls.length > 0:
                        lines.append(ls)
                except Exception:
                    pass
    return lines

def write_shp(out_path, crs_wkt, geom_type, features_iter, schema_props):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    schema = {'geometry': geom_type, 'properties': schema_props}
    kwargs = {
        'driver': 'ESRI Shapefile',
        'schema': schema,
        'encoding': 'UTF-8',
    }
    if crs_wkt:
        kwargs['crs_wkt'] = crs_wkt

    with fiona.open(out_path, 'w', **kwargs) as dst:
        for feat in features_iter:
            dst.write(feat)
    print(f"✅ Shapefile saved: {out_path}")

# ===================== 主流程 =====================

def main():
    ap = argparse.ArgumentParser(description="Raster (road mask) → Shapefile (polygons or lines).")
    ap.add_argument("--in-tif", required=True)
    ap.add_argument("--out-shp", required=True)
    ap.add_argument("--tagval", type=int, default=60, help="道路像素值（默认60）")
    ap.add_argument("--mode", choices=["polygons", "lines"], default="polygons", help="输出面或线")
    # 过滤阈值
    ap.add_argument("--min-area-px", type=int, default=0, help="（polygons）最小面积（像素）")
    ap.add_argument("--min-area-m2", type=float, default=None, help="（polygons）最小面积（m²）")
    ap.add_argument("--min-length-px", type=int, default=0, help="（lines）最小长度（像素点数）")
    ap.add_argument("--min-length-m", type=float, default=None, help="（lines）最小长度（米）")
    ap.add_argument("--dissolve", action="store_true", help="（polygons）溶解成单一(多)面")
    ap.add_argument("--simplify", type=float, default=0.0, help="简化容差（与坐标单位一致；0=不简化）")
    # 新增：常量属性（保留前导零，建议字符串）
    ap.add_argument("--attr-name", type=str, default="code", help="常量属性字段名（默认 code）")
    ap.add_argument("--attr-value", type=str, default="0600", help="常量属性的字符串值（默认 '0600'）")
    args = ap.parse_args()

    in_path = Path(args.in_tif)
    if not in_path.exists():
        raise FileNotFoundError(in_path)

    with rasterio.open(in_path) as src:
        arr = src.read(1)
        crs_wkt = src.crs.wkt if src.crs else None
        transform = src.transform

    tagval = int(args.tagval)
    mask = (arr == tagval) | ((tagval == 0) & (arr > 0))
    if not np.any(mask):
        warnings.warn("输入中没有检测到道路像素（全 0）；将输出空 Shapefile。")

    attr_name = args.attr_name
    attr_value = str(args.attr_value)  # 保留前导零

    if args.mode == "polygons":
        polys = polygonize_mask(mask, transform)

        area_thr_m2 = 0.0
        if args.min_area_px and args.min_area_px > 0:
            area_thr_m2 = max(area_thr_m2, float(args.min_area_px) * px_area(transform))
        if args.min_area_m2 is not None:
            area_thr_m2 = max(area_thr_m2, float(args.min_area_m2))
        if area_thr_m2 > 0 and polys:
            polys = [p for p in polys if float(p.area) >= area_thr_m2]

        if args.dissolve and polys:
            uni = unary_union(polys)
            if isinstance(uni, Polygon):
                polys = [uni]
            elif isinstance(uni, MultiPolygon):
                polys = [g for g in uni.geoms if isinstance(g, Polygon)]
            else:
                polys = []

        if args.simplify and args.simplify > 0 and polys:
            polys = [p.simplify(args.simplify, preserve_topology=True) for p in polys]

        def gen_feats():
            for i, p in enumerate(polys, 1):
                props = {'id': i, 'area_m2': float(p.area), attr_name: attr_value}
                yield {'geometry': mapping(p), 'properties': props}

        write_shp(args.out_shp, crs_wkt, "Polygon",
                  gen_feats(), schema_props={'id': 'int', 'area_m2': 'float', attr_name: 'str:16'})

    else:
        min_len_m = 0.0
        if args.min_length_px and args.min_length_px > 0:
            min_len_m = max(min_len_m, px_to_m(args.min_length_px, transform))
        if args.min_length_m is not None:
            min_len_m = max(min_len_m, float(args.min_length_m))

        if _has_skimage:
            skel = skeletonize(mask.astype(bool))
            min_len_px = int(np.ceil(min_len_m / max(abs(transform.a), abs(transform.e)))) if min_len_m > 0 else 0
            lines = build_lines_from_skeleton(skel, transform, min_len_px=min_len_px)
        else:
            warnings.warn("缺少 scikit-image，退化为边界转线（非中心线）。")
            polys = polygonize_mask(mask, transform)
            lines = []
            for p in polys:
                try:
                    lines.append(LineString(p.exterior.coords))
                except Exception:
                    pass

        if args.simplify and args.simplify > 0 and lines:
            lines = [ln.simplify(args.simplify, preserve_topology=False) for ln in lines]

        if min_len_m > 0 and lines:
            lines = [ln for ln in lines if float(ln.length) >= min_len_m]

        def gen_feats():
            for i, ln in enumerate(lines, 1):
                props = {'id': i, 'length_m': float(ln.length), attr_name: attr_value}
                yield {'geometry': mapping(ln), 'properties': props}

        write_shp(args.out_shp, crs_wkt, "LineString",
                  gen_feats(), schema_props={'id': 'int', 'length_m': 'float', attr_name: 'str:16'})

if __name__ == "__main__":
    main()
