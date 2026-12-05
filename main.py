#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import subprocess
import sys
import shutil
from pathlib import Path

# ========== 固定配置（按需修改） ==========
INPUT_DIR   = Path("input")                      # 待处理大图目录（*.tif）
CODE_DIR    = Path("code")                       # 0/1/2/3/4/5 脚本所在目录
WEIGHTS     = Path("models/model-20250821.pt")   # 模型权重路径
OUT_ROOT    = Path("results")                    # 输出根目录

# 0) 切块参数
BAND_ORDER  = "BGRN"
P_LOW, P_HIGH = 1, 99
TILE_SIZE   = 4096
STRIDE      = 4096

# 1) 推理参数（1_predict_tiles_overlap_fused.py）
MODEL        = "unet"
PRED_TILE    = 1024
PRED_OVER    = 256
TTA_SCALES   = "0.75,1.0,1.25"
THR_MODE     = "otsu"       # 可选： "otsu" / "fixed" / "ratio"
TARGET_RATIO = 0.05
MORPH_CLOSE  = 0
EDGE_TRIM    = -1           # -1=默认(overlap//2)，0=关闭，>0=指定像素
SAVE_PROB_NPY_AND_BIN = True

# 2) 是否生成概率整图（2_stitch_probs_to_geotiff.py）
SAVE_PROB_MERGED = False

# 3) 国家标准编码 & 上色
TAGVAL      = 60
RGB         = "200,0,0"    # 不需要调色板可设为 "" 或 None

# 4) 自动清理中间产物（第3步结束后会删 tiles/ preds）
AUTO_CLEAN  = True

# 5) —— 掩膜相关（传给 3 号脚本）——
ERODE_PIX   = 2            # 轻度腐蚀，去缝/黑边
SRC_NODATA  = 0            # 如原图头无 nodata，但你知道具体值，可填如：0 或 -9999

# 6) —— 小斑块清理（第4脚本）——
RUN_CLEAN_SMALL     = True     # 是否在第3步后做小斑块清理
CLEAN_MIN_AREA_PX   = 300      # A300：删除面积 < 300 px 的斑块
CLEAN_FILL_HOLES_PX = 30       # 只填 <=30 px 的小洞
CLEAN_CONNECTIVITY  = 8        # 8邻接；如需更狠可改 4
# ========================================

def run(cmd: list):
    """打印并执行命令，失败时抛异常；自动去除空参数。"""
    cmd = [str(c) for c in cmd]
    cmd = [c for c in cmd if c.strip() != ""]
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)

# 放在 main.py 顶部 run() 后面
def safe_rm_file(p):
    """安全删除文件：存在则删，不存在就跳过。"""
    from pathlib import Path
    p = Path(p)
    try:
        if p.exists():
            p.unlink()
            print(f"🧹 Removed file: {p}")
    except Exception as e:
        print(f"⚠️ Failed to remove {p}: {e}")

    
def main():
    in_dir   = INPUT_DIR.resolve()
    code_dir = CODE_DIR.resolve()
    weights  = WEIGHTS.resolve()
    out_root = OUT_ROOT.resolve()

    if not in_dir.exists():
        raise FileNotFoundError(f"输入目录不存在：{in_dir}")
    if not weights.exists():
        raise FileNotFoundError(f"权重不存在：{weights}")
    if not code_dir.exists():
        raise FileNotFoundError(f"代码目录不存在：{code_dir}")

    tif_files = sorted(in_dir.glob("*.tif"))
    if not tif_files:
        raise FileNotFoundError(f"在 {in_dir} 里没有找到 .tif 文件！")

    for in_tif in tif_files:
        scene_name = in_tif.stem                      # 原文件名（不含后缀）
        scene_dir  = out_root / scene_name
        tiles_dir  = scene_dir / scene_name / "tiles" # 0号脚本将创建
        preds_dir  = scene_dir / "preds"
        prob_tif   = scene_dir / f"{scene_name}_prob_merged.tif"

        # 中间产物（原 060 命名，作为小斑块清理的输入）
        raw_tif    = scene_dir / f"{scene_name}_road_{TAGVAL:03d}.tif"
        # 交付文件（按你的要求）
        deliver_raster = scene_dir / f"{scene_name}_road.tif"
        deliver_lines  = scene_dir / f"{scene_name}_road.shp"

        scene_dir.mkdir(parents=True, exist_ok=True)

        # 1) 预处理（切块 + 直方图匹配）
        run([
            sys.executable, code_dir / "0_auto_tile_convert_match.py",
            "--in_path", in_tif,
            "--out_dir", scene_dir,
            "--band_order", BAND_ORDER,
            "--p_low", P_LOW, "--p_high", P_HIGH,
            "--tile_size", TILE_SIZE, "--stride", STRIDE
        ])

        # 2) 推理：保存 bin + prob
        run([
            sys.executable, code_dir / "1_predict_tiles_overlap_fused.py",
            "--model", MODEL,
            "--model-path", weights,
            "--input-dir", tiles_dir,
            "--output-dir", preds_dir,
            "--tile-size", PRED_TILE,
            "--overlap", PRED_OVER,
            "--tta-scales", TTA_SCALES,
            "--thr-mode", THR_MODE,
            "--target-ratio", TARGET_RATIO,
            "--morph-close", MORPH_CLOSE,
            "--edge-trim", EDGE_TRIM,
            "--save-binary", "--save-prob"
        ])

        # 3) （可选）拼接概率整图
        if SAVE_PROB_MERGED:
            run([
                sys.executable, code_dir / "2_stitch_probs_to_geotiff.py",
                "--tile-dir", tiles_dir,
                "--pred-dir", preds_dir,
                "--out-tif", prob_tif,
                "--ref-tif", in_tif
            ])

        # 4) 拼接最终道路 TIF：使用 src-tif（input 原图）做 footprint 掩膜（输出到 raw_tif）
        cmd3 = [
            sys.executable, code_dir / "3_stitch_masks_to_geotiff.py",
            "--tile-dir", tiles_dir,
            "--pred-dir", preds_dir,
            "--out-tif",  raw_tif,             # 中间名：_road_060.tif
            "--src-tif",  in_tif,              # 用原图 footprint
            "--tagval",   TAGVAL,
            "--perband-black-thr", "3",        # 兜底清理四角黑填充
            "--erode",    ERODE_PIX
        ]
        if SRC_NODATA is not None:
            cmd3 += ["--src-nodata", SRC_NODATA]
        if RGB and str(RGB).strip():
            cmd3 += ["--rgb", RGB]
        if AUTO_CLEAN:
            cmd3 += ["--clean"]
        run(cmd3)

        # 5) 小斑块清理（A300）→ 交付名：原文件名_road.tif
        if RUN_CLEAN_SMALL:
            cmd4 = [
                sys.executable, code_dir / "4_remove_small_patches.py",
                "--in-tif",  raw_tif,
                "--out-tif", deliver_raster,     # 交付名
                "--any-positive-as-road",
                "--tagval",  TAGVAL,
                "--min-area-px", CLEAN_MIN_AREA_PX,
                "--fill-holes-px", CLEAN_FILL_HOLES_PX,
                "--connectivity", CLEAN_CONNECTIVITY,
                "--skip-footprint"               # 不再重复 footprint 裁剪
            ]
            if RGB and str(RGB).strip():
                cmd4 += ["--set-colormap", RGB]
            run(cmd4)
        else:
            # 不做清理则复制 raw_tif 为交付名
            if raw_tif.resolve() != deliver_raster.resolve():
                shutil.copyfile(raw_tif, deliver_raster)

        # 6) 栅格 → 线状 Shapefile（字段=0600），交付名：原文件名_road.shp
        run([
            sys.executable, code_dir / "5_raster_to_shp.py",
            "--in-tif",  deliver_raster,
            "--out-shp", deliver_lines,
            "--tagval",  TAGVAL,
            "--mode",    "lines",
            "--min-length-m", "5",      # 可按需改 8/10
            "--simplify",     "0.0",    # 需要光滑可设 0.2
            "--attr-name",    "code",   # 字段名
            "--attr-value",   "0600"    # 保留前导零的字符串
        ])
        
        # 7) 删除中间 _road_060.tif
        if raw_tif != deliver_raster:
            safe_rm_file(raw_tif)

        print(f"\n✅ {scene_name} 全流程完成！交付文件：\n"
              f"   {deliver_raster}\n"
              f"   {deliver_lines}\n")

    print("🎉 全部影像处理完成！")

if __name__ == "__main__":
    main()
