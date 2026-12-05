#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import numpy as np
import torch
from torchvision import transforms
from PIL import Image, ImageFile
from skimage.filters import threshold_otsu

ImageFile.LOAD_TRUNCATED_IMAGES = True

# 让 Python 能找到 src/
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

# 模型
from src.models import UNet, SegNet, NestedUNet

# ============== 工具 ==============

def auto_threshold(prob_map, mode="otsu", fixed_thr=0.5,
                   target_ratio=0.2, min_thr=0.1, max_thr=0.9):
    if mode == "otsu":
        thr = threshold_otsu(prob_map)
    elif mode == "ratio":
        flat = prob_map.flatten()
        k = int(len(flat) * target_ratio)
        thr = np.sort(flat)[-k] if k > 0 else fixed_thr
    else:
        thr = fixed_thr
    return float(np.clip(thr, min_thr, max_thr))

def hann2d(h, w):
    wy = np.hanning(h)
    wx = np.hanning(w)
    w2d = np.outer(wy, wx).astype(np.float32)
    w2d /= (w2d.max() + 1e-8)
    w2d[w2d < 1e-3] = 1e-3
    return w2d

def pad_black(t, tile_size):
    """右/下黑色补齐到 tile_size（t: [1,C,H,W]）"""
    _, _, H, W = t.shape
    pad_w = tile_size - W
    pad_h = tile_size - H
    if pad_w > 0 or pad_h > 0:
        t = torch.nn.functional.pad(t, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
    return t, H, W

def forward_one(model, x):
    with torch.no_grad():
        y = torch.sigmoid(model(x)).squeeze().detach().cpu().numpy()
    return y  # (H,W)

def parse_scales(scales_str):
    if not scales_str:
        return [1.0]
    return [float(s) for s in scales_str.split(",")]

# ============== 推理（重叠滑窗 + Hann 融合 + 可选TTA） ==============

def predict_large_image_overlap(img: Image.Image, model, device, args):
    tile = args.tile_size
    overlap = int(args.overlap)
    step = max(1, tile - overlap)

    w, h = img.size
    prob_full = np.zeros((h, w), dtype=np.float32)
    weight_full = np.zeros((h, w), dtype=np.float32)
    weight_tile_full = hann2d(tile, tile)

    to_tensor = transforms.ToTensor()
    tta_scales = parse_scales(args.tta_scales)

    for top in range(0, h, step):
        for left in range(0, w, step):
            right = min(left + tile, w)
            bottom = min(top + tile, h)
            crop = img.crop((left, top, right, bottom))
            Hc, Wc = crop.size[1], crop.size[0]

            # TTA：对每个 scale 做一次推理
            prob_acc = np.zeros((Hc, Wc), dtype=np.float32)
            for s in tta_scales:
                if s == 1.0:
                    crop_s = crop
                else:
                    new_w = max(1, int(Wc * s))
                    new_h = max(1, int(Hc * s))
                    crop_s = crop.resize((new_w, new_h), Image.BILINEAR)

                x = to_tensor(crop_s).unsqueeze(0).to(device)
                x, Hs, Ws = pad_black(x, tile)
                prob_s = forward_one(model, x)  # (tile,tile)
                prob_s = prob_s[:crop_s.size[1], :crop_s.size[0]]

                # 如果做了缩放，缩回原窗口大小
                if s != 1.0:
                    prob_s = Image.fromarray((prob_s * 255).astype(np.uint8)).resize((Wc, Hc), Image.BILINEAR)
                    prob_s = np.array(prob_s, dtype=np.float32) / 255.0

                prob_acc += prob_s

            prob_acc /= len(tta_scales)

            wtile = weight_tile_full[:Hc, :Wc]
            prob_full[top:top+Hc, left:left+Wc] += prob_acc * wtile
            weight_full[top:top+Hc, left:left+Wc] += wtile

    prob_full /= np.maximum(weight_full, 1e-6)

    thr = auto_threshold(prob_full, args.thr_mode, args.threshold,
                         args.target_ratio, args.min_thr, args.max_thr)
    bin_mask = (prob_full > thr).astype(np.uint8)

    # ✅ 新增：边缘清零，抑制重叠拼接的边框伪影
    if args.edge_trim != 0:
        edge = args.edge_trim if args.edge_trim > 0 else (overlap // 2)
        edge = max(0, int(edge))
        if edge > 0:
            bin_mask[:edge, :] = 0
            bin_mask[-edge:, :] = 0
            bin_mask[:, :edge] = 0
            bin_mask[:, -edge:] = 0

    # 可选形态学 Close
    if args.morph_close > 0:
        import cv2
        k = max(1, int(args.morph_close))
        k = k + 1 if k % 2 == 0 else k  # 奇数核
        kernel = np.ones((k, k), np.uint8)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    return prob_full, bin_mask, thr

# ============== 主函数 ==============

def main(args):
    print("== Predicting (overlap + fusion) ==")
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # 模型
    if args.model == "unet":
        model = UNet()
    elif args.model == "segnet":
        model = SegNet()
    elif args.model == "nested-unet":
        model = NestedUNet()
    else:
        raise ValueError(f"Unknown model {args.model}")
    model.to(device)

    # 权重
    print("Load model:", args.model_path)
    state = torch.load(args.model_path, map_location=device)
    if any(k.startswith("module.") for k in state.keys()):
        from collections import OrderedDict
        new_state = OrderedDict((k.replace("module.", ""), v) for k, v in state.items())
        state = new_state
    model.load_state_dict(state, strict=False)
    model.eval()

    # 读取输入目录
    exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    files = sorted([f for f in os.listdir(args.input_dir) if f.lower().endswith(exts)])
    if not files:
        raise FileNotFoundError(f"No images found in {args.input_dir}")

    for fname in files:
        fpath = os.path.join(args.input_dir, fname)
        img = Image.open(fpath).convert("RGB")

        prob_map, bin_mask, thr = predict_large_image_overlap(img, model, device, args)
        print(f"{fname}: thr={thr:.3f}  (tile={args.tile_size}, overlap={args.overlap}, "
              f"TTA={args.tta_scales or 'off'}, edge_trim={args.edge_trim})")

        base, _ = os.path.splitext(fname)
        # 概率图
        if args.save_prob:
            np.save(os.path.join(args.output_dir, base + "_prob.npy"), prob_map)

        # 二值与叠加
        if args.save_binary:
            bin_img = Image.fromarray((bin_mask * 255).astype(np.uint8))
            bin_img.save(os.path.join(args.output_dir, base + "_bin.png"))

            overlay = np.array(img).astype(np.uint8)
            mask_color = np.zeros_like(overlay)
            mask_color[bin_mask == 1] = [255, 0, 0]
            blended = (0.6 * overlay + 0.4 * mask_color).astype(np.uint8)
            Image.fromarray(blended).save(os.path.join(args.output_dir, base + "_cmp.png"))

    print(f"✅ Done. Results saved to: {args.output_dir}")

# ============== CLI ==============
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Overlap sliding-window inference with Hann fusion, optional TTA & morphology, plus edge trimming."
    )
    parser.add_argument("--model", choices=("unet", "segnet", "nested-unet"), default="unet")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)

    # 滑窗 & 融合
    parser.add_argument("--tile-size", type=int, default=512, help="tile size")
    parser.add_argument("--overlap", type=int, default=128, help="overlap pixels (0 = no overlap)")

    # 阈值
    parser.add_argument("--thr-mode", choices=("fixed", "otsu", "ratio"), default="otsu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--target-ratio", type=float, default=0.2)
    parser.add_argument("--min-thr", type=float, default=0.05)
    parser.add_argument("--max-thr", type=float, default=0.9)

    # 可选：形态学 close（核大小，像素；0=关闭）
    parser.add_argument("--morph-close", type=int, default=0)

    # 可选：TTA 多尺度（如 "0.75,1.0,1.25"；空=关闭）
    parser.add_argument("--tta-scales", type=str, default="")

    # ✅ 新增：边缘清零宽度（像素）
    # -1 表示使用 overlap//2；0 表示关闭；>0 为指定像素
    parser.add_argument("--edge-trim", type=int, default=-1)

    # 保存选项
    parser.add_argument("--save-binary", action="store_true")
    parser.add_argument("--save-prob", action="store_true")

    args = parser.parse_args()
    main(args)
