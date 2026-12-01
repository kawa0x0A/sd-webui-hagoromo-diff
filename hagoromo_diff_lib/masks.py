"""マスク生成ユーティリティ。マスクはすべて PIL の "L" 画像（白=描き直す範囲）。"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import cv2
except Exception:  # cv2 が無い環境でも動くようにする
    cv2 = None

# 顔の検出枠に対する各部位の相対位置 (x0, y0, x1, y1)
REGION_FRACTIONS = {
    "face": (0.0, 0.0, 1.0, 1.0),
    "eyes": (0.05, 0.15, 0.95, 0.62),
    "mouth": (0.22, 0.58, 0.78, 0.95),
}
REGIONS = tuple(REGION_FRACTIONS)


def empty(size) -> Image.Image:
    return Image.new("L", size, 0)


def to_bool(mask: Image.Image) -> np.ndarray:
    return np.asarray(mask.convert("L")) > 127


def from_bool(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8) * 255, "L")


def is_empty(mask: Image.Image) -> bool:
    return mask.getbbox() is None


def region_box(face_box, region, size, scale_x=1.0, expand_top=0.0, expand_bottom=0.0):
    """顔の検出枠から、部位（face/eyes/mouth）の矩形を求める。

    expand_top / expand_bottom は顔の高さに対する割合で上下に広げる量。
    """
    x0, y0, x1, y1 = face_box
    w, h = x1 - x0, y1 - y0
    fx0, fy0, fx1, fy1 = REGION_FRACTIONS.get(region, REGION_FRACTIONS["face"])
    rx0, rx1 = x0 + w * fx0, x0 + w * fx1
    ry0, ry1 = y0 + h * fy0, y0 + h * fy1
    cx, half = (rx0 + rx1) / 2, (rx1 - rx0) / 2 * scale_x
    rx0, rx1 = cx - half, cx + half
    ry0 -= h * expand_top
    ry1 += h * expand_bottom
    W, H = size
    return (
        int(max(0, round(rx0))),
        int(max(0, round(ry0))),
        int(min(W, round(rx1))),
        int(min(H, round(ry1))),
    )


def shape_mask(size, box, shape="ellipse") -> Image.Image:
    m = empty(size)
    if box[2] <= box[0] or box[3] <= box[1]:
        return m
    draw = ImageDraw.Draw(m)
    if shape == "rect":
        draw.rectangle(box, fill=255)
    else:
        draw.ellipse(box, fill=255)
    return m


def dilate(mask: Image.Image, px: int) -> Image.Image:
    px = int(px)
    if px == 0:
        return mask
    if px < 0:
        return erode(mask, -px)
    if cv2 is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        return Image.fromarray(cv2.dilate(np.asarray(mask.convert("L")), k), "L")
    return mask.filter(ImageFilter.MaxFilter(2 * px + 1))


def erode(mask: Image.Image, px: int) -> Image.Image:
    px = int(px)
    if px <= 0:
        return mask
    if cv2 is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        return Image.fromarray(cv2.erode(np.asarray(mask.convert("L")), k), "L")
    return mask.filter(ImageFilter.MinFilter(2 * px + 1))


def feather(hard: Image.Image, px: int) -> Image.Image:
    """hard マスクの内側だけでぼかしたソフトマスクを作る（hard の外へははみ出さない）。

    外側にはみ出さないので、ソフトマスクの外は元画像と完全に一致する。
    """
    px = int(px)
    if px <= 0:
        return hard.convert("L")
    soft = erode(hard, px).filter(ImageFilter.GaussianBlur(px / 2))
    a = np.minimum(np.asarray(soft), np.asarray(hard.convert("L")))
    return Image.fromarray(a.astype(np.uint8), "L")


def union(masks, size) -> Image.Image:
    acc = np.zeros((size[1], size[0]), dtype=bool)
    for m in masks:
        if m is not None:
            acc |= to_bool(m)
    return from_bool(acc)


def subtract(a: Image.Image, b: Image.Image) -> Image.Image:
    return from_bool(to_bool(a) & ~to_bool(b))


def intersect(a: Image.Image, b: Image.Image) -> Image.Image:
    return from_bool(to_bool(a) & to_bool(b))


def has_transparency(rgba: Image.Image) -> bool:
    if rgba.mode != "RGBA":
        return False
    lo, _ = rgba.getchannel("A").getextrema()
    return lo < 250


def silhouette(rgba: Image.Image, tolerance: int = 24) -> Image.Image:
    """キャラクターのシルエット（人物部分）のマスク。

    透過PNGならアルファから、そうでなければ四隅から背景を塗りつぶして推定する。
    """
    if has_transparency(rgba):
        return from_bool(np.asarray(rgba.getchannel("A")) > 16)
    rgb = np.ascontiguousarray(np.asarray(rgba.convert("RGB")))
    H, W = rgb.shape[:2]
    if cv2 is None:
        # 簡易版: 左上の色との差で判定
        ref = rgb[0, 0].astype(int)
        diff = np.abs(rgb.astype(int) - ref).max(axis=2)
        return from_bool(diff > tolerance)
    bg = np.zeros((H, W), dtype=bool)
    for (x, y) in ((0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)):
        if bg[y, x]:
            continue
        ff = np.zeros((H + 2, W + 2), np.uint8)
        work = rgb.copy()
        t = (tolerance,) * 3
        # FIXED_RANGE: 隣の画素ではなく背景の色（四隅）との差で判定する。
        # 隣との差で塗り広げると、なだらかなグラデーションをたどって耳の中などに入り込む
        cv2.floodFill(work, ff, (x, y), (0, 0, 0), t, t, cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8) | 4)
        bg |= ff[1:-1, 1:-1] > 0
    return from_bool(~bg)


def load_manual(img, size) -> Image.Image | None:
    """アップロードされた手動マスク（白=変更範囲）を読み込む。"""
    if img is None:
        return None
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    if img.mode == "RGBA":
        # 透明背景に白で塗ったマスクにも対応する
        a = np.asarray(img.getchannel("A"))
        lum = np.asarray(img.convert("L"))
        arr = (lum > 127) & (a > 127) if a.min() < 250 else lum > 127
    else:
        arr = np.asarray(img.convert("L")) > 127
    m = from_bool(arr)
    if m.size != tuple(size):
        m = m.resize(size, Image.NEAREST)
    return None if is_empty(m) else m


def overlay_preview(rgb: Image.Image, layers) -> Image.Image:
    """プレビュー用に、マスクを色付きで重ねた画像を作る。layers: [(mask, (r,g,b))]"""
    base = rgb.convert("RGB").copy()
    for mask, color in layers:
        if mask is None:
            continue
        tint = Image.new("RGB", base.size, color)
        alpha = Image.fromarray((np.asarray(mask.convert("L")) * 0.45).astype(np.uint8), "L")
        base = Image.composite(tint, base, alpha)
    return base
