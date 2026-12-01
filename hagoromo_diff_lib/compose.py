"""生成結果を元の立ち絵に合成し、エンジン用のパーツ画像を切り出す。"""

from __future__ import annotations

import numpy as np
from PIL import Image


def flatten(rgba: Image.Image, bg=(255, 255, 255)) -> Image.Image:
    """透過立ち絵を単色背景に乗せて RGB にする（SD はアルファを扱えないため）。"""
    rgba = rgba.convert("RGBA")
    back = Image.new("RGBA", rgba.size, tuple(bg) + (255,))
    return Image.alpha_composite(back, rgba).convert("RGB")


def parse_color(text: str, default=(255, 255, 255)):
    t = (text or "").strip().lstrip("#")
    if len(t) == 6:
        try:
            return tuple(int(t[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            pass
    return default


def blend(original: Image.Image, generated: Image.Image, soft: Image.Image, new_alpha: Image.Image | None = None):
    """元画像と生成結果をソフトマスクで合成する。

    戻り値: (full, part, bbox)
      full : 元と同じサイズの差分画像（RGBA）
      part : bbox で切り出した差分パーツ（RGBA）。full と同じ位置で base に重ねると
             full と同じ見た目になる
      bbox : (x, y, w, h)。変更がなければ None
    """
    orig = np.asarray(original.convert("RGBA")).astype(np.float32)
    gen = np.asarray(generated.convert("RGB").resize(original.size)).astype(np.float32)
    m = np.asarray(soft.convert("L")).astype(np.float32)[..., None] / 255.0

    rgb = gen * m + orig[..., :3] * (1.0 - m)
    alpha = orig[..., 3:4] if new_alpha is None else np.asarray(new_alpha.convert("L")).astype(np.float32)[..., None]
    full = np.concatenate([rgb, alpha], axis=2).round().clip(0, 255).astype(np.uint8)
    full_img = Image.fromarray(full, "RGBA")

    box = soft.getbbox()
    if box is None:
        return full_img, None, None
    part_alpha = (m * alpha).round().clip(0, 255).astype(np.uint8)
    part = np.concatenate([gen.round().clip(0, 255).astype(np.uint8), part_alpha], axis=2)
    part_img = Image.fromarray(part, "RGBA").crop(box)
    x0, y0, x1, y1 = box
    return full_img, part_img, (x0, y0, x1 - x0, y1 - y0)


def paste_part(base: Image.Image, part: Image.Image, bbox) -> Image.Image:
    """エンジンと同じ手順（base の上にパーツをアルファ合成）で重ねる。"""
    out = base.convert("RGBA").copy()
    x, y, w, h = bbox
    region = out.crop((x, y, x + w, y + h))
    out.paste(Image.alpha_composite(region, part), (x, y))
    return out
