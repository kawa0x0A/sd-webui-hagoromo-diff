"""アニメ絵の背景を透過する（skytnt/anime-seg の ISNet、Apache-2.0）。

onnxruntime だけで動く（Forge Neo に同梱）。モデルは初回に models/hagoromo_diff に保存される。
"""

from __future__ import annotations

import os
import urllib.request

import numpy as np
from PIL import Image

MODEL_URL = "https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx"
MODEL_FILE = "anime-seg_isnetis.onnx"
INPUT_SIZE = 1024

_session = {}


def _download(path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, path)
    return path


def _get_session(models_dir):
    import onnxruntime as ort

    path = _download(os.path.join(models_dir, MODEL_FILE))
    if path not in _session:
        # GPU は Forge と See-through が使うので、CPU で動かす（1枚数秒）
        _session[path] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return _session[path]


def predict_alpha(image: Image.Image, models_dir: str) -> np.ndarray:
    """人物部分の透明度（0〜1、元の画像サイズ）を推定する。"""
    import cv2

    sess = _get_session(models_dir)
    rgb = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    h0, w0 = rgb.shape[:2]
    s = INPUT_SIZE
    h, w = (s, int(s * w0 / h0)) if h0 > w0 else (int(s * h0 / w0), s)
    ph, pw = s - h, s - w
    inp = np.zeros((s, s, 3), np.float32)
    inp[ph // 2:ph // 2 + h, pw // 2:pw // 2 + w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    inp = inp.transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]  # (1, s, s)
    m = out[0][ph // 2:ph // 2 + h, pw // 2:pw // 2 + w]
    m = cv2.resize(m, (w0, h0), interpolation=cv2.INTER_LINEAR)
    return np.clip(m, 0.0, 1.0)


def remove_background(image: Image.Image, models_dir: str, cutoff: float = 0.02, color_softness: float = 110.0) -> Image.Image:
    """背景を透過した RGBA を返す。輪郭に混ざった背景色も取り除く。

    すでに透過している画像は、そのアルファと推定した透明度の小さいほうを使う。
    """
    rgba = image.convert("RGBA")
    rgb = np.asarray(rgba.convert("RGB")).astype(np.float32)
    a = predict_alpha(rgba, models_dir)
    a[a < cutoff] = 0.0
    src_a = np.asarray(rgba.getchannel("A")).astype(np.float32) / 255.0
    if src_a.min() < 0.98:
        a = np.minimum(a, src_a)
        color = rgb
    else:
        H, W = rgb.shape[:2]
        bg = np.median(np.array([rgb[0, 0], rgb[0, W - 1], rgb[H - 1, 0], rgb[H - 1, W - 1]]), axis=0)
        # モデルが半透明と判定した部分（毛先の隙間など）は、背景色に近いほど透明にする。
        # そのままだと毛の隙間に白いもやが残る。不透明と判定された内側（白い服など）はそのまま
        diff = np.abs(rgb - bg).max(axis=2)
        edge = a < 0.95
        a[edge] = np.minimum(a[edge], np.clip(diff[edge] / color_softness, 0.0, 1.0))
        # 背景色（四隅の中央値）が輪郭に混ざっているので取り除く: C = (P - (1 - a) * B) / a
        aa = a[..., None]
        color = np.where(aa > 0.05, (rgb - (1.0 - aa) * bg) / np.maximum(aa, 0.05), rgb)
    out = np.dstack([color.round().clip(0, 255), (a * 255).round().clip(0, 255)]).astype(np.uint8)
    res = Image.fromarray(out, "RGBA")
    # 生成パラメータ（PNG の parameters）を引き継ぐ
    res.info.update({k: v for k, v in (image.info or {}).items() if isinstance(v, str)})
    return res
