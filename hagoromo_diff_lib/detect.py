"""顔検出と衣装セグメンテーション。

顔検出:
  - anime   : deepghs/anime_face_detection の YOLOv8 ONNX（onnxruntime で動く。Forge Neo に同梱）
  - yolo    : ADetailer と同じ face_yolov8n.pt（ultralytics が必要）
  - cascade : nagadomi/lbpcascade_animeface（OpenCV 4.x が必要）
  - auto    : anime → yolo → cascade の順に試す
衣装:
  - segformer  : mattmdjaga/segformer_b2_clothes（transformers が必要）
  - silhouette : シルエットのうち顔より下を服とみなす簡易モード
"""

from __future__ import annotations

import os
import urllib.request

import numpy as np
from PIL import Image

from . import masks

ANIME_ONNX_URL = "https://huggingface.co/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_s/model.onnx"
ANIME_ONNX_THRESHOLD = 0.307  # モデルカードの推奨しきい値
YOLO_URL = "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8n.pt"
CASCADE_URL = "https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/lbpcascade_animeface.xml"
SEGFORMER_REPO = "mattmdjaga/segformer_b2_clothes"

FACE_METHODS = ("auto", "anime", "yolo", "cascade")
CLOTHES_METHODS = ("segformer", "silhouette")

# segformer_b2_clothes のラベル
CLOTHES_LABELS = {
    "hat": 1, "hair": 2, "sunglasses": 3, "upper-clothes": 4, "skirt": 5, "pants": 6,
    "dress": 7, "belt": 8, "left-shoe": 9, "right-shoe": 10, "face": 11,
    "left-leg": 12, "right-leg": 13, "left-arm": 14, "right-arm": 15, "bag": 16, "scarf": 17,
}
DEFAULT_CLOTHES_LABELS = ["upper-clothes", "skirt", "pants", "dress", "belt", "scarf"]

_cache = {}


class DetectionError(RuntimeError):
    pass


def _download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    return path


def _yolo_model_path(models_dir):
    # ADetailer を入れていればそのモデルを流用する
    adetailer = os.path.join(os.path.dirname(models_dir), "adetailer", "face_yolov8n.pt")
    if os.path.exists(adetailer):
        return adetailer
    return _download(YOLO_URL, os.path.join(models_dir, "face_yolov8n.pt"))


def _nms(boxes, scores, iou_thr=0.5):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx0 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx1 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        iou = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-6)
        order = order[1:][iou < iou_thr]
    return keep


def detect_faces_anime(rgb: Image.Image, models_dir: str, conf=ANIME_ONNX_THRESHOLD, size=640):
    try:
        import onnxruntime as ort
    except Exception as e:
        raise DetectionError("onnxruntime がインストールされていません") from e
    key = ("anime", models_dir)
    if key not in _cache:
        path = _download(ANIME_ONNX_URL, os.path.join(models_dir, "anime_face_detect_v1.4_s.onnx"))
        _cache[key] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    sess = _cache[key]

    # レターボックスで 640x640 に収める
    img = rgb.convert("RGB")
    W, H = img.size
    scale = size / max(W, H)
    nw, nh = max(1, round(W * scale)), max(1, round(H * scale))
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0

    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]  # (4+classes, N)
    if out.shape[0] > out.shape[1]:
        out = out.T
    cx, cy, w, h = out[:4]
    scores = out[4:].max(axis=0)
    sel = scores >= conf
    if not sel.any():
        return []
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)[sel]
    scores = scores[sel]
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / scale
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
    res = []
    for i in _nms(boxes, scores):
        x0, y0, x1, y1 = (int(round(v)) for v in boxes[i])
        res.append((x0, y0, x1, y1, float(scores[i])))
    return res


def detect_faces_yolo(rgb: Image.Image, models_dir: str, conf=0.3):
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise DetectionError("ultralytics がインストールされていません") from e
    key = ("yolo", models_dir)
    if key not in _cache:
        _cache[key] = YOLO(_yolo_model_path(models_dir))
    res = _cache[key](rgb.convert("RGB"), conf=conf, verbose=False, device="cpu")[0]
    out = []
    for box, score in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        out.append((x0, y0, x1, y1, float(score)))
    return out


def detect_faces_cascade(rgb: Image.Image, models_dir: str):
    try:
        import cv2
    except Exception as e:
        raise DetectionError("OpenCV (cv2) が見つかりません") from e
    if not hasattr(cv2, "CascadeClassifier"):
        raise DetectionError(f"OpenCV {cv2.__version__} には CascadeClassifier がありません（OpenCV 5 以降）。yolo を使ってください")
    key = ("cascade", models_dir)
    if key not in _cache:
        path = _download(CASCADE_URL, os.path.join(models_dir, "lbpcascade_animeface.xml"))
        clf = cv2.CascadeClassifier(path)
        if clf.empty():
            raise DetectionError("lbpcascade_animeface.xml を読み込めませんでした")
        _cache[key] = clf
    gray = cv2.equalizeHist(cv2.cvtColor(np.asarray(rgb.convert("RGB")), cv2.COLOR_RGB2GRAY))
    min_side = max(24, min(gray.shape) // 20)
    faces = _cache[key].detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(min_side, min_side))
    return [(int(x), int(y), int(x + w), int(y + h), 1.0) for (x, y, w, h) in faces]


def detect_face(rgb: Image.Image, method: str, models_dir: str, log=print):
    """一番大きい顔の (x0, y0, x1, y1) を返す。見つからなければ None。"""
    funcs = {"anime": detect_faces_anime, "yolo": detect_faces_yolo, "cascade": detect_faces_cascade}
    order = [method] if method in funcs else ["anime", "yolo", "cascade"]
    errors = []
    for m in order:
        try:
            faces = funcs[m](rgb, models_dir)
        except Exception as e:
            errors.append(f"{m}: {e}")
            continue
        if faces:
            x0, y0, x1, y1, _ = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
            log(f"顔を検出しました ({m}): {(x0, y0, x1, y1)}")
            return (x0, y0, x1, y1)
        errors.append(f"{m}: 顔が見つかりませんでした")
    for e in errors:
        log(e)
    return None


def segment_clothes(rgb: Image.Image, labels, models_dir: str) -> Image.Image:
    return labels_mask(segmentation(rgb, models_dir), labels)


def labels_mask(seg: np.ndarray, labels) -> Image.Image:
    ids = [CLOTHES_LABELS[l] for l in labels if l in CLOTHES_LABELS]
    return masks.from_bool(np.isin(seg, ids))


def segmentation(rgb: Image.Image, models_dir: str) -> np.ndarray:
    """segformer_b2_clothes のラベルマップ（H, W）。同じ画像なら結果を使い回す。"""
    img = rgb.convert("RGB")
    sig = (img.size, img.tobytes()[::4099])
    hit = _cache.get(("seg_result", models_dir))
    if hit is not None and hit[0] == sig:
        return hit[1]
    seg = _run_segformer(img, models_dir)
    _cache[("seg_result", models_dir)] = (sig, seg)
    return seg


def _run_segformer(img: Image.Image, models_dir: str) -> np.ndarray:
    try:
        import torch
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
    except Exception as e:
        raise DetectionError("transformers / torch が見つかりません") from e
    key = ("segformer", models_dir)
    if key not in _cache:
        cache_dir = os.path.join(models_dir, "hf")
        proc = SegformerImageProcessor.from_pretrained(SEGFORMER_REPO, cache_dir=cache_dir)
        model = AutoModelForSemanticSegmentation.from_pretrained(SEGFORMER_REPO, cache_dir=cache_dir).eval()
        _cache[key] = (proc, model)
    proc, model = _cache[key]
    with torch.no_grad():
        logits = model(**proc(images=img, return_tensors="pt")).logits
        up = torch.nn.functional.interpolate(logits, size=(img.height, img.width), mode="bilinear", align_corners=False)
        return up.argmax(dim=1)[0].cpu().numpy()


def silhouette_clothes(rgba: Image.Image, face_box, below_ratio=0.1) -> Image.Image:
    """シルエットのうち、顔の下端から少し下より下の部分を服とみなす。"""
    sil = masks.to_bool(masks.silhouette(rgba))
    if face_box is not None:
        x0, y0, x1, y1 = face_box
        cut = int(y1 + (y1 - y0) * below_ratio)
        sil[: max(0, cut), :] = False
    return masks.from_bool(sil)
