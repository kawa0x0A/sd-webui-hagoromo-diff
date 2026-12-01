"""See-through（shitagaki-lab/see-through）のレイヤー分解結果を読み込む。

See-through の出力:
    <save_dir>/<name>.psd.json   各パーツの奥行き（depth_median）と範囲
    <save_dir>/<name>/<tag>.png  パーツごとの透過PNG（正方形 frame_size に余白付きで縮小された座標）

使い方:
    前髪（front hair）より下のレイヤーを合成した「前髪なしの立ち絵」に表情差分を作り、
    最後に前髪レイヤーを重ねる。これで前髪は全表情で完全に同じになる。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import masks

OVER_TAGS = ("front hair",)
# 土台に合成しないレイヤー。See-through の鼻レイヤーは、小さな鼻のハイライトが大きな白い塊として
# 描かれることが多く、表情差分にそのまま残ってしまう（形はマスク作りにだけ使う）
SKIP_UNDER_TAGS = ("nose",)
EYE_TAGS = ("eyebrow", "eyelash", "eyewhite", "irides")

# SegFormer のラベル名 → See-through のタグ
CLOTHES_TAG_MAP = {
    "upper-clothes": ["topwear"],
    "dress": ["topwear", "bottomwear"],
    "skirt": ["bottomwear"],
    "pants": ["bottomwear"],
    "belt": ["bottomwear"],
    "scarf": ["neckwear"],
    "hat": ["headwear"],
    "left-shoe": ["footwear"],
    "right-shoe": ["footwear"],
    "bag": ["objects"],
}

# 前髪をなくした絵で、モデルがおでこに髪を描き足さないようにするネガティブプロンプト
DEFAULT_NEGATIVE = "bangs, hair on forehead, hair over eyes, hands"


class SeeThroughError(RuntimeError):
    pass


@dataclass
class Layers:
    under: Image.Image                 # 前髪より下を合成した RGBA（元画像の座標）
    over: Image.Image                  # 前髪など上に重ねるレイヤーの合成 RGBA
    alphas: dict = field(default_factory=dict)   # tag -> L（レイヤーのアルファ）
    visible: dict = field(default_factory=dict)  # tag -> L（under の中で見えている部分）
    order: list = field(default_factory=list)    # 奥から手前の順
    source: str = ""

    def layered(self) -> Image.Image:
        return Image.alpha_composite(self.under, self.over)

    def bbox(self, tag):
        m = self.alphas.get(tag)
        return None if m is None else m.getbbox()


def _resolve(path: str):
    """フォルダ / .psd / .psd.json のどれを渡されても (json, レイヤーのフォルダ) を返す。"""
    p = os.path.normpath(path.strip().strip('"'))
    if p.lower().endswith(".psd.json"):
        js, d = p, p[: -len(".psd.json")]
    elif p.lower().endswith(".psd"):
        js, d = p + ".json", p[: -len(".psd")]
    else:
        d = p.rstrip("\\/")
        js = d + ".psd.json"
        if not os.path.exists(js):
            # 出力フォルダ（save_dir）を渡された場合: 中の *.psd.json が1つならそれを使う
            cands = [f for f in os.listdir(d) if f.lower().endswith(".psd.json")] if os.path.isdir(d) else []
            if len(cands) == 1:
                js = os.path.join(d, cands[0])
                d = js[: -len(".psd.json")]
    if not os.path.exists(js):
        raise SeeThroughError(f"See-through の結果（.psd.json）が見つかりません: {path}")
    if not os.path.isdir(d):
        raise SeeThroughError(f"レイヤー画像のフォルダが見つかりません: {d}")
    return js, d


def _to_original(img: Image.Image, frame: int, size) -> Image.Image:
    """See-through の正方形フレームの画像を、元画像の座標に戻す。"""
    W, H = size
    side = max(W, H)
    px, py = (side - W) // 2, (side - H) // 2
    if img.size != (side, side):
        img = img.resize((side, side), Image.LANCZOS)
    return img.crop((px, py, px + W, py + H))


def check_same_image(path: str, image: Image.Image) -> float:
    """See-through に入力した画像（src_img.png）と立ち絵が同じかを確かめる。差の平均（0〜255）を返す。"""
    js, d = _resolve(path)
    src = os.path.join(d, "src_img.png")
    if not os.path.exists(src):
        return 0.0
    with open(js, encoding="utf-8") as f:
        frame = int((json.load(f).get("frame_size") or [1280])[0])
    a = np.asarray(_to_original(Image.open(src).convert("RGBA"), frame, image.size)).astype(np.float32)
    b = np.asarray(image.convert("RGBA")).astype(np.float32)
    both = (a[..., 3] > 200) & (b[..., 3] > 200)
    if both.sum() < 100:
        return 255.0
    return float(np.abs(a[..., :3] - b[..., :3])[both].mean())


def load(path: str, size) -> Layers:
    js, d = _resolve(path)
    with open(js, encoding="utf-8") as f:
        meta = json.load(f)
    frame = int((meta.get("frame_size") or [1280])[0])
    parts = meta.get("parts") or {}
    if not parts:
        raise SeeThroughError("See-through の結果にパーツがありません")

    order = sorted(parts, key=lambda t: -float(parts[t].get("depth_median", 0.5)))
    L = Layers(under=Image.new("RGBA", size, (0, 0, 0, 0)), over=Image.new("RGBA", size, (0, 0, 0, 0)), source=js)
    imgs = {}
    for tag in order:
        fp = os.path.join(d, f"{tag}.png")
        if not os.path.exists(fp):
            continue
        im = _to_original(Image.open(fp).convert("RGBA"), frame, size)
        if im.getchannel("A").getbbox() is None:
            continue
        imgs[tag] = im
        L.order.append(tag)
        L.alphas[tag] = Image.fromarray(((np.asarray(im.getchannel("A")) > 127) * 255).astype(np.uint8), "L")

    if not any(t in imgs for t in OVER_TAGS):
        raise SeeThroughError("前髪（front hair）のレイヤーがありません")
    for tag in L.order:
        if tag in OVER_TAGS:
            L.over = Image.alpha_composite(L.over, imgs[tag])
        elif tag not in SKIP_UNDER_TAGS:
            L.under = Image.alpha_composite(L.under, imgs[tag])

    # under の中で実際に見えている部分（手前のレイヤーに隠れていない部分）
    unders = [t for t in L.order if t not in OVER_TAGS and t not in SKIP_UNDER_TAGS]
    covered = np.zeros((size[1], size[0]), dtype=bool)
    for tag in reversed(unders):
        a = masks.to_bool(L.alphas[tag])
        L.visible[tag] = masks.from_bool(a & ~covered)
        covered |= a
    return L


def _scale(L: Layers):
    box = L.bbox("face")
    if box is None:
        raise SeeThroughError("顔（face）のレイヤーがありません")
    return box, box[2] - box[0], box[3] - box[1]


def expression_masks(L: Layers, size, regions, scale_x=1.0, expand_top=0.0, expand_bottom=0.0):
    """パーツの形から、表情用のマスク（face / eyes / mouth）を作る。"""
    import cv2

    face_box, fw, fh = _scale(L)
    skin = L.alphas["face"]
    k = lambda r: max(1, int(round(fw * r)))

    eye_parts = [L.alphas[t] for t in EYE_TAGS if t in L.alphas]
    eyes = None
    if eye_parts:
        raw = masks.union(eye_parts, size)
        # 両目と眉をまとめて覆う楕円にする。パーツの形ぴったりだと、まぶたを描き直す余地がなく
        # 目を閉じる差分が崩れた（Anima で確認）
        ex0, ey0, ex1, ey1 = raw.getbbox()
        ew, eh = ex1 - ex0, ey1 - ey0
        cx = (ex0 + ex1) / 2
        half = ew / 2 * 1.08 * scale_x
        box = (int(cx - half), int(ey0 - eh * 0.3 - fh * expand_top * 0.3), int(cx + half), int(ey1 + eh * 0.45))
        eyes = masks.shape_mask(size, box, "ellipse")
        # 目尻側で顔の外（髪）にはみ出さないよう、肌の範囲の内側に収める
        eyes = masks.union([masks.intersect(eyes, masks.dilate(skin, k(0.01))), raw], size)

    mouth = None
    mb = L.bbox("mouth")
    if mb is not None:
        cx, cy = (mb[0] + mb[2]) / 2, (mb[1] + mb[3]) / 2
        w = max((mb[2] - mb[0]) * 2.4, fw * 0.36) * scale_x
        h = fw * 0.24
        top, bottom = cy - h * 0.4 - fh * expand_top * 0.3, cy + h * 0.6 + fh * expand_bottom * 0.3
        mouth = masks.shape_mask(size, (int(cx - w / 2), int(top), int(cx + w / 2), int(bottom)), "ellipse")

    out = {}
    for region in regions:
        if region == "eyes" and eyes is not None:
            out["eyes"] = eyes
        elif region == "mouth" and mouth is not None:
            out["mouth"] = mouth
        elif region == "face":
            parts = [m for m in (eyes, mouth) if m is not None]
            nose = L.alphas.get("nose")
            if nose is not None:
                parts.append(masks.dilate(nose, k(0.03)))
            if not parts:
                continue
            u = np.asarray(masks.union(parts, size))
            pts = cv2.findNonZero(u)
            hull = np.zeros_like(u)
            cv2.fillConvexPoly(hull, cv2.convexHull(pts), 255)
            # 頬（照れの赤みなど）も描けるよう、目と口を囲む範囲を少し広げる
            hull_img = masks.dilate(Image.fromarray(hull, "L"), k(0.06 * scale_x))
            inner = masks.erode(skin, k(0.05))  # 輪郭とあごの線は描き直さない
            if mouth is not None:
                # 口より下（あごの近く）は描き直さない。手などが描き足されるのを防ぐ
                bottom = mouth.getbbox()[3] + k(0.02) + int(fh * expand_bottom)
                inner = masks.intersect(inner, masks.shape_mask(size, (0, 0, size[0], bottom), "rect"))
            face = masks.union([masks.intersect(hull_img, inner)] + parts, size)
            if expand_top > 0 or expand_bottom > 0:
                face = masks.union([face, masks.intersect(skin, masks.shape_mask(
                    size, (face_box[0], int(face_box[1] - fh * expand_top), face_box[2], int(face_box[3] + fh * expand_bottom)), "rect"))], size)
            out["face"] = face
    return face_box, out


def coverage(L: Layers, size) -> Image.Image:
    """See-through のどれかのレイヤーに含まれている範囲。"""
    return masks.union(list(L.alphas.values()), size)


def restore_layer(original: Image.Image, changed: Image.Image, radius: int = 12, covered: Image.Image | None = None,
                  tolerance: int = 24) -> Image.Image:
    """描き直す範囲（changed）の外側を、元の立ち絵のピクセルで覆う「復元レイヤー」を作る。

    See-through のパーツにない部分（ウマ耳などの動物の耳、髪飾り、三つ編み など）は分解で
    消えてしまうため、表情・衣装で変わらない場所は元の絵をそのまま一番上に重ねる。
    changed の内側は透明、外側へ radius px かけて不透明になる。
    """
    from PIL import ImageFilter

    original = original.convert("RGBA")
    zone = masks.dilate(changed, max(2, radius // 3))
    ramp = masks.dilate(zone, radius).filter(ImageFilter.GaussianBlur(radius / 2))
    ramp = np.maximum(np.asarray(ramp), np.asarray(zone)).astype(np.float32) / 255.0
    out = original.copy()
    if masks.has_transparency(original):
        fg = np.asarray(original.getchannel("A")).astype(np.float32) / 255.0
    else:
        fg, color = matte_from_background(original, covered, tolerance)
        out = Image.fromarray(np.dstack([color, np.full(color.shape[:2], 255, np.uint8)]), "RGBA")
    alpha = ((1.0 - ramp) * fg * 255).round().clip(0, 255).astype(np.uint8)
    out.putalpha(Image.fromarray(alpha, "L"))
    return out


def matte_from_background(original: Image.Image, covered: Image.Image | None, tolerance: int = 24,
                          edge_px: int = 4, softness: float = 110.0):
    """背景が単色で塗られた絵から、透明度と「背景色を取り除いた色」を推定する。

    1. 四隅から塗りつぶした背景と、「背景色に近く See-through のどのレイヤーにも含まれない」画素
       （髪の束に囲まれた背景の隙間）を背景とする
    2. 背景に接している輪郭の edge_px 幅だけ、背景色との差から透明度を推定し（色を透明度に）、
       混ざっている背景色を色から取り除く。背景から離れた部分（耳の内側など）は不透明のまま
    戻り値: (透明度 0〜1 の配列, RGB の uint8 配列)
    """
    rgb = np.asarray(original.convert("RGB")).astype(np.float32)
    H, W = rgb.shape[:2]
    corners = np.array([rgb[0, 0], rgb[0, W - 1], rgb[H - 1, 0], rgb[H - 1, W - 1]])
    bg = np.median(corners, axis=0)
    diff = np.abs(rgb - bg).max(axis=2)

    background = ~masks.to_bool(masks.silhouette(original, tolerance))
    near_color = diff <= tolerance
    if covered is not None:
        background |= near_color & ~masks.to_bool(covered)
    # 背景から「背景色に近い画素」だけをたどってつながっている部分も背景にする。
    # See-through の髪の範囲は実際の毛より少し太く、毛と毛のあいだの隙間を含んでしまうため。
    # 襟や白い髪は輪郭線で背景と区切られているので残る
    try:
        import cv2
        n, lab = cv2.connectedComponents(near_color.astype(np.uint8), connectivity=4)
        touching = np.unique(lab[background & near_color])
        touching = touching[touching > 0]
        background |= np.isin(lab, touching)
    except Exception:
        pass
    near_bg = masks.to_bool(masks.dilate(masks.from_bool(background), edge_px)) & ~background

    alpha = np.ones((H, W), np.float32)
    alpha[background] = 0.0
    est = np.clip(diff / softness, 0.0, 1.0)
    alpha[near_bg] = est[near_bg]

    a = alpha[..., None]
    color = np.where(a > 0.01, (rgb - (1.0 - a) * bg) / np.maximum(a, 0.01), rgb)
    return alpha, color.round().clip(0, 255).astype(np.uint8)


def clothes_mask(L: Layers, labels, size):
    tags = []
    for lab in labels:
        tags += CLOTHES_TAG_MAP.get(lab, [])
    vis = [L.visible[t] for t in dict.fromkeys(tags) if t in L.visible]
    return masks.union(vis, size) if vis else None
