"""差分生成の全体の流れ。WebUI には依存せず、描き直し処理は inpaint 関数として受け取る。

inpaint(image_rgb, mask_l, prompt, negative, seed, denoise) -> PIL.Image (RGB, 元と同じサイズ)
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import time
from dataclasses import dataclass, field

from PIL import Image

from . import compose, detect, masks, seethrough

DEFAULT_EXPRESSIONS = """\
# 名前|プロンプト|範囲(face/eyes/mouth)|Denoising(省略時はスライダーの値)
smile|smile, happy, closed mouth|face
laugh|laughing, open mouth, happy, closed eyes|face|0.6
angry|angry, frown, v-shaped eyebrows, clenched teeth|face
sad|sad, frown, teary eyes|face
surprised|surprised, wide-eyed, open mouth|face
embarrassed|blush, embarrassed, wavy mouth|face
eyes_closed|closed eyes|eyes|0.7
mouth_open|open mouth|mouth
"""

HAIR_PROTECT = ("except_eyes", "all", "none")

DEFAULT_OUTFITS = """\
school_uniform|school uniform, serafuku, pleated skirt
casual|casual clothes, hoodie, jeans
pajamas|pajamas
"""


@dataclass
class Variant:
    name: str
    prompt: str
    region: str = "face"
    denoise: float | None = None


def safe_name(name: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE).strip("_")
    return s or "variant"


def _parse_denoise(text):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if 0.0 < v <= 1.0 else None


def parse_variants(text: str, with_region: bool) -> list[Variant]:
    """1行1差分。# はコメント。

    表情: `名前|プロンプト|範囲|Denoising`（範囲は省略時 face、Denoising は省略時スライダーの値）
    衣装: `名前|プロンプト|Denoising`
    """
    out, seen = [], set()
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cols = [c.strip() for c in line.split("|")]
        if len(cols) == 1:
            name, prompt = cols[0], cols[0]
        else:
            name, prompt = cols[0], cols[1]
        region, denoise = "face", None
        extra = cols[2:]
        if with_region and extra and extra[0] in masks.REGIONS:
            region, extra = extra[0], extra[1:]
        elif with_region and extra and extra[0] == "":
            extra = extra[1:]
        if extra:
            denoise = _parse_denoise(extra[0])
        base = safe_name(name)
        n, i = base, 2
        while n in seen:
            n, i = f"{base}_{i}", i + 1
        seen.add(n)
        out.append(Variant(n, prompt, region, denoise))
    return out


def build_prompt(template: str, base: str, variant: str) -> str:
    t = template or "{variant}, {base}"
    p = t.replace("{base}", base or "").replace("{variant}", variant or "")
    p = re.sub(r"(\s*,\s*)+", ", ", p).strip(" ,")
    return p


@dataclass
class Params:
    image: Image.Image
    source_name: str = "chara"
    output_root: str = "outputs/hagoromo_diff"
    models_dir: str = "models/hagoromo_diff"
    base_prompt: str = ""
    negative_prompt: str = ""
    template: str = "{variant}, {base}"
    seed: int = -1
    background: tuple = (255, 255, 255)
    feather_px: int = 6

    # 表情
    expr_enabled: bool = True
    expr_text: str = DEFAULT_EXPRESSIONS
    face_method: str = "auto"
    face_manual_mask: Image.Image | None = None
    face_scale_x: float = 1.0
    face_expand_top: float = 0.0
    face_expand_bottom: float = 0.0
    face_shape: str = "ellipse"
    expr_denoise: float = 0.5
    hair_protect: str = "except_eyes"  # except_eyes / all / none
    hair_dilate_px: int = 4

    # 衣装
    outfit_enabled: bool = False
    outfit_text: str = DEFAULT_OUTFITS
    clothes_method: str = "segformer"
    clothes_labels: list = field(default_factory=lambda: list(detect.DEFAULT_CLOTHES_LABELS))
    clothes_manual_mask: Image.Image | None = None
    clothes_dilate_px: int = 8
    clothes_keep_silhouette: bool = True
    protect_face_px: int = 12
    outfit_denoise: float = 0.8

    write_combinations: bool = True

    # See-through のレイヤー（前髪を別レイヤーにする）
    seethrough_path: str = ""
    seethrough_negative: str = seethrough.DEFAULT_NEGATIVE


def load_layers(p: Params, log=print):
    """See-through の結果を読み込む。指定がなければ None。"""
    if not (p.seethrough_path or "").strip():
        return None
    L = seethrough.load(p.seethrough_path, p.image.size)
    diff = seethrough.check_same_image(p.seethrough_path, p.image)
    log(f"See-through のレイヤーを読み込みました（{len(L.order)} 枚）: {L.source}")
    if diff > 25:
        log(f"注意: See-through に入力した画像と立ち絵の差が大きいです（平均 {diff:.0f}）。別の画像の結果かもしれません。")
    return L


@dataclass
class Masks:
    face_box: tuple | None = None
    expression: dict = field(default_factory=dict)  # region -> mask
    clothes: Image.Image | None = None
    notes: list = field(default_factory=list)


def compute_masks(p: Params, rgb: Image.Image, log=print, layers=None) -> Masks:
    size = p.image.size
    work = layers.under if layers is not None else p.image  # 描き直す対象の画像
    res = Masks()
    expr_variants = parse_variants(p.expr_text, True) if p.expr_enabled else []
    manual_face = masks.load_manual(p.face_manual_mask, size)
    manual_clothes = masks.load_manual(p.clothes_manual_mask, size)
    regions = sorted({v.region for v in expr_variants} or {"face"})

    if layers is not None:
        # See-through: パーツの形からマスクを作る（前髪はもう無いので髪の保護は不要）
        res.face_box, st_masks = seethrough.expression_masks(
            layers, size, regions, p.face_scale_x, p.face_expand_top, p.face_expand_bottom)
        if p.expr_enabled:
            res.expression = {r: manual_face for r in regions} if manual_face is not None else st_masks
            if not res.expression:
                res.notes.append("顔のパーツが見つからないため表情差分を作れません。手動マスクを指定してください。")
        if p.outfit_enabled:
            m = manual_clothes
            if m is None:
                m = seethrough.clothes_mask(layers, p.clothes_labels, size)
                if m is None or masks.is_empty(m):
                    res.notes.append("See-through のレイヤーに、選んだ部位の服がありません。")
                    m = None
                else:
                    m = masks.dilate(m, p.clothes_dilate_px)
                    if p.clothes_keep_silhouette:
                        m = masks.intersect(m, masks.silhouette(work))
                    protect = list(res.expression.values()) or [layers.alphas["face"]]
                    m = masks.subtract(m, masks.dilate(masks.union(protect, size), p.protect_face_px))
            res.clothes = None if m is None or masks.is_empty(m) else m
        return res

    # 手動の顔マスクがあれば顔の位置はそこから分かるので、検出（とモデルのダウンロード）はしない
    need_face = manual_face is None and (p.expr_enabled or (p.outfit_enabled and manual_clothes is None))
    if need_face:
        res.face_box = detect.detect_face(rgb, p.face_method, p.models_dir, log=log)
    if res.face_box is None and manual_face is not None:
        # 手動マスクの外接矩形を顔の位置として扱う（衣装の簡易モードで使う）
        res.face_box = manual_face.getbbox()

    if p.expr_enabled:
        for region in regions:
            if manual_face is not None:
                res.expression[region] = manual_face
            elif res.face_box is not None:
                box = masks.region_box(res.face_box, region, size, p.face_scale_x, p.face_expand_top, p.face_expand_bottom)
                res.expression[region] = masks.shape_mask(size, box, p.face_shape)
        if not res.expression:
            res.notes.append("顔が見つからないため表情差分を作れません。手動マスクを指定してください。")
        elif manual_face is None and res.face_box is not None and p.hair_protect in ("except_eyes", "all"):
            # 顔にかかった髪を描き直さないよう、髪の部分をマスクから外す
            try:
                hair = masks.dilate(detect.labels_mask(detect.segmentation(rgb, p.models_dir), ["hair"]), p.hair_dilate_px)
            except Exception as e:
                log(f"髪を検出できなかったため、髪の保護をスキップします ({e})")
                hair = None
            if hair is not None:
                if p.hair_protect == "except_eyes":
                    # 前髪の下の眉や目は表情に欠かせないので、目と眉の周りの髪は描き直してよい
                    eyes = masks.region_box(res.face_box, "eyes", size, p.face_scale_x)
                    hair = masks.subtract(hair, masks.shape_mask(size, eyes, "rect"))
                for region, m in list(res.expression.items()):
                    kept = masks.subtract(m, hair)
                    if masks.is_empty(kept):
                        res.notes.append(f"範囲 {region} がすべて髪と判定されたため、髪の保護をせずに描き直します。")
                    else:
                        res.expression[region] = kept

    if p.outfit_enabled:
        m = manual_clothes
        if m is None:
            if p.clothes_method == "segformer":
                try:
                    m = detect.labels_mask(detect.segmentation(rgb, p.models_dir), p.clothes_labels)
                except Exception as e:
                    log(f"segformer で服を検出できませんでした ({e})。簡易モードに切り替えます。")
                    m = None
            if m is None or masks.is_empty(m):
                m = detect.silhouette_clothes(p.image, res.face_box)
            m = masks.dilate(m, p.clothes_dilate_px)
            # 背景付きの絵ではシルエット推定が当てにならないので、透過PNGのときだけ使う
            if p.clothes_keep_silhouette and masks.has_transparency(p.image):
                m = masks.intersect(m, masks.silhouette(p.image))
            # 表情パーツを衣装差分にも重ねられるよう、顔の範囲は描き直さない
            protect = list(res.expression.values())
            if not protect and res.face_box is not None:
                protect = [masks.shape_mask(size, res.face_box, "rect")]
            if protect:
                m = masks.subtract(m, masks.dilate(masks.union(protect, size), p.protect_face_px))
        if m is None or masks.is_empty(m):
            res.notes.append("服の範囲を検出できませんでした。手動マスクを指定してください。")
            m = None
        res.clothes = m
    return res


def preview(p: Params, log=print):
    L = load_layers(p, log=log)
    rgb = compose.flatten(L.under if L is not None else p.image, p.background)
    ms = compute_masks(p, rgb, log=log, layers=L)
    overlays = [(m, (255, 60, 60)) for m in ms.expression.values()]
    overlays.append((ms.clothes, (60, 120, 255)))
    img = masks.overlay_preview(rgb, overlays)
    if ms.face_box is not None:
        from PIL import ImageDraw
        ImageDraw.Draw(img).rectangle(ms.face_box, outline=(255, 220, 0), width=max(2, img.width // 300))
    return img, ms


def run(p: Params, inpaint, is_interrupted=lambda: False, log=print):
    """生成を実行する。進捗ごとに dict(status, gallery, done, zip, outdir) を yield する。"""
    lines = []

    def say(msg):
        lines.append(msg)
        log(msg)

    L = load_layers(p, log=say)
    # See-through のときは、前髪より下のレイヤー（under）を描き直し、最後に前髪（over）を重ねる
    src = (L.under if L is not None else p.image).convert("RGBA")
    negative = p.negative_prompt
    if L is not None and p.seethrough_negative:
        negative = ", ".join(x for x in (negative.strip(" ,"), p.seethrough_negative.strip(" ,")) if x)

    W, H = src.size
    rgb = compose.flatten(src, p.background)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = os.path.join(p.output_root, f"{stamp}_{safe_name(p.source_name)}")
    subs = ["expressions", "outfits", "parts", "combinations"]
    if L is not None:
        subs += ["layers", os.path.join("outfits", "under")]
    for sub in subs:
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)

    seed = int(p.seed)
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)

    ms = compute_masks(p, rgb, log=say, layers=L)
    for n in ms.notes:
        say(n)

    over = None
    if L is not None:
        # 描き直す範囲の外は元の絵で覆う（See-through にないパーツ＝動物の耳などを残すため）
        changed = masks.union(list(ms.expression.values()) + ([ms.clothes] if ms.clothes is not None else []), src.size)
        restore = seethrough.restore_layer(p.image, changed, covered=seethrough.coverage(L, src.size))
        over = Image.alpha_composite(L.over, restore)
        src.save(os.path.join(outdir, "layers", "under.png"))
        L.over.save(os.path.join(outdir, "layers", "front_hair.png"))
        restore.save(os.path.join(outdir, "layers", "restore.png"))
    finish = (lambda im: Image.alpha_composite(im, over)) if over is not None else (lambda im: im)
    neutral = None
    if L is not None and ms.expression:
        # 表情を変えていない状態として、元の絵の顔を表情パーツにする。
        # See-through の土台は細部が少し崩れる（鼻のハイライトなど）ので、base はこちらを使う
        zone = masks.union(list(ms.expression.values()), src.size)
        nfull, npart, nbox = compose.blend(src, compose.flatten(p.image, p.background), masks.feather(zone, p.feather_px))
        if npart is not None:
            neutral = (nfull, npart, nbox)
    finish(neutral[0] if neutral else src).save(os.path.join(outdir, "base.png"))

    expr = parse_variants(p.expr_text, True) if p.expr_enabled and ms.expression else []
    outfits = parse_variants(p.outfit_text, False) if p.outfit_enabled and ms.clothes is not None else []
    total = len(expr) + len(outfits)
    gallery = [(os.path.join(outdir, "base.png"), "base")]
    manifest = {
        "format": "hagoromo-diff",
        "version": 1,
        "source": p.source_name,
        "width": W,
        "height": H,
        "base": "base.png",
        "seed": seed,
        "face_box": list(ms.face_box) if ms.face_box else None,
        "expressions": [],
        "outfits": [],
        "combinations": [],
    }
    if L is not None:
        manifest["version"] = 2
        manifest["layers"] = {
            "mode": "seethrough",
            "under": "layers/under.png",
            "over": ["layers/front_hair.png", "layers/restore.png"],
            "draw_order": "under（衣装差分なら outfits[].under）→ 表情の part → over を順に",
        }
    say(f"seed={seed}、差分 {total} 枚を生成します。")
    yield dict(status="\n".join(lines), gallery=list(gallery), done=False, zip=None, outdir=outdir)

    expr_parts = {}
    outfit_fulls = {}
    if neutral is not None:
        nname = "neutral" if all(v.name != "neutral" for v in expr) else "original"
        nfull, npart, nbox = neutral
        finish(nfull).save(os.path.join(outdir, "expressions", f"{nname}.png"))
        npart.save(os.path.join(outdir, "parts", f"expression_{nname}.png"))
        manifest["expressions"].append({
            "name": nname, "prompt": "(元の立ち絵の顔)", "denoise": 0, "region": "face", "original": True,
            "full": f"expressions/{nname}.png",
            "part": {"file": f"parts/expression_{nname}.png", "x": nbox[0], "y": nbox[1], "w": nbox[2], "h": nbox[3]},
        })
        expr_parts[nname] = (npart, nbox)
    jobs = [("expression", v, ms.expression[v.region], v.denoise or p.expr_denoise) for v in expr]
    jobs += [("outfit", v, ms.clothes, v.denoise or p.outfit_denoise) for v in outfits]

    for i, (kind, v, hard, denoise) in enumerate(jobs, 1):
        if is_interrupted():
            say("中断しました。")
            break
        prompt = build_prompt(p.template, p.base_prompt, v.prompt)
        say(f"[{i}/{total}] {kind}: {v.name}")
        try:
            gen = inpaint(rgb, hard, prompt, negative, seed, denoise)
        except Exception as e:
            say(f"  失敗しました: {e}")
            continue
        soft = masks.feather(hard, p.feather_px)
        full, part, bbox = compose.blend(src, gen, soft)
        folder = "expressions" if kind == "expression" else "outfits"
        full_rel = f"{folder}/{v.name}.png"
        finish(full).save(os.path.join(outdir, full_rel))
        entry = {"name": v.name, "prompt": prompt, "denoise": denoise, "full": full_rel}
        if L is not None and kind == "outfit":
            under_rel = f"outfits/under/{v.name}.png"
            full.save(os.path.join(outdir, under_rel))
            entry["under"] = under_rel
        if kind == "expression":
            entry["region"] = v.region
        if part is not None:
            part_rel = f"parts/{kind}_{v.name}.png"
            part.save(os.path.join(outdir, part_rel))
            entry["part"] = {"file": part_rel, "x": bbox[0], "y": bbox[1], "w": bbox[2], "h": bbox[3]}
            if kind == "expression":
                expr_parts[v.name] = (part, bbox)
        if kind == "outfit":
            outfit_fulls[v.name] = full
        manifest["expressions" if kind == "expression" else "outfits"].append(entry)
        gallery.append((os.path.join(outdir, full_rel), f"{kind}: {v.name}"))
        yield dict(status="\n".join(lines), gallery=list(gallery), done=False, zip=None, outdir=outdir)

    if p.write_combinations and outfit_fulls and expr_parts:
        say("衣装×表情の組み合わせ画像を合成しています（追加の生成はしません）。")
        for o_name, o_full in outfit_fulls.items():
            for e_name, (part, bbox) in expr_parts.items():
                rel = f"combinations/{o_name}__{e_name}.png"
                finish(compose.paste_part(o_full, part, bbox)).save(os.path.join(outdir, rel))
                manifest["combinations"].append({"outfit": o_name, "expression": e_name, "file": rel})

    with open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    for sub in sorted(subs, key=len, reverse=True):  # outfits/under を outfits より先に
        d = os.path.join(outdir, sub)
        if os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
    zip_path = shutil.make_archive(outdir, "zip", outdir)
    say(f"完了しました: {outdir}")
    yield dict(status="\n".join(lines), gallery=list(gallery), done=True, zip=zip_path, outdir=outdir)
