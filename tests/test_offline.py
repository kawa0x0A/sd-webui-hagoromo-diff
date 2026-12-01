"""WebUI なしで動くテスト（numpy / pillow / opencv-python が必要）。

    python tests/test_offline.py      または      pytest tests

描き直し（inpaint）は「マスクの中を単色で塗るだけ」の偽物に差し替え、
マスク・合成・書き出し・See-through レイヤーの読み込みを確かめる。
"""

import json
import os
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hagoromo_diff_lib import compose, masks, pipeline, seethrough  # noqa: E402

W, H = 600, 1200


def make_chara(bg=None):
    """顔・服・足だけの簡単な立ち絵。bg を指定するとその色で塗った背景にする。"""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0) if bg is None else bg + (255,))
    d = ImageDraw.Draw(img)
    d.ellipse((200, 100, 400, 330), fill=(250, 220, 200, 255))
    d.rectangle((170, 330, 430, 900), fill=(40, 60, 160, 255))
    d.rectangle((220, 900, 380, 1180), fill=(250, 220, 200, 255))
    return img


def face_mask():
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).ellipse((230, 150, 370, 310), fill=255)
    return m


def fake_inpaint(rgb, mask, prompt, negative, seed, denoise):
    color = tuple((sum(map(ord, prompt)) * k) % 256 for k in (7, 13, 29))
    out = rgb.copy()
    out.paste(Image.new("RGB", rgb.size, color), (0, 0), mask)
    return out


def paste_parts_equal_full(outdir, man, under, over=None):
    for e in man["expressions"]:
        part = Image.open(os.path.join(outdir, e["part"]["file"])).convert("RGBA")
        bb = (e["part"]["x"], e["part"]["y"], e["part"]["w"], e["part"]["h"])
        rebuilt = compose.paste_part(under, part, bb)
        if over is not None:
            rebuilt = Image.alpha_composite(rebuilt, over)
        full = Image.open(os.path.join(outdir, e["full"])).convert("RGBA")
        a, b = np.asarray(rebuilt).astype(int), np.asarray(full).astype(int)
        opaque = b[..., 3] == 255
        assert np.abs(a - b)[opaque].max() <= 2, e["name"]


def test_parse_variants():
    vs = pipeline.parse_variants("# comment\nsmile|smile\nblink|closed eyes|eyes|0.7\nsmile|dup\nc|x||0.55\nd|y|eyes|abc", True)
    assert [(v.name, v.region, v.denoise) for v in vs] == [
        ("smile", "face", None), ("blink", "eyes", 0.7), ("smile_2", "face", None), ("c", "face", 0.55), ("d", "eyes", None)]
    o = pipeline.parse_variants("a|p|0.8\nb|q", False)
    assert [(v.name, v.denoise) for v in o] == [("a", 0.8), ("b", None)]


def test_feather_stays_inside():
    hard = face_mask()
    soft = masks.feather(hard, 6)
    assert (np.asarray(soft) <= np.asarray(hard)).all()


def test_pipeline_normal_mode():
    p = pipeline.Params(
        image=make_chara(), output_root=tempfile.mkdtemp(), base_prompt="1girl", face_method="cascade",
        face_manual_mask=face_mask(), expr_text="smile|smile\nblink|closed eyes|eyes|0.7",
        outfit_enabled=True, clothes_method="silhouette", outfit_text="uniform|school uniform",
    )
    out = list(pipeline.run(p, fake_inpaint, log=lambda m: None))[-1]["outdir"]
    man = json.load(open(os.path.join(out, "manifest.json"), encoding="utf-8"))
    assert [e["name"] for e in man["expressions"]] == ["smile", "blink"]
    assert man["expressions"][1]["denoise"] == 0.7
    assert len(man["combinations"]) == 2
    paste_parts_equal_full(out, man, Image.open(os.path.join(out, "base.png")).convert("RGBA"))
    # 衣装のマスクは顔に食い込まない（表情パーツを衣装差分にも重ねられる）
    ms = pipeline.compute_masks(p, compose.flatten(p.image), log=lambda m: None)
    assert not (masks.to_bool(ms.clothes) & masks.to_bool(ms.expression["face"])).any()


def test_silhouette_of_painted_background():
    img = make_chara(bg=(0, 255, 0))
    sil = masks.to_bool(masks.silhouette(img))
    truth = np.asarray(make_chara().getchannel("A")) > 0
    assert (sil & truth).sum() / (sil | truth).sum() > 0.99


def make_fake_seethrough(root, chara):
    """See-through の出力形式（<name>.psd.json と <name>/<tag>.png、正方形 1280px）を作る。"""
    frame = 1280
    side = max(W, H)
    px, py = (side - W) // 2, (side - H) // 2

    def to_frame(im):
        sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        sq.paste(im, (px, py))
        return sq.resize((frame, frame), Image.LANCZOS)

    def layer(draw_fn):
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_fn(ImageDraw.Draw(im))
        return im

    layers = {
        "back hair": (0.9, layer(lambda d: d.ellipse((180, 60, 420, 420), fill=(90, 50, 40, 255)))),
        "topwear": (0.6, layer(lambda d: d.rectangle((170, 330, 430, 900), fill=(40, 60, 160, 255)))),
        "face": (0.5, layer(lambda d: d.ellipse((200, 100, 400, 330), fill=(250, 220, 200, 255)))),
        "nose": (0.45, layer(lambda d: d.ellipse((295, 230, 305, 240), fill=(255, 255, 255, 255)))),
        "mouth": (0.45, layer(lambda d: d.rectangle((285, 285, 315, 290), fill=(200, 80, 80, 255)))),
        "eyebrow": (0.4, layer(lambda d: (d.rectangle((240, 185, 280, 190), fill=(60, 30, 20, 255)), d.rectangle((320, 185, 360, 190), fill=(60, 30, 20, 255))))),
        "eyewhite": (0.35, layer(lambda d: (d.ellipse((240, 200, 280, 225), fill=(255, 255, 255, 255)), d.ellipse((320, 200, 360, 225), fill=(255, 255, 255, 255))))),
        "front hair": (0.1, layer(lambda d: d.rectangle((200, 100, 400, 170), fill=(100, 60, 50, 255)))),
    }
    name = "chara"
    os.makedirs(os.path.join(root, name))
    to_frame(chara).save(os.path.join(root, name, "src_img.png"))
    parts = {}
    for tag, (depth, im) in layers.items():
        to_frame(im).save(os.path.join(root, name, f"{tag}.png"))
        parts[tag] = {"xyxy": [0, 0, 1, 1], "tag": tag, "depth_median": depth}
    with open(os.path.join(root, name + ".psd.json"), "w", encoding="utf-8") as f:
        json.dump({"parts": parts, "frame_size": [frame, frame]}, f)
    return os.path.join(root, name)


def test_seethrough_mode():
    chara = make_chara()
    st_dir = make_fake_seethrough(tempfile.mkdtemp(), chara)
    L = seethrough.load(st_dir, chara.size)
    assert "front hair" not in L.order[:1] and L.order[0] == "back hair"
    assert seethrough.check_same_image(st_dir, chara) < 8

    p = pipeline.Params(
        image=chara, output_root=tempfile.mkdtemp(), negative_prompt="lowres", seethrough_path=st_dir,
        expr_text="angry|angry|face\nblink|closed eyes|eyes|0.7\nopen|open mouth|mouth",
        outfit_enabled=True, outfit_text="casual|hoodie", clothes_labels=["upper-clothes"],
    )
    negatives = []

    def inpaint(rgb, mask, prompt, negative, seed, denoise):
        negatives.append(negative)
        return fake_inpaint(rgb, mask, prompt, negative, seed, denoise)

    out = list(pipeline.run(p, inpaint, log=lambda m: None))[-1]["outdir"]
    man = json.load(open(os.path.join(out, "manifest.json"), encoding="utf-8"))
    assert man["version"] == 2 and man["layers"]["mode"] == "seethrough"
    assert all(n.startswith("lowres") and "hair on forehead" in n for n in negatives)
    names = [e["name"] for e in man["expressions"]]
    assert names[0] == "neutral" and man["expressions"][0]["original"] is True

    under = Image.open(os.path.join(out, man["layers"]["under"])).convert("RGBA")
    over = Image.new("RGBA", under.size, (0, 0, 0, 0))
    for f in man["layers"]["over"]:
        over = Image.alpha_composite(over, Image.open(os.path.join(out, f)).convert("RGBA"))
    paste_parts_equal_full(out, man, under, over)

    # 鼻のレイヤーは土台に使わない（白い塊が差分に残るため）
    nose_px = np.asarray(under)[235, 300]
    assert tuple(nose_px[:3]) != (255, 255, 255)
    # 前髪の部分は、どの差分でも同じ
    fh = np.asarray(Image.open(os.path.join(out, man["layers"]["over"][0])).getchannel("A")) == 255
    base = np.asarray(Image.open(os.path.join(out, "base.png")).convert("RGBA"))
    for e in man["expressions"] + man["outfits"]:
        im = np.asarray(Image.open(os.path.join(out, e["full"])).convert("RGBA"))
        assert np.array_equal(im[fh], base[fh]), e["name"]


def test_restore_layer_background_gaps():
    """背景が塗られた絵で、毛の隙間（背景と白でつながっている）は透明になり、
    輪郭で囲まれた白い部分（襟など）は残ること。"""
    img = Image.new("RGBA", (200, 200), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle((40, 40, 160, 160), fill=(60, 40, 30, 255))      # 髪のかたまり
    d.rectangle((70, 40, 74, 120), fill=(255, 255, 255, 255))    # 外の背景とつながった毛の隙間
    d.rectangle((110, 110, 130, 130), fill=(255, 255, 255, 255))  # 輪郭で囲まれた白（襟など）
    covered = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(covered).rectangle((40, 40, 160, 160), fill=255)  # See-through の髪は隙間も含む
    changed = Image.new("L", (200, 200), 0)
    a = np.asarray(seethrough.restore_layer(img, changed, covered=covered).getchannel("A"))
    assert a[100, 72] == 0, "毛の隙間が透明になっていない"
    assert a[120, 120] == 255, "囲まれた白い部分が消えている"
    assert a[60, 140] == 255 and a[5, 5] == 0


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print("ok", n)
    print(f"{len(tests)} tests passed")
