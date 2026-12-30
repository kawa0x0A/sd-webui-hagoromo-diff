"""Hagoromo Diff タブ: 立ち絵1枚から表情差分・衣装差分を作る。"""

import os
import sys
import traceback

EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXT_ROOT not in sys.path:
    sys.path.insert(0, EXT_ROOT)

import gradio as gr

from modules import script_callbacks, shared

try:
    from modules import paths_internal
    MODELS_DIR = os.path.join(paths_internal.models_path, "hagoromo_diff")
    OUTPUT_ROOT = os.path.join(paths_internal.default_output_dir, "hagoromo_diff")
except Exception:
    MODELS_DIR = os.path.join("models", "hagoromo_diff")
    OUTPUT_ROOT = os.path.join("output", "hagoromo_diff")

from hagoromo_diff_lib import bgremove, compose, detect, forge_backend, masks, pipeline, seethrough, seethrough_runner


def _log(msg):
    print(f"[Hagoromo Diff] {msg}")


def _build_params(
    image, source_name, base_prompt, negative_prompt, template, seed, bg_color, feather_px,
    expr_enabled, expr_text, face_method, face_manual, face_scale_x, face_top, face_bottom, face_shape, expr_denoise,
    outfit_enabled, outfit_text, clothes_method, clothes_labels, clothes_manual, clothes_dilate, keep_silhouette,
    protect_px, outfit_denoise, write_combos, output_root, hair_protect="except_eyes",
    seethrough_path="", seethrough_negative=None,
):
    return pipeline.Params(
        image=image.convert("RGBA"),
        source_name=source_name or "chara",
        output_root=output_root or OUTPUT_ROOT,
        models_dir=MODELS_DIR,
        base_prompt=base_prompt or "",
        negative_prompt=negative_prompt or "",
        template=template or "{variant}, {base}",
        seed=int(seed),
        background=compose.parse_color(bg_color),
        feather_px=int(feather_px),
        expr_enabled=bool(expr_enabled),
        expr_text=expr_text or "",
        face_method=face_method,
        face_manual_mask=face_manual,
        face_scale_x=float(face_scale_x),
        face_expand_top=float(face_top),
        face_expand_bottom=float(face_bottom),
        face_shape=face_shape,
        expr_denoise=float(expr_denoise),
        hair_protect=hair_protect if hair_protect in pipeline.HAIR_PROTECT else "except_eyes",
        outfit_enabled=bool(outfit_enabled),
        outfit_text=outfit_text or "",
        clothes_method=clothes_method,
        clothes_labels=list(clothes_labels or []),
        clothes_manual_mask=clothes_manual,
        clothes_dilate_px=int(clothes_dilate),
        clothes_keep_silhouette=bool(keep_silhouette),
        protect_face_px=int(protect_px),
        outfit_denoise=float(outfit_denoise),
        write_combinations=bool(write_combos),
        seethrough_path=(seethrough_path or "").strip(),
        seethrough_negative=seethrough.DEFAULT_NEGATIVE if seethrough_negative is None else seethrough_negative,
    )


def on_ui_tabs():
    samplers = forge_backend.list_samplers()
    schedulers = forge_backend.list_schedulers()

    with gr.Blocks(analytics_enabled=False) as tab:
        with gr.Row():
            with gr.Column(scale=5):
                image = gr.Image(label="立ち絵（透過PNG推奨）", type="pil", image_mode="RGBA", elem_id="hgd_image")
                with gr.Row():
                    source_name = gr.Textbox(label="キャラ名（出力フォルダ名）", value="chara")
                    load_info = gr.Button("画像のプロンプトを読み込む")
                    transparent_btn = gr.Button("背景を透過")
                base_prompt = gr.Textbox(label="ベースプロンプト（キャラの特徴）", lines=3)
                negative_prompt = gr.Textbox(label="ネガティブプロンプト", lines=2)
                template = gr.Textbox(label="プロンプトの組み立て方（{variant} と {base} が置き換わります）", value="{variant}, {base}")

                with gr.Accordion("See-through レイヤー（前髪を全表情で固定する）", open=False):
                    gr.Markdown(
                        "See-through で分解した結果を使うと、前髪を外した絵に表情・衣装差分を作り、"
                        "最後に前髪レイヤーを重ねます。前髪の下の眉も描き直せます。\n\n"
                        "「レイヤー分け」を押すと、Forge のモデルを GPU から外して VRAM を空け、See-through を実行します"
                        "（VRAM 8GB のノート PC で約20分）。モデルは次の生成で自動的に読み込み直されます。"
                        "立ち絵を入れると、分解済みの結果を自動で探します。"
                    )
                    with gr.Row():
                        st_split_btn = gr.Button("レイヤー分け（See-through で分解）", variant="primary")
                        st_find_btn = gr.Button("分解済みの結果を探す")
                    st_auto_transparent = gr.Checkbox(
                        label="レイヤー分けの前に背景を透過する（背景が塗られた立ち絵のとき。白い縁が残るのを防ぎます）",
                        value=True,
                    )
                    seethrough_path = gr.Textbox(
                        label="使う See-through の結果（自動で入ります。空欄なら通常モード）",
                        placeholder=r"<See-through の導入先>\output\<キャラ名>",
                    )
                    st_log = gr.Textbox(label="See-through のログ", lines=6, interactive=False)
                    st_dir = gr.Textbox(
                        label="See-through の導入先（venv と repo があるフォルダ。tools\\setup_seethrough.bat、Linux は tools/setup_seethrough.sh で作れます）",
                        value=seethrough_runner.default_dir(),
                    )
                    seethrough_negative = gr.Textbox(
                        label="See-through 使用時に足すネガティブプロンプト（前髪のないおでこに髪が描かれるのを防ぐ）",
                        value=seethrough.DEFAULT_NEGATIVE,
                    )

                with gr.Accordion("表情差分", open=True):
                    expr_enabled = gr.Checkbox(label="表情差分を作る", value=True)
                    expr_text = gr.Textbox(
                        label="表情リスト（1行に1つ。名前|プロンプト|範囲|Denoising。範囲は face / eyes / mouth、Denoising は省略可）",
                        value=pipeline.DEFAULT_EXPRESSIONS, lines=9,
                    )
                    with gr.Row():
                        face_method = gr.Dropdown(label="顔の検出方法", choices=list(detect.FACE_METHODS), value="auto")
                        face_shape = gr.Dropdown(label="マスクの形", choices=["ellipse", "rect"], value="ellipse")
                        expr_denoise = gr.Slider(label="表情の Denoising strength（行で指定がないとき）", minimum=0.1, maximum=1.0, step=0.01, value=0.5)
                    hair_protect = gr.Dropdown(
                        label="顔にかかった髪",
                        choices=[
                            ("目と眉の周り以外の髪は描き直さない（おすすめ）", "except_eyes"),
                            ("髪はすべて描き直さない（眉や目が動きにくくなります）", "all"),
                            ("髪も描き直す", "none"),
                        ],
                        value="except_eyes",
                    )
                    with gr.Row():
                        face_scale_x = gr.Slider(label="横幅の倍率", minimum=0.5, maximum=2.0, step=0.05, value=1.0)
                        face_top = gr.Slider(label="上に広げる（顔の高さ比）", minimum=-0.5, maximum=1.0, step=0.05, value=0.0)
                        face_bottom = gr.Slider(label="下に広げる（顔の高さ比）", minimum=-0.5, maximum=1.0, step=0.05, value=0.0)
                    face_manual = gr.Image(label="手動マスク（任意。白い部分を描き直します。指定すると自動検出より優先）", type="pil", image_mode="RGBA")

                with gr.Accordion("衣装差分", open=False):
                    outfit_enabled = gr.Checkbox(label="衣装差分を作る", value=False)
                    outfit_text = gr.Textbox(label="衣装リスト（1行に1つ。名前|プロンプト|Denoising。Denoising は省略可）", value=pipeline.DEFAULT_OUTFITS, lines=5)
                    with gr.Row():
                        clothes_method = gr.Dropdown(label="服の検出方法", choices=list(detect.CLOTHES_METHODS), value="segformer")
                        outfit_denoise = gr.Slider(label="衣装の Denoising strength（行で指定がないとき）", minimum=0.1, maximum=1.0, step=0.01, value=0.8)
                    clothes_labels = gr.CheckboxGroup(
                        label="描き直す部位（segformer のみ）", choices=list(detect.CLOTHES_LABELS),
                        value=list(detect.DEFAULT_CLOTHES_LABELS),
                    )
                    with gr.Row():
                        clothes_dilate = gr.Slider(label="マスクを広げる (px)", minimum=0, maximum=64, step=1, value=8)
                        protect_px = gr.Slider(label="顔の保護範囲 (px)", minimum=0, maximum=64, step=1, value=12)
                        keep_silhouette = gr.Checkbox(label="シルエットの外は描かない", value=True)
                    clothes_manual = gr.Image(label="手動マスク（任意。白い部分を描き直します）", type="pil", image_mode="RGBA")

                with gr.Accordion("生成設定", open=False):
                    use_preset = gr.Checkbox(
                        label="UI プリセット（画面左上）の img2img 設定を使う（Sampler / Schedule / Steps / CFG / Shift）。オフにすると下の値を使います",
                        value=True,
                    )
                    with gr.Row():
                        sampler = gr.Dropdown(label="Sampler", choices=samplers, value="Euler a" if "Euler a" in samplers else (samplers[0] if samplers else None))
                        scheduler = gr.Dropdown(label="Schedule type", choices=schedulers, value=schedulers[0] if schedulers else None)
                    with gr.Row():
                        steps = gr.Slider(label="Steps", minimum=1, maximum=100, step=1, value=24)
                        cfg = gr.Slider(label="CFG Scale", minimum=0.0, maximum=20.0, step=0.5, value=4.5)
                        shift = gr.Slider(label="Shift / Distilled CFG（0でモデル既定）", minimum=0.0, maximum=24.0, step=0.5, value=0.0)
                    with gr.Row():
                        seed = gr.Number(label="Seed（-1でランダム。全差分で同じseedを使います）", value=-1, precision=0)
                    with gr.Row():
                        width = gr.Slider(label="描き直す解像度 幅（SD1.5は512）", minimum=256, maximum=2048, step=64, value=1024)
                        height = gr.Slider(label="描き直す解像度 高さ", minimum=256, maximum=2048, step=64, value=1024)
                        padding = gr.Slider(label="マスク周りの余白 (px)", minimum=0, maximum=256, step=4, value=48)
                    with gr.Row():
                        feather_px = gr.Slider(label="境界のぼかし (px)", minimum=0, maximum=32, step=1, value=6)
                        bg_color = gr.Textbox(label="透過部分の背景色", value="#FFFFFF")
                    with gr.Row():
                        write_combos = gr.Checkbox(label="衣装×表情の組み合わせ画像も書き出す", value=True)
                        output_root = gr.Textbox(label="出力先（空欄なら Forge の output\\hagoromo_diff）", value="", placeholder=OUTPUT_ROOT)

                with gr.Row():
                    preview_btn = gr.Button("マスクを確認")
                    generate_btn = gr.Button("差分を生成", variant="primary")
                    stop_btn = gr.Button("中断")

            with gr.Column(scale=5):
                preview_img = gr.Image(label="マスクの確認（赤=表情 / 青=衣装 / 黄枠=検出した顔）", type="pil", interactive=False)
                gallery = gr.Gallery(label="生成結果", columns=4, height=480)
                status = gr.Textbox(label="ログ", lines=10, interactive=False)
                zip_file = gr.File(label="まとめてダウンロード (zip)", interactive=False)

        common_inputs = [
            image, source_name, base_prompt, negative_prompt, template, seed, bg_color, feather_px,
            expr_enabled, expr_text, face_method, face_manual, face_scale_x, face_top, face_bottom, face_shape, expr_denoise,
            outfit_enabled, outfit_text, clothes_method, clothes_labels, clothes_manual, clothes_dilate, keep_silhouette,
            protect_px, outfit_denoise, write_combos, output_root, hair_protect,
            seethrough_path, seethrough_negative,
        ]
        gen_inputs = [sampler, scheduler, steps, cfg, width, height, padding, use_preset, shift]

        def do_load_info(img):
            res = forge_backend.read_infotext(img)
            if res is None:
                return gr.update(), gr.update()
            return gr.update(value=res[0]), gr.update(value=res[1])

        def do_preview(*args):
            if args[0] is None:
                return None, "立ち絵を指定してください。"
            lines = []
            try:
                params = _build_params(*args)
                img, ms = pipeline.preview(params, log=lambda m: (lines.append(m), _log(m)))
                lines.extend(ms.notes)
                return img, "\n".join(lines) or "OK"
            except Exception as e:
                traceback.print_exc()
                return None, f"エラー: {e}"

        def do_generate(*args):
            common, gen = args[: len(common_inputs)], args[len(common_inputs):]
            if common[0] is None:
                yield gr.update(), "立ち絵を指定してください。", gr.update()
                return
            settings = forge_backend.GenSettings(
                sampler=gen[0], scheduler=gen[1], steps=int(gen[2]), cfg_scale=float(gen[3]),
                width=int(gen[4]), height=int(gen[5]), padding=int(gen[6]),
                use_preset=bool(gen[7]), shift=float(gen[8]) if float(gen[8] or 0) > 0 else None,
            )
            settings, desc = forge_backend.resolve_settings(settings)
            _log(desc)
            params = _build_params(*common)
            inpaint = forge_backend.make_inpaint(settings)
            with forge_backend.queue_lock():
                shared.state.begin(job="hagoromo_diff")
                try:
                    for ev in pipeline.run(params, inpaint, is_interrupted=lambda: shared.state.interrupted, log=_log):
                        yield ev["gallery"], desc + "\n" + ev["status"], (ev["zip"] if ev["done"] else gr.update())
                except Exception as e:
                    traceback.print_exc()
                    yield gr.update(), f"エラー: {e}", gr.update()
                finally:
                    shared.state.end()

        def do_find(img, st_dir_value):
            if img is None:
                return "", ""
            if not (st_dir_value or "").strip():
                return gr.update(), ""
            try:
                folder = seethrough_runner.find_match(st_dir_value.strip(), img.convert("RGBA"))
            except Exception as e:
                return gr.update(), f"分解済みの結果を探せませんでした: {e}"
            if folder:
                return folder, f"分解済みの結果が見つかりました: {folder}"
            return "", "この立ち絵の分解済みの結果はありません。「レイヤー分け」で作れます。"

        def make_transparent(img):
            out = bgremove.remove_background(img, MODELS_DIR)
            _log("背景を透過しました")
            return out

        def do_transparent(img):
            if img is None:
                return gr.update(), "立ち絵を指定してください。"
            if masks.has_transparency(img.convert("RGBA")):
                return gr.update(), "この立ち絵はすでに背景が透過されています。"
            try:
                return make_transparent(img), "背景を透過しました（モデル: skytnt/anime-seg）。"
            except Exception as e:
                traceback.print_exc()
                return gr.update(), f"背景を透過できませんでした: {e}"

        def do_split(img, name, st_dir_value, auto_transparent):
            if img is None:
                yield gr.update(), "立ち絵を指定してください。", gr.update()
                return
            try:
                seethrough_runner.check_dir(st_dir_value)
            except Exception as e:
                yield gr.update(), str(e), gr.update()
                return
            new_img = gr.update()
            if auto_transparent and not masks.has_transparency(img.convert("RGBA")):
                try:
                    img = make_transparent(img)
                    new_img = img
                    yield gr.update(), "背景を透過しました。続けてレイヤー分けをします…", new_img
                    new_img = gr.update()
                except Exception as e:
                    traceback.print_exc()
                    yield gr.update(), f"背景を透過できませんでした（透過せずに続けます）: {e}", gr.update()
            with forge_backend.queue_lock():
                shared.state.begin(job="hagoromo_seethrough")
                try:
                    free, total = forge_backend.free_vram()
                    head = f"Forge のモデルを GPU から外しました（VRAM 空き {free / 2**30:.1f} / {total / 2**30:.1f} GB）。See-through を実行しています…"
                    if free < 7 * 2**30:
                        head += "\n注意: VRAM の空きが 7GB 未満です。See-through はピーク約6.7GB 使うため、失敗するかもしれません。"
                    _log(head)
                    yield gr.update(), head, gr.update()
                    folder = None
                    for kind, val in seethrough_runner.run(
                        st_dir_value, img, name or "chara", should_stop=lambda: shared.state.interrupted,
                    ):
                        if kind == "log":
                            yield gr.update(), head + "\n" + val, gr.update()
                        else:
                            folder = val
                    msg = f"レイヤー分けが完了しました: {folder}\n（Forge のモデルは次の生成で自動的に読み込み直されます）"
                    _log(msg)
                    yield folder, msg, gr.update()
                except Exception as e:
                    traceback.print_exc()
                    yield gr.update(), f"エラー: {e}", gr.update()
                finally:
                    shared.state.end()

        image.change(fn=do_load_info, inputs=[image], outputs=[base_prompt, negative_prompt])
        image.change(fn=do_find, inputs=[image, st_dir], outputs=[seethrough_path, st_log])
        st_find_btn.click(fn=do_find, inputs=[image, st_dir], outputs=[seethrough_path, st_log])
        st_split_btn.click(fn=do_split, inputs=[image, source_name, st_dir, st_auto_transparent], outputs=[seethrough_path, st_log, image])
        transparent_btn.click(fn=do_transparent, inputs=[image], outputs=[image, status])
        load_info.click(fn=do_load_info, inputs=[image], outputs=[base_prompt, negative_prompt])
        preview_btn.click(fn=do_preview, inputs=common_inputs, outputs=[preview_img, status])
        generate_btn.click(fn=do_generate, inputs=common_inputs + gen_inputs, outputs=[gallery, status, zip_file])
        stop_btn.click(fn=lambda: shared.state.interrupt(), inputs=[], outputs=[])

    return [(tab, "Hagoromo Diff", "hagoromo_diff")]


script_callbacks.on_ui_tabs(on_ui_tabs)
