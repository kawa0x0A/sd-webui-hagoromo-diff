"""WebUI (Forge Neo) の img2img インペイントを呼び出す部分。"""

from __future__ import annotations

import dataclasses
import inspect
import threading
from dataclasses import dataclass

from PIL import Image

_fallback_lock = threading.Lock()


@dataclass
class GenSettings:
    sampler: str = "Euler a"
    scheduler: str = "Automatic"
    steps: int = 24
    cfg_scale: float = 6.0
    width: int = 1024
    height: int = 1024
    padding: int = 48
    shift: float | None = None  # Distilled CFG / Shift（Flux・Anima・Wan など）。None ならモデルの既定値
    use_preset: bool = True


def resolve_settings(s: GenSettings):
    """UI プリセット（anima / xl / flux など）の img2img 設定で上書きする。

    モデルごとに相性のいいサンプラーや CFG が大きく違うため（たとえば Anima で
    DPM++ 2M / CFG 6 を使うと表情がほとんど変わらない）、既定ではプリセットに合わせる。
    戻り値: (GenSettings, 説明文)
    """
    try:
        from modules import shared
        opts = shared.opts
        preset = getattr(opts, "forge_preset", None)
    except Exception:
        opts, preset = None, None

    if s.use_preset and opts is not None and preset:
        def get(key, default):
            v = getattr(opts, f"{preset}_{key}", None)
            return default if v in (None, "") else v

        s = GenSettings(
            sampler=get("i2i_sampler", s.sampler),
            scheduler=get("i2i_scheduler", s.scheduler),
            steps=int(get("i2i_step", s.steps)),
            cfg_scale=float(get("i2i_cfg", s.cfg_scale)),
            width=s.width,
            height=s.height,
            padding=s.padding,
            shift=(lambda v: None if v is None else float(v))(getattr(opts, f"{preset}_i2i_dcfg", None)),
            use_preset=True,
        )
        src = f"UIプリセット「{preset}」の img2img 設定"
    else:
        src = "手動設定"
    shift = "モデル既定" if s.shift is None else f"{s.shift:g}"
    desc = f"{src}: {s.sampler} / {s.scheduler} / {s.steps} steps / CFG {s.cfg_scale:g} / Shift・Distilled CFG {shift}"
    return s, desc


def list_samplers():
    try:
        from modules import sd_samplers
        if hasattr(sd_samplers, "visible_sampler_names"):
            return list(sd_samplers.visible_sampler_names())
        return [s.name for s in sd_samplers.visible_samplers()]
    except Exception:
        return ["Euler a", "Euler", "DPM++ 2M"]


def list_schedulers():
    try:
        from modules import sd_schedulers
        return [s.label for s in sd_schedulers.schedulers]
    except Exception:
        return ["Automatic"]


def queue_lock():
    try:
        from modules.call_queue import queue_lock as lock
        return lock
    except Exception:
        return _fallback_lock


def _run_on_main_thread(fn, *args):
    # Forge は GPU 処理をメインスレッドで実行する仕組みを持っている
    try:
        from modules_forge import main_thread
    except Exception:
        return fn(*args)
    result = main_thread.run_and_wait_result(fn, *args)
    if result is None:
        # main_thread は例外を握りつぶして None を返すので、ここで投げ直す
        err = getattr(main_thread, "last_exception", None)
        raise RuntimeError(f"生成に失敗しました: {err}" if err else "生成に失敗しました（コンソールを確認してください）")
    return result


def _free_vram_inner():
    import gc

    import torch

    try:
        from backend import memory_management as mm
        mm.unload_all_models()  # モデルを CPU 側へ移す。次の生成で自動的に GPU に戻る
        mm.soft_empty_cache(force=True)
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        return free, total
    return 0, 0


def free_vram():
    """Forge がGPUに載せているモデルを外して VRAM を空ける。(空き, 全体) をバイトで返す。"""
    try:
        from modules_forge import main_thread
    except Exception:
        return _free_vram_inner()
    res = main_thread.run_and_wait_result(_free_vram_inner)
    if res is None:
        err = getattr(main_thread, "last_exception", None)
        raise RuntimeError(f"VRAM を空けられませんでした: {err}")
    return res


def _accepted_kwargs(cls):
    if dataclasses.is_dataclass(cls):
        return {f.name for f in dataclasses.fields(cls)}
    try:
        return set(inspect.signature(cls.__init__).parameters)
    except Exception:
        return None


def _inpaint_inner(image, mask, prompt, negative, seed, denoise, s: GenSettings):
    from modules import processing, shared

    cls = processing.StableDiffusionProcessingImg2Img
    kw = dict(
        outpath_samples=getattr(shared.opts, "outdir_img2img_samples", "") or "outputs",
        outpath_grids=getattr(shared.opts, "outdir_img2img_grids", "") or "outputs",
        prompt=prompt,
        negative_prompt=negative,
        init_images=[image],
        mask=mask,
        mask_blur=0,
        mask_blur_x=0,
        mask_blur_y=0,
        inpainting_fill=1,  # original
        inpaint_full_res=True,  # only masked
        inpaint_full_res_padding=int(s.padding),
        inpainting_mask_invert=0,
        resize_mode=0,
        denoising_strength=float(denoise),
        steps=int(s.steps),
        cfg_scale=float(s.cfg_scale),
        width=int(s.width),
        height=int(s.height),
        seed=int(seed),
        subseed=-1,
        subseed_strength=0,
        sampler_name=s.sampler,
        scheduler=s.scheduler,
        batch_size=1,
        n_iter=1,
        do_not_save_samples=True,
        do_not_save_grid=True,
    )
    if s.shift is not None:
        kw["distilled_cfg_scale"] = float(s.shift)
    names = _accepted_kwargs(cls)
    if names is not None:
        kw = {k: v for k, v in kw.items() if k in names}
    p = cls(**kw)
    # 他の拡張（ControlNet など）を巻き込まないよう、スクリプトは使わない。
    # Forge Neo の processing は p.scripts が None でも動く（すべて None チェック付き）
    p.scripts = None
    try:
        processed = processing.process_images(p)
    finally:
        try:
            p.close()
        except Exception:
            pass
    if not processed.images:
        raise RuntimeError("画像が生成されませんでした")
    out = processed.images[0]
    if not isinstance(out, Image.Image):
        out = Image.fromarray(out)
    out = out.convert("RGB")
    if out.size != image.size:
        out = out.resize(image.size, Image.LANCZOS)
    return out


def make_inpaint(settings: GenSettings):
    def inpaint(image, mask, prompt, negative, seed, denoise):
        return _run_on_main_thread(_inpaint_inner, image, mask, prompt, negative, seed, denoise, settings)
    return inpaint


def read_infotext(image):
    """PNG に埋め込まれた生成パラメータから (prompt, negative) を取り出す。"""
    if image is None:
        return None
    text = (getattr(image, "info", None) or {}).get("parameters")
    if not text:
        return None
    parse = None
    for mod in ("modules.infotext_utils", "modules.generation_parameters_copypaste"):
        try:
            parse = __import__(mod, fromlist=["parse_generation_parameters"]).parse_generation_parameters
            break
        except Exception:
            continue
    if parse is not None:
        try:
            d = parse(text)
            return d.get("Prompt", ""), d.get("Negative prompt", "")
        except Exception:
            pass
    prompt, _, rest = text.partition("\nNegative prompt:")
    negative = rest.split("\nSteps:")[0].strip() if rest else ""
    return prompt.strip(), negative
