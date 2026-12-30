"""See-through（別の Python 環境）を子プロセスとして実行し、分解済みの結果を探す。

See-through の導入先（SEETHROUGH_DIR）は次の構成を想定している:
    venv\\Scripts\\python.exe   See-through 用の Python（Linux などは venv/bin/python）
    repo\\                     shitagaki-lab/see-through のリポジトリ
    hf_cache\\                 モデルのキャッシュ（HF_HOME）
    inputs\\                   分解に渡した立ち絵（この拡張が保存する）
    output\\                   分解結果（<名前>.psd.json と <名前>\\*.png）
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import time

from PIL import Image

from . import seethrough

ENV_VAR = "HAGOROMO_SEETHROUGH_DIR"
IS_WINDOWS = os.name == "nt"
if IS_WINDOWS:
    DEFAULT_DIRS = (os.path.expanduser(os.path.join("~", "SeeThrough")), r"C:\SeeThrough", r"D:\SeeThrough")
    SPLIT_TOOL = r"tools\seethrough_decompose.bat"
else:
    # /seethrough は Docker などで導入先をマウントするときの置き場所
    DEFAULT_DIRS = (os.path.expanduser(os.path.join("~", "SeeThrough")), "/seethrough")
    SPLIT_TOOL = "tools/seethrough_decompose.sh"
SCRIPT = os.path.join("inference", "scripts", "inference_psd_quantized.py")


class RunnerError(RuntimeError):
    pass


def python_path(st_dir: str) -> str:
    """導入先の venv の Python（Windows は venv\\Scripts\\python.exe、Linux などは venv/bin/python）。"""
    if IS_WINDOWS:
        return os.path.join(st_dir, "venv", "Scripts", "python.exe")
    return os.path.join(st_dir, "venv", "bin", "python")


def default_dir() -> str:
    """See-through の導入先を探す（環境変数 HAGOROMO_SEETHROUGH_DIR → DEFAULT_DIRS の順）。

    Windows: ~\\SeeThrough → C:\\SeeThrough → D:\\SeeThrough
    Linux など: ~/SeeThrough → /seethrough
    """
    cands = [os.environ.get(ENV_VAR, "")] + list(DEFAULT_DIRS)
    for d in cands:
        if d and os.path.exists(python_path(d)):
            return d
    return ""


def check_dir(st_dir: str):
    st_dir = (st_dir or "").strip().strip('"')
    py = python_path(st_dir)
    repo = os.path.join(st_dir, "repo")
    if not st_dir or not os.path.exists(py):
        raise RunnerError(f"See-through の Python 環境が見つかりません: {py}")
    if not os.path.exists(os.path.join(repo, SCRIPT)):
        raise RunnerError(f"See-through のリポジトリが見つかりません: {repo}")
    return st_dir, py, repo


def output_dir(st_dir: str) -> str:
    return os.path.join(st_dir, "output")


def find_match(st_dir: str, image: Image.Image, max_diff: float = 8.0):
    """分解済みの結果から、この立ち絵と同じ画像のものを探す。見つかればレイヤーのフォルダを返す。"""
    if not st_dir or image is None:
        return None
    best = None
    for js in glob.glob(os.path.join(output_dir(st_dir), "*.psd.json")):
        folder = js[: -len(".psd.json")]
        if not os.path.exists(os.path.join(folder, "src_img.png")):
            continue
        try:
            diff = seethrough.check_same_image(folder, image)
        except Exception:
            continue
        if diff <= max_diff and (best is None or diff < best[0] or (diff == best[0] and os.path.getmtime(js) > best[2])):
            best = (diff, folder, os.path.getmtime(js))
    return best[1] if best else None


def _unique_name(st_dir: str, name: str) -> str:
    base = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_") or "chara"
    n = base
    if os.path.exists(os.path.join(output_dir(st_dir), n + ".psd.json")):
        n = f"{base}_{time.strftime('%Y%m%d-%H%M%S')}"
    return n


def run(st_dir: str, image: Image.Image, name: str, should_stop=lambda: False):
    """See-through で分解する。

    進捗として ("log", 出力の末尾) を yield し、最後に ("done", レイヤーのフォルダ) を yield する。
    失敗したら RunnerError を投げる。
    """
    st_dir, py, repo = check_dir(st_dir)
    name = _unique_name(st_dir, name)
    in_dir = os.path.join(st_dir, "inputs")
    os.makedirs(in_dir, exist_ok=True)
    src = os.path.join(in_dir, name + ".png")
    image.convert("RGBA").save(src)

    env = dict(os.environ)
    env.update({"HF_HOME": os.path.join(st_dir, "hf_cache"), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    # Forge の Python 環境の設定を See-through に持ち込まない
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    # Windows のノート PC では、既定のグループオフロードだと GPU メモリの確保に失敗したため切る
    cmd = [py, SCRIPT, "--srcp", src, "--save_dir", output_dir(st_dir), "--save_to_psd", "--no_group_offload"]

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=flags)
    lines, cur = [], b""
    last_emit = 0.0
    try:
        while True:
            if should_stop():
                proc.kill()
                raise RunnerError("中断しました")
            ch = proc.stdout.read(1)
            if not ch:
                break
            if ch in (b"\r", b"\n"):
                if cur.strip():
                    text = cur.decode("utf-8", "replace")
                    # tqdm の進捗（\r で上書きされる行）は最後の1行だけ残す
                    if ch == b"\r" and lines and lines[-1].startswith("~"):
                        lines[-1] = "~" + text
                    elif ch == b"\r":
                        lines.append("~" + text)
                    else:
                        lines.append(text)
                    lines = lines[-400:]
                cur = b""
                now = time.time()
                if now - last_emit > 1.0:
                    last_emit = now
                    yield "log", "\n".join(l.lstrip("~") for l in lines[-12:])
            else:
                cur += ch
        code = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
    tail = "\n".join(l.lstrip("~") for l in lines[-25:])
    yield "log", tail
    folder = os.path.join(output_dir(st_dir), name)
    if code != 0 or not os.path.exists(folder + ".psd.json"):
        low = tail.lower()
        oom = "out of memory" in low or "alloc_failed" in low
        hint = f"（GPU のメモリが足りませんでした。Forge を停止して {SPLIT_TOOL} で実行してください）" if oom else ""
        raise RunnerError(f"See-through が失敗しました（終了コード {code}）{hint}")
    yield "done", folder
