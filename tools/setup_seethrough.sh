#!/usr/bin/env bash
# See-through（https://github.com/shitagaki-lab/see-through）を、Forge とは別の Python 環境に導入する（Linux 用）。
# 使い方: bash tools/setup_seethrough.sh [導入先]
#   導入先を省略すると、環境変数 HAGOROMO_SEETHROUGH_DIR、なければ ~/SeeThrough に導入する。
# 必要なもの: Git、uv（推奨）または Python 3.12、NVIDIA GPU（CUDA 12.8 対応ドライバー）
# ダウンロード量: PyTorch など約8GB。モデル（約5GB）は初回の分解時に自動でダウンロードされる。
#
# uv があるときは、Python 3.12 本体も導入先の中（python/）に置く。
# 導入先を Docker コンテナにマウントして使う場合も、同じパスにマウントすれば、
# 導入に使ったコンテナと Forge のコンテナのどちらからでも venv がそのまま動く。
set -Eeuo pipefail

DEST="${1:-${HAGOROMO_SEETHROUGH_DIR:-$HOME/SeeThrough}}"
DEST="${DEST%/}"

fail() {
  echo
  echo "導入に失敗しました: $*" >&2
  exit 1
}
trap 'fail "上のメッセージを確認してください（${BASH_SOURCE[0]}:${LINENO}）"' ERR

echo "See-through を $DEST に導入します。"
echo

command -v git >/dev/null 2>&1 || fail "Git が見つかりません（Ubuntu: sudo apt install git）"

# NTFS などファイルの持ち主を正しく扱えないフォルダや、Docker でマウントしたフォルダでは、
# git が「dubious ownership」で止まる（uv が git+https の依存を取得するときも同じ）。
# この導入の間だけ、すべてのフォルダを信頼する。
# GIT_CONFIG_COUNT などの環境変数は、ローカルの clone（uv がキャッシュから取り出すとき）で
# git が子プロセスに渡さないため効かない。一時的なグローバル設定ファイルを使う（元の ~/.gitconfig も読み込む）
GIT_TMP_CONFIG="$(mktemp)"
printf '[safe]\n\tdirectory = *\n[include]\n\tpath = ~/.gitconfig\n' > "$GIT_TMP_CONFIG"
export GIT_CONFIG_GLOBAL="$GIT_TMP_CONFIG"
trap 'rm -f "$GIT_TMP_CONFIG"' EXIT

mkdir -p "$DEST"

# venv と assets はシンボリックリンクを使う。作れないファイルシステムでは先に止める
if ! ln -sfn . "$DEST/.symlink_test" 2>/dev/null; then
  fail "$DEST にはシンボリックリンクを作れません。ext4 などのフォルダを導入先にしてください"
fi
rm -f "$DEST/.symlink_test"

if [ ! -d "$DEST/repo/.git" ]; then
  echo "=== See-through のリポジトリを取得しています ==="
  git clone --depth 1 https://github.com/shitagaki-lab/see-through.git "$DEST/repo"
fi
if [ ! -e "$DEST/repo/assets" ]; then
  ln -s common/assets "$DEST/repo/assets"
fi

PY="$DEST/venv/bin/python"
if command -v uv >/dev/null 2>&1; then
  export UV_PYTHON_INSTALL_DIR="$DEST/python"
  export UV_CACHE_DIR="$DEST/uv-cache"
  export UV_LINK_MODE=copy
  if [ ! -x "$PY" ]; then
    echo "=== Python 3.12 の環境を作っています（uv）==="
    uv python install 3.12
    uv venv --python 3.12 "$DEST/venv"
  fi
  pip_install() { uv pip install --python "$PY" "$@"; }
else
  if [ ! -x "$PY" ]; then
    command -v python3.12 >/dev/null 2>&1 || fail "uv も Python 3.12 も見つかりません（uv: https://docs.astral.sh/uv/）"
    echo "=== Python 3.12 の環境を作っています ==="
    python3.12 -m venv "$DEST/venv"
  fi
  "$PY" -m pip install --upgrade pip
  pip_install() { "$PY" -m pip install "$@"; }
fi

echo "=== PyTorch（CUDA 12.8）を導入しています（約3.5GB）==="
pip_install torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128

echo "=== See-through の依存ライブラリを導入しています ==="
# requirements.txt の -e ./common などは repo からの相対パスなので、repo で実行する
cd "$DEST/repo"
pip_install -r requirements.txt
# VRAM 8GB 向けの量子化版で使う
pip_install -r requirements-inference-bnb.txt
cd - >/dev/null

# requirements.txt の opencv-python は libGL などの画面用ライブラリが要る。
# サーバーや Docker コンテナには無いことが多いので、同じ版の headless 版に入れ替える（cv2 の使い方は同じ）
CV_VER="$("$PY" -c 'import importlib.metadata as m; print(m.version("opencv-python"))' 2>/dev/null || true)"
if [ -n "$CV_VER" ]; then
  echo "=== OpenCV を headless 版（$CV_VER）に入れ替えています ==="
  if command -v uv >/dev/null 2>&1; then
    uv pip uninstall --python "$PY" opencv-python
  else
    "$PY" -m pip uninstall -y opencv-python
  fi
  pip_install "opencv-python-headless==$CV_VER"
fi

"$PY" -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

echo
echo "導入が完了しました: $DEST"
echo "Hagoromo Diff の「See-through の導入先」に $DEST を入力してください"
echo "（環境変数 HAGOROMO_SEETHROUGH_DIR、~/SeeThrough、/seethrough なら自動で見つかります）。"
