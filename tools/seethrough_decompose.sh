#!/usr/bin/env bash
# See-through で立ち絵をレイヤーに分解する（Linux 用）。
# 使い方: bash tools/seethrough_decompose.sh 立ち絵.png [立ち絵2.png ...]
# 実行中は GPU のメモリをほぼ使い切るので、先に Forge を停止しておくこと。
# 結果は <導入先>/output/<画像名> に保存される。Hagoromo Diff に同じ立ち絵を入れると自動で認識される。
# 導入先は環境変数 HAGOROMO_SEETHROUGH_DIR、なければ ~/SeeThrough → /seethrough の順に探す。
set -uo pipefail

SEETHROUGH_DIR="${HAGOROMO_SEETHROUGH_DIR:-}"
if [ -z "$SEETHROUGH_DIR" ]; then
  for d in "$HOME/SeeThrough" /seethrough; do
    if [ -x "$d/venv/bin/python" ]; then SEETHROUGH_DIR="$d"; break; fi
  done
fi
SEETHROUGH_DIR="${SEETHROUGH_DIR:-$HOME/SeeThrough}"
PY="$SEETHROUGH_DIR/venv/bin/python"

if [ ! -x "$PY" ]; then
  echo "See-through の Python 環境が見つかりません: $PY" >&2
  echo "tools/setup_seethrough.sh で導入するか、環境変数 HAGOROMO_SEETHROUGH_DIR に導入先を設定してください。" >&2
  exit 1
fi
if [ "$#" -eq 0 ]; then
  echo "使い方: $0 立ち絵.png [立ち絵2.png ...]" >&2
  exit 1
fi

export HF_HOME="$SEETHROUGH_DIR/hf_cache"
export PYTHONUTF8=1

status=0
for src in "$@"; do
  src="$(realpath "$src")"
  name="$(basename "${src%.*}")"
  echo
  echo "=== $(basename "$src") を分解しています ==="
  if (cd "$SEETHROUGH_DIR/repo" && "$PY" inference/scripts/inference_psd_quantized.py \
        --srcp "$src" --save_dir "$SEETHROUGH_DIR/output" --save_to_psd --no_group_offload); then
    echo "完了しました: $SEETHROUGH_DIR/output/$name"
  else
    echo "失敗しました: $(basename "$src")" >&2
    status=1
  fi
done
exit $status
