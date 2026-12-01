@echo off
rem See-through（https://github.com/shitagaki-lab/see-through）を、Forge とは別の Python 環境に導入する。
rem 使い方: setup_seethrough.bat [導入先]   （省略時は %USERPROFILE%\SeeThrough）
rem 必要なもの: Git、Python 3.12（py ランチャー）、NVIDIA GPU（CUDA 12.8 対応ドライバー）
rem ダウンロード量: PyTorch など約8GB。モデル（約5GB）は初回の分解時に自動でダウンロードされる。
chcp 65001 >nul
setlocal

set "DEST=%~1"
if "%DEST%"=="" set "DEST=%USERPROFILE%\SeeThrough"
echo See-through を %DEST% に導入します。
echo.

where git >nul 2>nul || (echo Git が見つかりません。https://git-scm.com/ から導入してください。& goto fail)
py -3.12 --version >nul 2>nul || (echo Python 3.12 が見つかりません。https://www.python.org/ から導入してください。& goto fail)

if not exist "%DEST%" mkdir "%DEST%" || goto fail

if not exist "%DEST%\repo\.git" (
  echo === See-through のリポジトリを取得しています ===
  git clone --depth 1 https://github.com/shitagaki-lab/see-through.git "%DEST%\repo" || goto fail
)
if not exist "%DEST%\repo\assets" (
  rem README ではシンボリックリンクを作るが、Windows では権限が要るのでコピーする
  xcopy /e /i /q "%DEST%\repo\common\assets" "%DEST%\repo\assets" >nul || goto fail
)

if not exist "%DEST%\venv\Scripts\python.exe" (
  echo === Python 環境を作っています ===
  py -3.12 -m venv "%DEST%\venv" || goto fail
)
set "PY=%DEST%\venv\Scripts\python.exe"

echo === PyTorch（CUDA 12.8）を導入しています（約3.5GB）===
"%PY%" -m pip install --upgrade pip || goto fail
"%PY%" -m pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128 || goto fail

echo === See-through の依存ライブラリを導入しています ===
pushd "%DEST%\repo"
"%PY%" -m pip install -r requirements.txt || (popd & goto fail)
rem VRAM 8GB 向けの量子化版で使う
"%PY%" -m pip install -r requirements-inference-bnb.txt || (popd & goto fail)
popd

"%PY%" -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

echo.
echo 導入が完了しました: %DEST%
echo Hagoromo Diff の「See-through の導入先」に %DEST% を入力してください
echo （%USERPROFILE%\SeeThrough、C:\SeeThrough、D:\SeeThrough なら自動で見つかります）。
pause
exit /b 0

:fail
echo.
echo 導入に失敗しました。上のメッセージを確認してください。
pause
exit /b 1
