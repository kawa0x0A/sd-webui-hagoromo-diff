@echo off
rem See-through で立ち絵をレイヤーに分解する。
rem 使い方: 立ち絵の PNG をこのファイルにドラッグ＆ドロップする（複数可）。
rem 実行中は GPU のメモリをほぼ使い切るので、先に Forge を停止しておくこと。
rem 結果は <導入先>\output\<画像名> に保存される。Hagoromo Diff に同じ立ち絵を入れると自動で認識される。
rem 導入先は環境変数 HAGOROMO_SEETHROUGH_DIR、なければ %USERPROFILE%\SeeThrough → C:\SeeThrough → D:\SeeThrough の順に探す。
chcp 65001 >nul
setlocal

set "SEETHROUGH_DIR=%HAGOROMO_SEETHROUGH_DIR%"
if "%SEETHROUGH_DIR%"=="" if exist "%USERPROFILE%\SeeThrough\venv\Scripts\python.exe" set "SEETHROUGH_DIR=%USERPROFILE%\SeeThrough"
if "%SEETHROUGH_DIR%"=="" if exist "C:\SeeThrough\venv\Scripts\python.exe" set "SEETHROUGH_DIR=C:\SeeThrough"
if "%SEETHROUGH_DIR%"=="" if exist "D:\SeeThrough\venv\Scripts\python.exe" set "SEETHROUGH_DIR=D:\SeeThrough"
if "%SEETHROUGH_DIR%"=="" set "SEETHROUGH_DIR=%USERPROFILE%\SeeThrough"
set "HF_HOME=%SEETHROUGH_DIR%\hf_cache"
set "PYTHONUTF8=1"
set "PY=%SEETHROUGH_DIR%\venv\Scripts\python.exe"

if not exist "%PY%" (
  echo See-through の Python 環境が見つかりません: %PY%
  echo tools\setup_seethrough.bat で導入するか、環境変数 HAGOROMO_SEETHROUGH_DIR に導入先を設定してください。
  pause
  exit /b 1
)
if "%~1"=="" (
  echo 立ち絵の PNG をこのファイルにドラッグ＆ドロップしてください。
  pause
  exit /b 1
)

pushd "%SEETHROUGH_DIR%\repo"
:loop
if "%~1"=="" goto done
echo.
echo === %~nx1 を分解しています（VRAM 8GB のノートPCで約20分かかります）===
"%PY%" inference\scripts\inference_psd_quantized.py --srcp "%~f1" --save_dir "%SEETHROUGH_DIR%\output" --save_to_psd --no_group_offload
if errorlevel 1 (
  echo 失敗しました: %~nx1
) else (
  echo 完了しました: %SEETHROUGH_DIR%\output\%~n1
)
shift
goto loop

:done
popd
echo.
pause
