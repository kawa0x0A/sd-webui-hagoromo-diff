# Hagoromo Diff

立ち絵1枚から、ノベルゲーム用の**表情差分**と**衣装差分**をまとめて作る、[Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) 用の拡張機能です。
差分は元の立ち絵と1ピクセル単位で位置がそろい、差分パーツの画像と座標を書いた `manifest.json` も出力するので、ゲームエンジンでそのまま重ねて使えます。

> **English summary:** A Forge Neo extension that generates expression and outfit variants from a single character sprite for visual novels. It detects the face and clothes, inpaints only those regions, and exports pixel-aligned full images, cropped part images and a `manifest.json` with coordinates. An optional mode uses [See-through](https://github.com/shitagaki-lab/see-through) layer decomposition so that bangs stay identical across expressions.

![元の立ち絵と、生成した表情差分](docs/images/expressions.webp)

*オリジナルのキャラクターの立ち絵（左上）から、See-through レイヤーモードで作った表情差分。前髪はすべての表情で同じです（モデル: Anima、Denoising は laugh のみ 0.6、ほかは 0.5）。*

## できること

- **表情差分**：顔を自動で検出し、顔全体・目と眉・口のどれかだけを描き直します（目パチ・口パク用の差分も作れます）
- **衣装差分**：服を自動で検出して描き直します。顔は描き直さないので、表情パーツはどの衣装にも重ねられます
- **組み合わせ**：衣装×表情の組み合わせ画像を、追加の生成なしで合成します
- **エンジン向けの出力**：全身の差分画像、変わった部分だけの透過パーツ、座標と描画順を書いた `manifest.json`
- **See-through レイヤーモード（任意）**：立ち絵を前髪とそれ以外に分け、前髪を全表情で完全にそろえます。背景の透過もボタン1つでできます

## 動作環境

- Stable Diffusion WebUI Forge - Neo（Gradio 4 系）。A1111 や旧 Forge では試していません
- Windows または Linux（See-through 関係のツールは、Windows 用のバッチファイルと Linux 用のシェルスクリプトがあります）
- See-through レイヤーモードを使う場合: NVIDIA GPU（VRAM 8GB 以上）、Git、Python 3.12（Linux では uv でも可）

作者の環境（RTX 4060 Laptop 8GB、Forge Neo、モデルは Anima）で動作を確認しています。

## インストール

Forge の **Extensions → Install from URL** に次の URL を入れてインストールし、WebUI を再起動します。

```
https://github.com/kawa0x0A/sd-webui-hagoromo-diff
```

または、`extensions` フォルダで次を実行します。

```
git clone https://github.com/kawa0x0A/sd-webui-hagoromo-diff
```

「Hagoromo Diff」タブが追加されます。Forge Neo に最初から入っているライブラリ（onnxruntime / transformers / OpenCV）だけで動くので、追加のインストールは不要です。モデルは初回に `models/hagoromo_diff/` へ自動でダウンロードされます（[使うモデル](#使うモデルとライセンス)）。

## 使い方

1. 立ち絵を入れます。SD で生成した PNG なら、プロンプトが自動で読み込まれます
2. 表情リスト・衣装リストを編集します（1行に1つ。`#` で始まる行はコメント）

   ```
   名前|プロンプト|範囲|Denoising
   smile|smile, happy, closed mouth|face
   eyes_closed|closed eyes|eyes|0.7    ← 目パチ用
   mouth_open|open mouth|mouth         ← 口パク用
   ```

   - 範囲は `face`（顔全体）・`eyes`（目と眉）・`mouth`（口）
   - Denoising は省略でき、省略した行はスライダーの値を使います
   - 衣装は `名前|プロンプト|Denoising` です
3. 「マスクを確認」で描き直す範囲を確かめます（赤＝表情、青＝衣装、黄枠＝検出した顔）。ずれていたら、スライダーで調整するか、手動マスク（白＝描き直す）を指定します
4. 「差分を生成」を押します

### 調整のコツ

- **生成設定**は、既定で画面左上の UI Preset（anima / xl / flux など）の img2img 設定（Sampler・Schedule・Steps・CFG・Shift）を使います。モデルと合わない設定だと、プロンプトがほとんど効かなくなります（例: Anima で DPM++ 2M / CFG 6 だと表情がほぼ変わりませんでした）。使った設定はログの1行目に出ます
- **表情**は Denoising 0.4〜0.6 が目安です。別人になるなら下げ、変わらないなら上げます。目を閉じるような大きな変化は 0.7 前後が必要でした（Anima の場合）
- **衣装**は Denoising 0.75〜0.9 が目安です。形が大きく違う服は、手動マスクで範囲を広げます
- **顔にかかった髪**は、既定で「目と眉の周り以外は描き直さない」設定です。前髪の下の眉や目は表情に欠かせないため、その周りの髪だけは描き直します。前髪を完全にそろえたい場合は See-through レイヤーモードを使ってください
- **Seed** は全差分で共通です。気に入らない差分は、その行だけ残して別の Seed で作り直してください
- **描き直す解像度**は、SDXL 系なら 1024×1024、SD1.5 なら 512×512 が目安です

## See-through レイヤーモード（前髪を全表情でそろえる）

通常モードでは、前髪が眉や目にかかっていると、表情を変えるときに前髪も一緒に描き直されます。
[See-through](https://github.com/shitagaki-lab/see-through)（アニメ立ち絵をレイヤーに分解する研究プロジェクト、SIGGRAPH 2026）を使うと、次のように作れます。

1. 立ち絵を「前髪」と「それ以外」に分ける。前髪の下の眉やおでこは、See-through が描き足して補完する
2. 前髪を外した絵に、表情・衣装差分を作る
3. 最後に前髪を重ねる

![See-through レイヤーモードの重ね方](docs/images/layers.webp)

*前髪を外した土台（①）に表情パーツ（②）を重ね、その上に前髪（③）と、描き直していない部分を元の立ち絵で覆う復元レイヤー（④）を重ねて完成させます。*

### 準備（初回だけ）

`tools\setup_seethrough.bat` を実行すると、See-through を Forge とは別の Python 環境に導入します（Git と Python 3.12 が必要。ダウンロード量は約8GB、モデルは初回の分解時にさらに約5GB）。

```
tools\setup_seethrough.bat [導入先]        （省略時は %USERPROFILE%\SeeThrough）
```

導入先は、環境変数 `HAGOROMO_SEETHROUGH_DIR` → `%USERPROFILE%\SeeThrough` → `C:\SeeThrough` → `D:\SeeThrough` の順に自動で探します。

#### Linux の場合

`tools/setup_seethrough.sh` で導入します（Git と、uv または Python 3.12 が必要）。

```
bash tools/setup_seethrough.sh [導入先]        （省略時は ~/SeeThrough）
```

uv があるときは、Python 3.12 本体も導入先の中（`python/`）に置きます。導入先は、環境変数 `HAGOROMO_SEETHROUGH_DIR` → `~/SeeThrough` → `/seethrough` の順に自動で探します。venv と assets にシンボリックリンクを使うので、導入先は ext4 などのシンボリックリンクを作れるフォルダにしてください。

Forge を Docker で動かしている場合は、導入先をホストのフォルダに作り、Forge のコンテナに `/seethrough` としてマウントします。導入も同じパスにマウントした別のコンテナで行うと、venv の Python のパスがそろうので、Forge のコンテナからそのまま使えます。

```
docker run --rm -v <ホストの導入先>:/seethrough -v <この拡張機能>/tools:/tools:ro \
  ghcr.io/astral-sh/uv:python3.12-bookworm bash /tools/setup_seethrough.sh /seethrough
```

### 使い方

1. 立ち絵を入れ、「See-through レイヤー」欄の **「レイヤー分け」** を押します
   - 背景が塗られた立ち絵は、先に背景を透過してから分解します（既定でオン）。透過しないと、髪の毛先などに背景の色が残ります。透過だけを行う「背景を透過」ボタンもあります
   - Forge のモデルをいったん GPU から外して VRAM を空けてから、See-through を実行します。Forge を閉じる必要はなく、モデルは次の生成で自動的に読み込み直されます
   - VRAM 8GB のノート PC で約20分かかります（ピーク約6.7GB）。1枚の立ち絵につき1回だけで済みます
   - 完了すると、結果のフォルダが自動で入ります。次からは、同じ立ち絵を入れるだけで分解済みの結果が自動で使われます
2. いつもどおり「マスクを確認」→「差分を生成」

Forge を起動したままでは VRAM が足りない場合は、Forge を停止して、立ち絵の PNG を `tools\seethrough_decompose.bat` にドラッグ＆ドロップしてください（Linux では `bash tools/seethrough_decompose.sh 立ち絵.png`）。結果は同じ場所に保存され、Forge で同じ立ち絵を入れると自動で認識されます。

### 通常モードとの違い

- **マスク**：See-through のパーツの形から作ります。`face` はあごの近くを描き直さないので、手などが描き足されにくくなります
- **衣装**：See-through の上着・ボトムスなどのレイヤーを使います（See-through には体の肌のパーツがないため、肩や胸元の肌も上着の範囲に入ります）
- **ネガティブプロンプト**：前髪のないおでこに髪が描き足されないよう、`bangs, hair on forehead, hair over eyes, hands` を自動で足します
- **See-through にないパーツ**：動物の耳（ケモ耳・ウマ耳など）、髪飾り、三つ編みなどは分解で消えるため、描き直す範囲の外側は元の立ち絵で覆う「復元レイヤー」を一番上に重ねます
- **無表情**：元の立ち絵の顔を `neutral` という表情パーツとして書き出し、`base.png` もそれで作ります
- See-through の鼻のレイヤーは、小さなハイライトが白い塊として描かれることが多いので、土台には使いません

## 出力

Forge の出力フォルダの `hagoromo_diff/<日時>_<キャラ名>/` に保存されます（同じ内容の zip も作ります）。

```
base.png                          基準の立ち絵
expressions/<名前>.png             表情差分（全身、元と同じサイズ）
outfits/<名前>.png                 衣装差分（全身）
parts/expression_<名前>.png        表情パーツ（変わった部分だけを切り出した透過 PNG）
parts/outfit_<名前>.png            衣装パーツ
combinations/<衣装>__<表情>.png     衣装×表情の組み合わせ
manifest.json

# See-through レイヤーモードのときだけ
layers/under.png                  前髪より下（表情パーツはこの上に重ねる）
layers/front_hair.png             前髪
layers/restore.png                復元レイヤー（一番上）
outfits/under/<名前>.png           衣装差分の前髪なし版
parts/expression_neutral.png      元の立ち絵の顔
```

### manifest.json

```json
{
  "format": "hagoromo-diff",
  "version": 2,
  "width": 1024, "height": 1536,
  "base": "base.png",
  "seed": 12345,
  "layers": {
    "mode": "seethrough",
    "under": "layers/under.png",
    "over": ["layers/front_hair.png", "layers/restore.png"]
  },
  "expressions": [
    {
      "name": "smile", "region": "face", "prompt": "...", "denoise": 0.5,
      "full": "expressions/smile.png",
      "part": { "file": "parts/expression_smile.png", "x": 340, "y": 180, "w": 160, "h": 170 }
    }
  ],
  "outfits": [ { "name": "casual", "full": "outfits/casual.png", "under": "outfits/under/casual.png", "part": { } } ],
  "combinations": [ { "outfit": "casual", "expression": "smile", "file": "combinations/casual__smile.png" } ]
}
```

`layers` は See-through レイヤーモードのときだけ入ります（そのときの `version` は 2、通常モードは 1）。

### ゲームエンジンでの重ね方

通常モード:

```
描画(base.png または outfits/<衣装>.png)
描画(parts/expression_<表情>.png, part.x, part.y)     // 通常のアルファブレンド
```

See-through レイヤーモード:

```
描画(layers/under.png または outfits/under/<衣装>.png)
描画(parts/expression_<表情>.png, part.x, part.y)     // 無表情なら expression_neutral
描画(layers/front_hair.png)
描画(layers/restore.png)
```

表情パーツはマスクの外側に向かってなめらかに透明になっているので、上に重ねるだけで `expressions/<表情>.png` と同じ見た目になります。
復元レイヤーはその回に描き直した範囲から作られるので、差分を別の回に追加で作った場合は、その回の `restore.png` を使ってください。

## 使うモデルとライセンス

この拡張機能のコードは MIT ライセンスです。実行時に次のモデルをダウンロードして使います。それぞれのライセンスに従ってください。

| 用途 | モデル | ライセンス |
|---|---|---|
| 顔の検出（標準） | [deepghs/anime_face_detection](https://huggingface.co/deepghs/anime_face_detection)（face_detect_v1.4_s） | MIT |
| 顔の検出（予備、ultralytics が必要） | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer)（face_yolov8n） | Apache-2.0 |
| 顔の検出（予備、OpenCV 4 が必要） | [nagadomi/lbpcascade_animeface](https://github.com/nagadomi/lbpcascade_animeface) | 明記なし |
| 服・髪の検出 | [mattmdjaga/segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes) | other（モデルカードと学習データ ATR の条件を確認してください） |
| 背景の透過 | [skytnt/anime-seg](https://huggingface.co/skytnt/anime-seg)（isnetis） | Apache-2.0 |
| レイヤー分解（任意） | [shitagaki-lab/see-through](https://github.com/shitagaki-lab/see-through) | コード Apache-2.0、モデル OpenRAIL++ |

生成した画像の扱いは、使った Stable Diffusion のモデルのライセンスにも従います。既存作品のキャラクターの立ち絵を使う場合は、その作品の権利にも注意してください。

## 制限

- 1枚の画像につき、キャラクターは1人を想定しています（一番大きい顔を使います）
- 顔が小さすぎる・横顔・髪で大きく隠れている場合は、顔を検出できないことがあります。そのときは手動マスクを使ってください
- 服の検出（SegFormer）は実写の人物で学習されたモデルなので、絵柄によってはうまく検出できません
- 背景が塗られた立ち絵では、透過しても髪の毛先にごくわずかに背景の色が残ることがあります。背景透過の PNG で用意すると確実です
- See-through レイヤーモードで重ね直した前髪は、元の立ち絵より少し薄く透けることがあります
- ControlNet との連携はまだありません

## 画像について

README の画像は、作者が生成したオリジナルのキャラクターです。

## 開発

WebUI なしで動くテストがあります（numpy / pillow / opencv-python が必要）。

```
python tests/test_offline.py
```

## ライセンス

[MIT](LICENSE)
