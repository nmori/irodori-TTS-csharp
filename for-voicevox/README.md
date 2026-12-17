# VOICEVOX から Irodori-TTS を使う（VVPP）

`irodori-tts-server` を **VOICEVOX ENGINE 互換**で起動し、VOICEVOX のエディタに「Irodori-TTS」というエンジンとして追加します。
VOICEVOX 公式のエンジンではありません（VOICEVOX の「マルチエンジン」機能で読み込む、別のエンジンです）。

```text
for-voicevox/
  engine_manifest.json            VVPP のマニフェスト（名前・UUID・起動コマンド・ポート・対応機能）
  engine_manifest_assets/         アイコン・利用規約・更新履歴（dependency_licenses.json はビルド時に作る）
  package/                        VVPP に入れる README.txt と、VOICEVOX 用の「キャラクター作成.cmd」
  build-vvpp.ps1                  VVPP を作るスクリプト
```

マニフェストと付属ファイルはサーバーにも埋め込まれ、`GET /engine_manifest` はそこから答えます（`src/IrodoriTts.Server/Voicevox/`）。

## VVPP を作る

```powershell
pwsh for-voicevox\build-vvpp.ps1        # → out\voicevox\Irodori-TTS-<版>.vvpp（約 155 MB）
```

1. サーバーを win-x64 の自己完結型で発行します（LibTorch は CPU 版を同梱。[配布用の発行](../README.md#配布用の発行cpu-版を同梱しcuda-版は必要な-pc-だけが取得) と同じ）
2. `engine_manifest.json`（`version` はリポジトリの `Directory.Build.props` に合わせる）と `engine_manifest_assets` を入れます
3. 同梱するライセンス本文（`license\*.txt`）から `dependency_licenses.json` を作ります
4. ZIP にまとめ、拡張子を `.vvpp` にします

`-SkipPublish` で発行を省き、`out\voicevox\engine` をそのまま詰め直せます。モデルは同梱しません（初回に Hugging Face から取得）。

## 入れる・使う

1. VOICEVOX（0.14 以降）の「設定 → オプション → 高度な設定」で「マルチエンジン機能」をオンにします（既定はオフで、オフのままでは VVPP を入れられません）
2. `.vvpp` をダブルクリックするか、「エンジン → マルチエンジンの管理 → 追加 → VVPP ファイル」で読み込みます
3. VOICEVOX を再起動すると、話者一覧に「女声1〜6」「男声1〜4」が加わります（声フォルダの声。下記）
4. 1 つの声に、使うモデルの違う 3 つのスタイルがあります

| スタイル | モデル | 読み込み | 向いていること |
| --- | --- | --- | --- |
| `v4` | Irodori-TTS v4.1-Small（CPU モードでは v4.1-Small-MF） | エンジンの起動時 | すぐ使える。既定 |
| `v5` | Irodori-TTS v5-Small（int8 量子化版、約 1.4 GB） | 初めて使うとき（ダウンロード） | 読みの正確さ・声の再現が最も良い。CPU では遅い |
| `v5 高速` | Irodori-TTS v5-Small-MF（MeanFlow 蒸留版） | 初めて使うとき（ダウンロード） | v5 を 4 ステップで。速い |

- 初回は v4 のモデル（約 3 GB）とコーデック（約 430 MB）をダウンロードします。エンジンは先にポートを開けて VOICEVOX に応答し、
  モデルは裏で読み込みます。最初の音声だけ、読み込みが終わるまで待ちます（VOICEVOX は約 100 秒でエンジンの起動を諦めるため）
- **CPU / GPU モード**は VOICEVOX の「設定 → オプション → エンジン」のエンジンモードで切り替えます（VOICEVOX は GPU モードのとき `--use_gpu` を付けて起動します）。
  - CPU モード（VOICEVOX の既定）: CPU だけで動き、v4 は MeanFlow 版（4 ステップ）を使います。何もダウンロードしません（GPU 用のもの）
  - GPU モード: サーバー単体と同じ自動選択です。NVIDIA の GPU では初回に CUDA 版の LibTorch（約 2.7 GB）を取得し、
    AMD / Intel Arc などの単体 GPU では ONNX 版のモデル（約 3 GB）を取得して WebGPU で動かします（v5 は TorchSharp のみ）
- 目安（i7-13700H、CPU モード）: v4（MeanFlow）は 4.5 秒の音声に約 3.8 秒、v5 は 2 秒の音声に約 15 秒。
  CPU では v4 か v5 高速がおすすめです
- 同じ文・同じスタイルなら同じ音声になります（シードを文とスタイルから決めています）。別の読み方を試したいときは、文を少し変えてください

## エンジンの設定

VOICEVOX のメニューには、エンジンが自分の項目を足す仕組みがありません。そこで、エンジンの設定画面（ブラウザーで開くページ）への
リンクを、VOICEVOX の次の 2 か所に出しています（どちらもエンジンが実際に使っているポートを指します）。

- 「ヘルプ → Irodori-TTS → 利用規約」の先頭の「エンジンの設定を開く」
- 「エンジン → マルチエンジンの管理」で Irodori-TTS を選んだときの URL

直接開くときは `http://127.0.0.1:50121/setting` です（VOICEVOX が別のポートで起動したときはそのポート）。

| 設定 | 選べるもの | 反映 |
| --- | --- | --- |
| 音の品質 | 速さ優先 / 標準 / 品質優先（ステップ数。通常のモデルは 20 / 40 / 64、MeanFlow 版は 2 / 4 / 8） | 次の合成から |
| GPU の種類（GPU モード） | 自動 / NVIDIA（CUDA）/ WebGPU（ONNX 版のモデル。v4 のみ GPU） | エンジンの再起動後 |
| 計算の精度（GPU モードの CUDA） | 自動（bf16）/ bf16 / fp32 | エンジンの再起動後 |
| CPU モードの v4 | MeanFlow 版（v4.1-Small-MF、速い）/ 通常版（v4.1-Small） | エンジンの再起動後 |

- **CPU と GPU の切り替えは VOICEVOX の設定**です（「設定 → オプション → エンジン」のエンジンモード）。設定画面には今のモードを表示し、
  GPU モードで使う設定と CPU モードで使う設定を分けて持ちます。PC にない GPU の種類は選べません
- 「再起動後」の設定を変えると、画面に「再起動が必要」と出ます。VOICEVOX の「エンジン → 再起動」（エンジンが複数あるときは
  「エンジン → Irodori-TTS → 再起動」）で反映されます
- 起動オプションや環境変数（`--model-device`、`--model-precision`、`IRODORI_HF_CHECKPOINT` など）で指定したものは、設定より優先します。
  そのときは、設定を使わなかったことを画面に出します
- 設定は `%LOCALAPPDATA%\IrodoriTts\voicevox-settings.json`（`IRODORI_TTS_CACHE` があればその下）に保存します。声フォルダと同じく、
  エンジンを更新しても残ります。読めないときは既定の設定で起動し、そのことを画面に出します
- 設定の読み書きは `GET` / `POST /setting/values`（JSON）です。`POST` は `Content-Type: application/json` だけを受け付けます
  （ほかのサイトのページがフォームで送れないように）。`--api-key` を設定したときは、ページは開けますが、値の読み書きにはキーが要ります

## 声（キャラクター）

- 声は `%LOCALAPPDATA%\IrodoriTts\voicevox-voices`（環境変数 `IRODORI_TTS_CACHE` があれば `%IRODORI_TTS_CACHE%\voicevox-voices`）にあります。
  エンジンのフォルダは VOICEVOX がエンジンを更新するときに置き換えるため、その外に置いています。
  初回の起動時に、VVPP に入っている `voices\` のプリセットの声を写します
- 声を足す: そのフォルダに WAV（数秒〜30 秒、雑音の少ない 1 人の声）を置いて、VOICEVOX の「エンジン → Irodori-TTS → 再起動」。
  ファイル名が話者名です。`voices.json` で複数のクリップをまとめる、`*.speaker.safetensors` を置く、などはサーバー単体と同じです
- `声の名前.png` を同じフォルダに置くと、アイコンと立ち絵になります（ないときは声ごとに色の違うアイコンを作ります）
- エンジンのフォルダの「キャラクター作成.cmd」で、ランダムな声を試聴し、気に入った声に名前を付けて保存できます
  （VOICEVOX が動いていれば、そのエンジンの `http://127.0.0.1:50121/` を開きます）
- 参照音声なしの声（`none`）は、話すたびに声が変わるので話者一覧には出しません

## 仕組み（API の対応）

VOICEVOX のエディタが呼ぶ API のうち、トーク（読み上げ）に要るものを `--voicevox` で足しています（`VoicevoxApi.cs`）。

| VOICEVOX ENGINE の API | このエンジン |
| --- | --- |
| `GET /version`・`/engine_manifest`・`/supported_devices`・`/core_versions` | 版・マニフェスト・使える装置（`cuda` = NVIDIA のドライバーがある、`dml` = NVIDIA 以外の単体 GPU） |
| `GET /speakers`・`/speaker_info` | 声フォルダの声 = 話者、サーバーのモデル = スタイル。ID は声とモデルの名前から作るので、再起動しても変わりません |
| `POST /initialize_speaker`・`GET /is_initialized_speaker` | そのスタイルのモデルを読み込む（初回はダウンロード）／読み込み済みか |
| `POST /audio_query`・`/accent_phrases` | 文を句読点で区切り、1 文字を 1 モーラとして返します（下記） |
| `POST /mora_data`・`/mora_length`・`/mora_pitch` | 受け取ったアクセント句をそのまま返します |
| `POST /synthesis`・`/cancellable_synthesis`・`/multi_synthesis` | 合成（WAV / ZIP） |
| `POST /connect_waves` | WAV をつなぐ |
| `GET /setting`・`GET` / `POST /setting/values` | このエンジンの設定画面と、その値（上記。VOICEVOX ENGINE の `/setting` とは中身が違います） |
| `GET /singers`・`/presets`・`/user_dict`、`POST /import_user_dict`・`/morphable_targets`・`/validate_kana` | 対応していない機能。空の答えを返します |

- **文の受け渡し**: Irodori-TTS は漢字かな交じりの文から直接音声を作り、アクセントやモーラを持ちません。そこで `audio_query` の
  アクセント句は「句読点で区切った文の各文字」をモーラの文字として持たせ、`synthesis` で文字をつなぎ直して元の文に戻します。
  エディタでアクセント句をつないだり分けたり、読みをカナで打ち直したりしても、文字をつなげば文になります
- **使える調整**: 話速（`speedScale`。尺の予測を 1/話速 倍）、音量（`volumeScale`）、前後の無音（`prePhonemeLength` / `postPhonemeLength`）、
  サンプリングレート（`outputSamplingRate`。既定 48 kHz）、ステレオ（`outputStereo`）
- **使えない調整**: モーラごとの音高・音素の長さ・全体の音高と抑揚・句読点の無音の長さ・疑問文の語尾上げ、モーフィング、歌唱、
  ユーザー辞書、音声ライブラリの管理。マニフェストの `supported_features` で「なし」にしているので、エディタはこれらを出しません
- 長い文は、サーバーの `/v1/audio/speech` と同じ規則（句読点で 80 文字ごと）で分けて合成し、つなげて返します
- CORS: エディタ（`app://.`）と、`http://localhost` / `127.0.0.1` のページからの呼び出しを許可します（VOICEVOX ENGINE の既定と同じ）。
  それ以外のサイトのページからブラウザ経由で来た呼び出し（`Origin` が付いたもの）は、CORS の事前確認がない単純なリクエストも含めて 403 で断ります。
  ブラウザ以外のプログラム（`Origin` を付けない）はそのまま使えます。受け付けるホスト名は IP アドレス・`localhost`・この PC の名前だけです（DNS rebinding 対策。`--allowed-hosts` で追加）
- 入力の上限: 文は 4096 文字まで、前後の無音は 0〜30 秒、`multi_synthesis` は 1 回に 100 個まで。
  `outputSamplingRate` は 8000 / 11025 / 16000 / 22050 / 24000 / 32000 / 44100 / 48000 / 88200 / 96000 / 176400 / 192000 Hz のどれか
  （半端なレートへの変換は巨大なフィルターが要るため）。外れると 422 を返します
- `--api-key`（`IRODORI_API_KEY`）を設定すると、VOICEVOX 互換の API にも `Authorization: Bearer <キー>` が要ります
  （`/health` とキャラクター作成画面 `/` は除く）。VOICEVOX のエディタはキーを送れないので、エディタから使うときは設定しないでください
- サーバー単体の API（`/v1/audio/speech`、`/health`、キャラクター作成画面 `/`）も同じポートでそのまま使えます

## 手で動かす

```powershell
# VOICEVOX と同じ起動の仕方（GPU モードなら --use_gpu を足す）
irodori-tts-server --voicevox --host 127.0.0.1 --port 50121

curl http://127.0.0.1:50121/version
curl http://127.0.0.1:50121/speakers
```

```python
import json, urllib.parse, urllib.request
base, style = "http://127.0.0.1:50121", 279095167          # /speakers の styles[].id
q = urllib.request.urlopen(urllib.request.Request(
    f"{base}/audio_query?" + urllib.parse.urlencode({"text": "こんにちは。", "speaker": style}), method="POST")).read()
wav = urllib.request.urlopen(urllib.request.Request(
    f"{base}/synthesis?speaker={style}", data=q, headers={"Content-Type": "application/json"})).read()
open("out.wav", "wb").write(wav)
```

`--voicevox` は既定のポートを 50121 に、声フォルダを上記の場所に変えます（`--port` / `--voices-dir` で変更可）。
ほかのオプション（`--no-v5`、`--model-precision` など）はサーバー単体と同じです。

## ライセンス・注意

- 利用規約: [engine_manifest_assets/terms_of_service.md](engine_manifest_assets/terms_of_service.md)（VOICEVOX の「ヘルプ → Irodori-TTS → エンジンの利用規約」にも出ます）
- 同梱物のライセンスは VVPP の `license\`（`dependency_licenses.json` として VOICEVOX にも表示）
- モデルの利用条件は各モデルカード（Aratako/Irodori-TTS-*、Aratako/Semantic-DACVAE-Japanese-32dim）に従ってください
- 他人の声を本人の許可なく参照音声に使わないでください
