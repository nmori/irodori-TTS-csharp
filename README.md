# Irodori-TTS-csharp

[Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（Flow Matching ベースの日本語 TTS）の**推論部分**を C# / .NET 10 に移植したライブラリと CLI です。
[TorchSharp](https://github.com/dotnet/TorchSharp)（.NET 向け libtorch バインディング）上に、Python 版と同じネットワーク・サンプラー・前後処理を実装しています。**Python は不要**です。

- HuggingFace で公開されている `model.safetensors` と DACVAE の `weights.pth` をそのまま読み込めます（変換作業は不要）
- 同じシードを使えば Python 版とほぼ同じ音声が生成されます（CPU で検証済み。下の「検証結果」を参照）
- 対応モデル: `Aratako/Irodori-TTS-v4.1-Small`（既定）、`Aratako/Irodori-TTS-v4.1-Small-MF`（MeanFlow）、
  `Aratako/Irodori-TTS-v4-Large`（T5Gemma 2 のテキストエンコーダー。[下記](#v4-large)）、
  **`Aratako/Irodori-TTS-v5-Small`（量子化版を含む）と `Aratako/Irodori-TTS-v5-Small-MF`**（[下記](#irodori-tts-v5)）、v2/v3 系の safetensors チェックポイント
- 実行方式は 2 つ: **TorchSharp**（CPU / NVIDIA CUDA）と **ONNX Runtime**（WebGPU で AMD・Intel・NVIDIA の GPU、または CPU）。
  CLI は PC に合わせて自動で選びます（[どの PC でも動かす](#どの-pc-でも動かすonnx-runtime--webgpu)）
- OpenAI 互換の HTTP サーバー（[Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server) 互換）。v4 と v5 を 1 つのサーバーで並べて出せます
- **VOICEVOX から使えます**: VOICEVOX ENGINE 互換の API と VVPP パッケージ（[for-voicevox](for-voicevox/README.md)）

## 構成

```text
src/IrodoriTts/                 ライブラリ（NuGet 参照: TorchSharp）
  InferenceRuntime.cs           推論ランタイム（Python の InferenceRuntime.synthesize 相当）
  SamplingRequest.cs            リクエスト/結果（Python の SamplingRequest 相当）
  Model/                        TextToLatentRFDiT, ModernBERT, DurationPredictor, 各レイヤ
  Sampling/Samplers.cs          RF Euler + CFG サンプラー / MeanFlow サンプラー
  Codec/                        DACVAE エンコーダ/デコーダ
  Text/                         テキスト正規化, Unigram トークナイザ, 尺予測用特徴量
  Audio/                        WAV 入出力, リサンプラー, ラウドネス正規化 (BS.1770)
  IO/                           safetensors / torch.save(pickle) リーダー, HF ダウンローダー
  V5/                           Irodori-TTS v5 の推論（モデル・尺予測・サンプラー・テキスト処理）
src/IrodoriTts.Onnx/            ONNX Runtime 版ランタイム（WebGPU / CPU、libtorch 不要）
src/IrodoriTts.Server/          Irodori-TTS-Server 互換の HTTP サーバー (irodori-tts-server)。Voicevox/ に VOICEVOX 互換 API
src/Shared/                     CLI とサーバーで共有する実行方式の自動選択
src/IrodoriTts.Cli/             infer.py 相当の CLI (irodori-tts)
tests/IrodoriTts.Tests/         xUnit テスト（Python 版から生成したゴールデンデータ）
tests/IrodoriTts.Server.Tests/  HTTP サーバーのテスト（偽エンジン / 実モデル）
samples/SpeakServer/            サンプル: URL でテキストとシードを渡すとスピーカーで読み上げる HTTP サーバー
tools/parity/                   Python 版との数値比較ツール
tools/onnx_export/              ONNX 書き出しスクリプト（IrodoriTts.Onnx 用）
for-voicevox/                   VOICEVOX 用のマニフェスト・アセットと VVPP を作るスクリプト
```

Python 版との対応:

| Python | C# |
| --- | --- |
| `irodori_tts/model.py` | `Model/Layers.cs`, `Model/TextToLatentRFDiT.cs`, `Model/DurationPredictor.cs` |
| transformers `ModernBertModel` | `Model/ModernBert.cs` |
| `irodori_tts/rf.py`, `meanflow.py`（推論部分） | `Sampling/Samplers.cs` |
| `irodori_tts/codec.py` + `dacvae` | `Codec/DacVaeCodec.cs`, `Codec/DacVae.cs` |
| `irodori_tts/inference_runtime.py` | `InferenceRuntime.cs`, `SamplingRequest.cs` |
| transformers `T5Gemma2TextEncoder`（v4-Large） | `Model/T5Gemma2.cs` |
| `irodori_tts/tokenizer.py` + HF tokenizers | `Text/UnigramTokenizer.cs`, `Text/BpeTokenizer.cs`（Gemma）, `Text/TextTokenizer.cs` |
| `irodori_tts/text_normalization.py` | `Text/TextNormalizer.cs` |
| `irodori_tts/duration.py` | `Text/DurationFeatures.cs` |
| torchaudio `resample` / audiotools `normalize` | `Audio/AudioDsp.cs` |
| `infer.py` | `src/IrodoriTts.Cli/Program.cs` |
| v5 の `irodori_tts/model.py`, `rf.py`, `meanflow.py`, `inference_runtime.py`, `duration.py` | `V5/TextToLatentV5.cs`, `V5/SamplerV5.cs`, `V5/InferenceRuntimeV5.cs`, `V5/DurationPredictorV5.cs`, `V5/TextV5.cs` |

## 必要なもの

- .NET 10 SDK
- libtorch のネイティブパッケージ（アプリ側で 1 つ選んで参照）
  - CPU: `TorchSharp-cpu`
  - NVIDIA GPU (Windows): `TorchSharp-cuda-windows`（数 GB あります）
  - NVIDIA GPU (Linux): `TorchSharp-cuda-linux`
- メモリ: fp32 で約 3 GB（モデル）+ 0.4 GB（コーデック）。GPU で bf16 を使うとモデルは約 1.5 GB。
  量子化版（[下記](#量子化チェックポイント)）なら int8 の重みのまま動きます

ライブラリ (`IrodoriTts`) は管理コードの `TorchSharp` だけを参照しているので、バックエンドは利用側のプロジェクトで選びます。

## CLI

```powershell
# CPU 版（既定）
dotnet build src/IrodoriTts.Cli -c Release
# NVIDIA GPU 版
dotnet build src/IrodoriTts.Cli -c Release -p:TorchBackend=cuda
```

初回実行時、モデル（約 3 GB）とコーデック（約 430 MB）を HuggingFace から
`%LOCALAPPDATA%\IrodoriTts\hf` にダウンロードします（`IRODORI_TTS_CACHE` で変更可、非公開リポジトリは `HF_TOKEN`）。
途中で接続が切れても、取得済みの分（`.partial`）の続きから取り直します（次回の起動時も続きから）。
サーバー上のファイルが変わっていたとき（ETag が違うとき）は、続きにつながずに最初から取り直します。

```powershell
# 参照音声で声をクローン
irodori-tts --text "こんにちは、私はAIです。これは音声合成のテストです。" --ref-wav reference.wav --output-wav out.wav

# 参照音声なし + キャプションで声をデザイン
irodori-tts --text "こんにちは。" --caption "落ち着いた、近い距離感の女性話者" --no-ref --output-wav out.wav

# GPU + bf16、MeanFlow モデル（4 ステップで高速）
irodori-tts --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small-MF --model-device cuda --model-precision bf16 `
            --text "こんにちは。" --ref-wav reference.wav --output-wav out.wav

# ローカルのファイルを使う（tokenizer/ フォルダを model.safetensors と同じ場所に置く）
irodori-tts --checkpoint D:\models\Irodori-TTS-v4.1-Small\model.safetensors `
            --codec-weights D:\models\dacvae\weights.pth --text "..." --no-ref
```

オプションは `infer.py` と同じ名前です（`--num-steps`, `--seed`, `--seconds`, `--duration-scale`, `--cfg-scale-*`,
`--cfg-guidance-mode`, `--t-schedule-mode sway`, `--speaker-kv-scale`, `--ref-wavs`, `--ref-embed` など）。
`irodori-tts --help` で一覧を表示します。

## ライブラリとして使う

```xml
<ItemGroup>
  <ProjectReference Include="path\to\Irodori-TTS-csharp\src\IrodoriTts\IrodoriTts.csproj" />
  <PackageReference Include="TorchSharp-cuda-windows" Version="0.107.0" /> <!-- または TorchSharp-cpu -->
</ItemGroup>
```

```csharp
using IrodoriTts;
using IrodoriTts.Audio;

// 初回はダウンロード。以降はキャッシュから読み込み（ロードは数秒）
using var tts = await InferenceRuntime.FromHuggingFaceAsync(
    checkpointRepo: "Aratako/Irodori-TTS-v4.1-Small",
    modelDevice: "cuda", modelPrecision: "bf16");   // CPU の場合は "cpu" / "fp32"

var result = tts.Synthesize(new SamplingRequest
{
    Text = "あははっ🤭、それ本当に言ってるの？…😮‍💨まぁ、君らしいけどね。",
    Caption = "余裕のある大人の男性。くだけた雰囲気で楽しそうに話している。",
    RefWavs = new[] { "reference.wav" },   // 参照なしなら NoRef = true
    Seed = 42,
});

WavFile.WritePcm16("out.wav", new[] { result.Audio }, result.SampleRate);  // 48 kHz mono
```

- `InferenceRuntime` はスレッドセーフです（内部でリクエストを直列化）。一度ロードして使い回してください。
- メモリ上の音声を参照に使う場合は `RefAudio = new[] { new AudioData(samples, sampleRate) }`。
- ローカルファイルから読む場合は `InferenceRuntime.Load(new RuntimeOptions { Checkpoint = ..., CodecWeights = ... })`。
- 動くサンプル: [samples/SpeakServer](samples/SpeakServer/README.md)（`http://127.0.0.1:8089/speak?text=こんにちは&seed=42` でスピーカーから読み上げ）

## Irodori-TTS v5

v5 は、声の説明（**voice caption**）と話し方の説明（**style caption**）を別々に受け取り、本文中の注釈タグ
（`<whisper>…</whisper>`、`[laughs]` など）を考慮して長さを予測し、条件ごとに CFG をかけるモデルです。
チェックポイントが v5 なら、CLI・サーバー・ライブラリは自動で v5 のランタイム（`V5/InferenceRuntimeV5.cs`）を使います。

```powershell
# int8 量子化版（約 1.4 GB）。CPU でも動きます
irodori-tts --hf-checkpoint Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only `
            --text "こんにちは。<whisper>ないしょの話です。</whisper>" --caption "落ち着いた女性の声" --no-ref --output-wav out.wav
# MeanFlow 蒸留版: 4 ステップ・CFG なしで速い（声のキャプションは使えません）
irodori-tts --hf-checkpoint Aratako/Irodori-TTS-v5-Small-MF --text "こんにちは。" --ref-wav reference.wav --output-wav out.wav
```

```csharp
using var tts = InferenceRuntimeV5.Load(new RuntimeOptions { Checkpoint = ckptPath, CodecWeights = codecPath });
var result = tts.Synthesize(new SamplingRequest
{
    Text = "あははっ、それ本当に言ってるの？",
    VoiceCaption = "明るく若い女性の声",       // 参照音声と同時には使えません
    StyleCaption = "楽しそうに、少し早口で",
    Seed = 42,
});
```

- `SamplingRequest` の v5 用の項目: `VoiceCaption` / `StyleCaption`（`Caption` だけを渡したときは、参照音声がなければ声の、
  あれば話し方のキャプションとして使います）、`MaxVoiceLen` / `MaxStyleLen`、`CfgScaleVoice`（既定 3）/ `CfgScaleStyle`（5）/
  `CfgScaleTag`（5）、`CfgMinTVoice` / `CfgMinTStyle` / `CfgMinTTag`（0.7）
- 検証（CPU、Python 版の v5 と同じ入力・シード）: テキストの正規化とトークンは一致、生成した潜在表現と波形は fp32 と int8 の
  どちらも最大誤差 約 1e-4。MeanFlow 版も同じく約 1e-4（`tools/parity/gen_v5_ref.py` と `ParityCheck v5`）
- 未対応: SilentCipher の透かし（任意の機能のため）、続きの生成（履歴は空として扱います）、`SpeakerUncondMode.Noise`、ONNX 版
- サーバーでは v4 と並べて `irodori-tts-v5` / `irodori-tts-v5-mf` として出します（[下記](#複数のモデルv4-と-v5-を並べて出す)）

## 検証結果

Python 版（torch 2.10 CPU, transformers 5.12.1）と同じ入力で比較しました（CPU, fp32）。

| 対象 | 結果 |
| --- | --- |
| テキスト正規化 + トークナイズ + 尺特徴量（絵文字・特殊トークン・未知文字を含む 15 ケース） | 完全一致 |
| ModernBERT バックボーン出力 | 完全一致 |
| 条件エンコード（テキスト / 話者 / キャプション状態） | 最大誤差 ≤ 7e-7 |
| DiT 速度予測（KV キャッシュあり/なし） | 最大誤差 3e-6 |
| 尺予測 | 完全一致 |
| リサンプル (44.1k→48k) / ラウドネス計測 | 完全一致 |
| DACVAE エンコード / デコード | 最大誤差 2e-6 / 5e-7 |
| end-to-end 合成（同じシード、参照音声 + キャプション、8 ステップ） | 同じ長さ、波形の最大誤差 2e-4（ピーク 0.9） |
| end-to-end 合成（参照なし、2 候補、alternating CFG） | 同じ長さ、波形の最大誤差 1.4e-4 |
| end-to-end 合成（v4.1-Small-MF、MeanFlow 4 ステップ） | 同じ長さ、波形の最大誤差 2e-4 |

初期ノイズも libtorch の乱数生成器で作るため、同じシードなら CPU・CUDA とも Python と同じノイズになります
（CUDA は `torch.cuda.manual_seed_all` でプロセス共通の CUDA 乱数状態を初期化して使います）。

GPU（RTX 4050, CUDA 版 PyTorch 2.10 との比較）:

| 対象 | fp32 | bf16 |
| --- | --- | --- |
| 初期ノイズ | 完全一致 | 完全一致 |
| DiT 1 ステップの速度予測 | 最大誤差 2.7e-6 | 最大誤差 4.7e-2（※） |
| end-to-end 合成（40 ステップ） | 同じ長さ、SNR 45〜68 dB（ほぼ同じ音声） | 同じ長さだが別の音声に分岐することがある（※） |

※ bf16 では、Python 版自身もアテンションのカーネルを変えるだけで 1 ステップあたり 4.3e-2 の差が出ます。
40 ステップと CFG でこれが増幅されるため、Python 同士でも別の音声になります（SNR −1.6 dB）。
Python 版はマスク付きアテンションで cuDNN カーネルを優先しますが、TorchSharp からはこれを選べないので、
bf16 で Python と同じ音声を得ることはできません。Python と同じ結果が必要な場合は fp32 を使ってください。

### 精度の選び方（`--model-precision`）

GPU（CUDA）では、速さと「fp32 の音声からどれだけ離れるか」を見て選べます。

| 指定 | 重み | 行列積 | 使いどころ |
| --- | --- | --- | --- |
| `fp32`（CUDA での既定） | fp32 | fp32 | Python 版と同じ音声が必要なとき |
| `tf32` | fp32 | TF32（cuBLAS） | 音声をほとんど変えずに速くしたいとき |
| `bf16` | bf16 | bf16 | VRAM が少ないとき、さらに速くしたいとき |

RTX 4050 Laptop で 3 文（各 5〜8 秒、参照音声あり、ストリーミング）を合成した中央値です。
「fp32 との差」は同じ seed の fp32 の音声とのログメルスペクトルの平均差で、seed を変えたときの差は約 15〜18 dB です。

| | RF サンプリング（40 ステップ） | fp32 との差（RF） | MF 最初の音声まで | fp32 との差（MF） |
| --- | --- | --- | --- | --- |
| `fp32` | 1.48 秒 | — | 0.19 秒 | — |
| `tf32` | 1.13 秒（−23%） | 0.07 dB（SNR 37 dB） | 0.18 秒 | 0.06 dB（SNR 38 dB） |
| `bf16` | 0.85 秒（−43%） | 4.7 dB | 0.18 秒 | 0.78 dB |
| `bf16` + `--codec-precision bf16` | 0.89 秒 | 15 dB（尺も変わる） | 0.14 秒 | 13 dB |

- `tf32` は重みを fp32 のまま、fp32 の行列積だけを TF32（仮数 10 ビット）で計算します。ほぼ同じ音声のまま速くなります。
  CPU にはありません。CPU で `tf32` / `bf16` を指定したときは、止まらずに fp32 で動きます（ログに 1 行出ます）。
  起動する側（ホストのアプリ）は CUDA が使えるかを起動前に知れないため、こうしています。
  プロセス全体の設定なので、同じプロセスで後から読んだランタイムの指定が全体に効きます。
- `bf16` は RF の 40 ステップで差が積み重なり、同じ seed でも別の読み方になることがあります。MeanFlow（4 ステップ）では差は小さめです。
- `--codec-precision bf16` は参照音声のエンコードも bf16 になるため、声の特徴と尺が変わり、seed を変えたのと同じくらい離れます。
- コーデックの畳み込みは、`fp32` でも PyTorch の既定どおり GPU では TF32 で計算します（Python 版と同じ）。
  そのため `--codec-precision tf32` はありません。

### 速度の目安

10 秒の音声（参照音声 + キャプション）を生成したときの、モデルロード後の合計時間です。

| 環境 | RF 40 ステップ | MeanFlow 4 ステップ |
| --- | --- | --- |
| CPU（14 スレッド, fp32） | 未計測（8 ステップで約 15 秒。Python 版と同等） | 約 11 秒 |
| RTX 4050 Laptop 6GB, bf16 | 約 2.8 秒 | 約 1.3 秒 |
| RTX 4050 Laptop 6GB, fp32 | 約 8.4 秒 | - |

VRAM が 6〜8 GB の GPU では `--model-precision bf16` を推奨します。

長い音声（17.5 秒、参照音声 + キャプション、RTX 4050 bf16）では次のとおりです。

| | RF 40 ステップ | MeanFlow 4 ステップ |
| --- | --- | --- |
| 合計 | 約 3.1 秒 | 約 1.2 秒 |
| うちデコード | 約 0.9 秒 | 約 0.9 秒 |

- 波形へのデコードは GPU では 4 秒（100 フレーム）ずつ、CPU では 10 秒（250 フレーム）ずつ、前後に 8 フレームを重ねて行います
  （`DacVaeCodec.DecodeChunkFrames` / `DecodeContextFrames`。CPU は重ねる分の計算を減らすため長くしています。
  i7-13700H で 53 秒分の文のデコードが 8〜9% 速くなりました）。一度にデコードすると、6 GB の GPU では 10 秒を超えたあたりで VRAM があふれ、約 10 倍遅くなっていました
  （17.5 秒の音声で 5〜6 秒）。区切ってデコードした結果は、一度にデコードした場合と最大 5e-4（ピーク 0.43 に対して）しか違いません
- LibTorch の CPU スレッドは、仕事を待つ間に空回りせず休むように設定しています（`OMP_WAIT_POLICY=PASSIVE`、
  自分で設定した値があればそちらを使います）。GPU で合成中の CPU 使用率が 64% から 5% に下がり、CPU だけでも少し速くなります

### CPU での高速化（結果は変わりません）

4 コアの CPU（MeanFlow 版、参照音声 + キャプション、9.2 秒の音声、CLI の 1 回目）での実測です。
どれも出力の WAV がビット単位で同じことを確かめています。

| | 以前 | 現在 |
| --- | --- | --- |
| 参照音声のエンコード（初回） | 5.8 秒 | 3.0 秒 |
| デコード | 10.9 秒 | 5.0 秒 |
| 合成の合計（モデルロード後） | 19.1 秒 | 10.0 秒 |
| モデルの読み込み（ファイルがキャッシュ済み） | 約 15 秒 | 約 4 秒 |

- **Snake 活性化**（デコーダー・エンコーダーの大半の時間）: 同じ演算を 1 つのバッファ上で行い、`1/(alpha + 1e-9)` を
  キャッシュします。48 kHz の大きな中間テンソルを作らなくなり、Snake 自体は約 3 倍速くなります
- **glibc のメモリ確保**（Linux）: 数十〜数百 MB のブロックを毎回 `mmap` / `munmap` し直していたため、ページのゼロ埋めで
  カーネル時間（34 秒）がユーザー時間の半分を超えていました。大きなブロックを再利用する設定にすると 2 秒になります
  （`IO/NativeAllocator.cs`。CLI・サーバー・サンプルは起動直後に設定します。`IRODORI_MALLOC_TUNING=0` か、
  `MALLOC_*_` を自分で設定すると変更しません）。代わりにヒープは最大時の大きさを保ちます（最大メモリ +約 250 MB）
- **重みの読み込み**: モデルをメモリを使わない meta デバイス上に組み立て（乱数による初期化をしない）、
  指定の精度で確保したパラメーターへ safetensors から直接読み込みます（中間のバイト配列とコピーをなくした）。
  GPU + bf16 では、CPU 側で fp32 の重みを一度全部持つこともなくなりました（v4-Large で 13 GB → 6.6 GB）。
  meta デバイスの指定はスレッドごとなので（`Model/ModelInit.cs`）、別のスレッドの合成には影響しません

### CPU での int8（`--codec-precision int8`、`--model-precision int8` と ONNX の int8）

CPU で時間の大半を占めるコーデックのデコードと DiT を、8 ビットの整数の積で計算します。**CPU では既定で int8 です**
（`irodori-tts` と `irodori-tts-server`。AVX2 のない CPU では fp32）。音声は fp32 と少し変わり、同じ文の少し違うテイクになります。
Python 版と同じ音声が必要なときは `--model-precision fp32 --codec-precision fp32` を指定してください。ライブラリの
`RuntimeOptions` の既定は fp32 のままなので、int8 にするには `ModelPrecision` と `CodecPrecision` に `"int8"` を指定します。
v4.1-Small-MF（CPU の既定のモデル）では、8 文の合成が 49.9〜52.2 秒から 16.8〜16.9 秒になり（RTFx 1.0 → 3.0）、fp32 との
log-mel の差は 1.19 dB、ピークのメモリーは同じでした（2026-12-15）。
i7-13700H（14 スレッド、AVX-VNNI）で、8 文（51〜53 秒分の音声、参照音声あり）を合成した実測です（2026-12-14。v5-Small-MF の
int8 の列は下に書いた調整のあとの 2026-12-15 の値です）。

| | fp32 | int8 |
| --- | --- | --- |
| v5-Small-MF（TorchSharp）: デコード | 23.9〜24.0 秒 | **5.7〜6.0 秒**（`--codec-precision int8`） |
| 同: サンプリング（デコーダーは int8） | 11.9〜12.1 秒 | **6.1〜6.5 秒**（`--model-precision int8`） |
| 同: 合計の RTFx（1 秒で何秒分の音声を作れるか） | 1.40 | 2.59〜2.63（デコーダーのみ）→ **3.52〜3.72**（両方） |
| v4.1-Small-MF（ONNX / CPU）: サンプリング | 7.3〜7.7 秒 | **4.1 秒**（int8 の DiT） |
| 同: デコード（DiT は int8） | 23.8〜24.0 秒 | **5.1〜5.4 秒**（int8 のデコーダー） |
| 同: 合計の RTFx | 1.76〜1.78 | **5.0〜5.3** |
| v4.1-Small（ONNX / CPU, RF 40 ステップ）: サンプリング | 144.8 秒（DiT fp16） | **69.0 秒** |

- **`--codec-precision int8`**（TorchSharp、CPU のみ。`RuntimeOptions.CodecPrecision = "int8"`）: コーデックのデコーダーを、
  LibTorch を使わない C# の実装（`Codec/Int8Decoder.cs`）で動かします。重みは出力チャンネルとタップごと、入力はフレームごとに
  1 つのスケールで 8 ビットにし、AVX-VNNI（`vpdpbusd`）または AVX2（`vpmaddubsw` と `vpmaddwd`）で整数のまま足し合わせます。Snake は次の畳み込みの入力の量子化と一度に、
  残差の足し算は畳み込みの最後に行います。参照音声のエンコードは fp32 のままです
  - fp32 のデコーダーとの差は SNR 約 32 dB です。最後のブロック（48 kHz、96 チャンネル）だけは入力を 2 段（約 16 ビット）で
    表します。8 ビットでは、音声にほとんど成分のない 16〜20 kHz に量子化の雑音が乗り、fp32 より 4〜7 dB 大きくなっていました
    （2 段にすると +0.3 dB 以内）
  - デコードを繰り返すあいだ、最長の文の大きさの作業領域（10 秒の区切りで約 0.5 GB）を持ち続けます
- **`--model-precision int8`**（TorchSharp、CPU のみ。`RuntimeOptions.ModelPrecision = "int8"`）: 拡散ブロックの Linear のうち、
  毎ステップ対象フレームに掛かるもの（アテンションの q / k / v / gate / 出力と MLP）を同じ int8 の積（`Linear.UseCpuInt8`）で
  計算します。重みは出力行ごとに 8 ビットにして fp32 の重みは捨てます（int8 量子化チェックポイントなら、その値をそのまま使います）。
  入力は行ごとに 8 ビット、MLP の出力射影（w2）の入力だけは 2 段です。条件の K/V の射影やテキストエンコーダーは fp32 のままです
  - サンプリングの道筋が少し変わるので、同じ文の少し違うテイクになります。fp32 との log-mel の差は平均 1.05 dB で、
    ONNX の int8 の DiT（1.27 dB）と同じくらいです。全部の入力を 2 段にしても 1.02 dB で、残りは重みの丸めによるものです
  - v5-Small-Quantized（int8、RF）でも使えます（8 ステップで、サンプリングが 42.9 秒 → 22.4 秒）
- **int8 の DiT**（ONNX、CPU）: `export_onnx.py` が `dit_context_int8.onnx` と `dit_step_kv_int8.onnx` も書き出し（重みは int8、
  入力は呼び出しごとに量子化）、CPU で実行するときはそれを使います（`--onnx-dit-float` / `OnnxRuntimeOptions.DitInt8 = false` で無効。
  WebGPU では使いません）。アテンションの積は fp32 のままです。サンプリングの道筋が変わるので、同じ文の別のテイクのような音声になります。
  以前に書き出したフォルダでは `export_onnx.py --only dit_context dit_step_kv` で書き出し直すと使えます。
  既定で使うのは AVX-VNNI か AVX512-VNNI がある CPU だけです。それがない x86 の CPU では、ONNX Runtime の int8 の積
  （AVX2 の vpmaddubsw）が 16 ビットで飽和して結果が崩れることがあるため（Intel SDE で Haswell として試した層で SNR 8 dB）、
  fp32 の DiT を使います（ログに書きます）。TorchSharp の int8 は自前のカーネルなので、AVX2 でも結果は正確です
- **int8 のデコーダー**（ONNX、CPU）: `export_onnx.py` が `dacvae_decoder_weights.safetensors`（weight norm を適用したデコーダーの
  重み。畳み込みは fp16 で 131 MB）も書き出し、CPU で実行するときは `dacvae_decoder.onnx` の代わりに上と同じ int8 のデコーダーを
  使います（`--onnx-decoder-fp32` / `OnnxRuntimeOptions.DecoderInt8 = false` で無効）。ONNX Runtime の fp32 のデコーダーとの差は
  SNR 約 30 dB です。以前に書き出したフォルダでは `export_onnx.py --only dacvae_decoder` で書き出し直すと使えます
- 積の計算（カーネル）は CPU に合わせて選びます。AVX-VNNI（第 12 世代以降の Intel Core、Zen 5）があればそれを、なければ
  AVX2（Haswell 以降の Intel、Zen 以降の AMD）を使い、どちらの結果もビット単位で同じです。使うかどうかは CPU の申告
  （CPUID と OS の対応）で決め、さらに最初に使う前に小さな層で素朴な実装と結果がビット単位で一致するかを確かめ、一致しなければ
  1 つ下のカーネルに下げます。持っていない命令を実行することはありません（.NET はそのときに例外を投げ、不正命令で落ちることは
  ありません）。使ったカーネルはログに `[backend] int8 kernel: ...` と出ます。環境変数 `IRODORI_INT8_KERNEL`（`avxvnni` / `avx2` /
  `plain`）で上限を下げられます（調査用）
  - AVX2 のカーネルは AVX-VNNI の約半分の速さです。同じ PC で AVX2 に制限すると、デコードは 12.5〜14.9 秒（LibTorch の fp32 は
    23.9〜24.0 秒）、`--model-precision int8` のサンプリングは fp32 より 7〜13% 速くなりました
  - AVX2 もない CPU では、int8 を指定しても（ログに書いて）fp32 で計算します
- 重みは、1 回の積で読む 16 出力チャンネル分が連続するように並べ、64 バイト境界に置いています（以前の並びでは 1024 出力を超える層で
  4 KB ページをまたぎ続けて、入力の畳み込みが 20 分の 1 の速さになっていました）。仕事の単位は 16 出力チャンネル × 最大 96 フレームで、
  P コアと E コアのあいだで負荷が偏らないように細かく分けます。Snake の sin² は多項式で計算します（`Vector256.Sin` の 17 倍速く、
  誤差は |αx| < 10⁴ で 3.3×10⁻⁷）。これらで、調整前と交互に 3 回ずつ測って、v5-Small-MF のサンプリングが 6.9〜7.5 秒 → 6.1〜6.5 秒、デコードが
  6.4〜6.7 秒 → 5.7〜6.0 秒、ONNX（v4.1-Small-MF）のデコードが 6.1〜7.1 秒 → 5.3〜6.1 秒になりました（2026-12-15。別のプロセスが
  CPU を使っていた時間帯で、上の表より全体に遅めです）

参考にした [irodori-cpu](https://github.com/nyosegawa/irodori-cpu)（AVX-512 の C++ 実装）の記録でも、f32 のままでは CPU の
積和の上限の 7〜8 割に達していて伸びしろが少なく、int8 で上限そのものを上げていました。この PC でも、LibTorch の fp32 の
畳み込みは大きな行列積（455 GFLOPS）の 3〜8 割で動いており、書き方を変えるだけでは速くなりませんでした。

### そのほかの高速化

- **条件のエンコードを 1 回に**（全実行方式、結果はビット単位で同じ）: 尺の予測で作ったテキスト・話者・キャプションの
  エンコード結果を、そのままサンプラーでも使います。RTX 4050 で MeanFlow のサンプリングが 133 → 113 ms
- **Snake 活性化の SIMD 化**（CPU のデコード・エンコード、`Codec/SnakeCpu.cs`）: `x + sin(αx)²/α` を、L1 キャッシュに収まる
  4096 要素ずつ、`System.Numerics.Tensors` の SIMD の sin で 1 パスで計算し、行をスレッドに分けます（LibTorch は演算ごとに
  メモリ全体を読み書きし、帯域で律速していました）。10.4 秒の音声のデコードが 5.49 → 4.96 秒。sin の実装が LibTorch と
  違うため、出力は最大 8e-7 だけ変わります。`IRODORI_FUSED_SNAKE=0` で以前の（PyTorch とビット単位で同じ）計算に戻せます
- **合成の取り消し**（`SamplingRequest.CancellationToken`）: サンプラーの各ステップとデコードの各チャンクの前で確かめます。
  サーバーはクライアントが切断したら打ち切るので、後ろのリクエストが待たされません
- **GPU のメモリ配分**（サーバー、[下記](#gpu-のメモリへの載せ方)）: v4 と v5 を同じ GPU に載せるとき、6 GB の GPU で共有メモリに
  あふれて 20〜80 倍遅くなっていたのを、載せ方を選んで防ぎます（5 秒の音声: 251 秒 → 1.6 秒）

## HTTP サーバー（Irodori-TTS-Server 互換）

`irodori-tts-server` は、Python 版の [Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server) と同じ
OpenAI 互換 API を提供します。.NET Framework のアプリなど、このライブラリを直接読み込めないプログラムからも HTTP で使えます。

```powershell
dotnet build src/IrodoriTts.Server -c Release -p:TorchBackend=cuda   # NVIDIA GPU。CPU / ONNX なら -p は不要
irodori-tts-server --voices-dir D:\voices --model-precision bf16    # 既定で http://127.0.0.1:8088
```

| エンドポイント | 内容 |
| --- | --- |
| `GET /health` | 状態（読み込み済みのモデル、実行方式など） |
| `GET /v1/models` | モデル ID（既定 `irodori-tts`） |
| `POST /v1/audio/speech` | 合成。`model`, `input`, `voice`, `response_format`（`wav` / `pcm` / `flac` / `opus` / `mp3` / `aac`）, `speed`, `irodori`（本家と同じ全オプション。下記） |
| `GET /v1/audio/voices` | 声の一覧（`data[].id`） |
| `POST` / `PUT` / `GET` / `DELETE /v1/audio/voices[/{id}]` | 声ファイルのアップロード・取得・削除 |

- 声は `--voices-dir`（`IRODORI_VOICES_DIR`）の `*.wav` / `*.speaker.safetensors` と `voices.json` から読みます
  （ファイル名がそのまま声の ID。`voices.json` で `{"id": {"ref_wavs": ["a.wav", "b.wav"]}}` のように複数クリップをまとめられます）。
  サーバー起動中に追加したファイルもすぐ使えます
- `voice: "none"` で参照音声なし（話すたびに違う声になる）。`--allow-no-ref-voice false` で無効化
- `speed` は話速（尺予測の結果を 1/speed 倍）。0.25〜4.0
- 環境変数も Python 版と同じ名前（`IRODORI_API_KEY`, `IRODORI_DEFAULT_VOICE`, `IRODORI_MODEL_NAME` など）
- ほかのサイトのページからブラウザ経由で来た呼び出し（`Origin` がこのサーバー自身でないもの）は 403 で断ります。
  フォームや `text/plain` の送信は CORS の事前確認なしに届くため、それで合成やモデルの取得をさせないためです。
  ブラウザ以外のプログラム（`Origin` を付けない）と、サーバーが出すキャラクター作成画面はそのまま使えます
- 受け付けるホスト名（`Host`）は IP アドレス、`localhost`、`--host` の名前、この PC の名前だけです（DNS rebinding 対策）。
  ほかの名前（`tts.example.lan` など）で呼ぶときは `--allowed-hosts tts.example.lan`（`IRODORI_ALLOWED_HOSTS`、カンマ区切り、`*` で制限なし）で足してください
- 参照音声の潜在表現はキャッシュします。起動後（GPU ではウォームアップの後）に声フォルダの全部の声を裏で 1 つずつ処理し、
  アップロードされた声もすぐ処理するので、どの声も最初のリクエストから速く返ります。
  キャッシュは `%LOCALAPPDATA%\IrodoriTts\reference-latents`（`IRODORI_TTS_CACHE` があればその下）にも保存し、
  再起動後は読み込むだけです（10 声で初回 3.5 秒 → 2 回目以降 0.2 秒、合計 284 KB）。ファイルを書き換えた声と、
  エンコーダーや精度が変わったときは処理し直します
- GPU で動かすときは、待ち受けを始めたあとに裏でウォームアップします（声なしで 10 秒分を逐次デコード、
  参照音声ありで尺予測つき 1 ステップ）。その間に届いたリクエストは、ウォームアップが終わるのを待ってから処理されます。
  `--no-warmup` で無効にできます。尺予測と逐次デコードの区切りを含めたので、起動直後の最初のリクエストも
  最初の音声まで 0.93 秒 → 0.50 秒（2 回目以降は約 0.45 秒）です
- 実行方式（`--backend`, `--onnx-dir` など）は CLI と同じです
- 音声はデコードしながら返します（`wav` / `pcm` とも。WAV のヘッダーは長さが決まった正しいもの）。最初のデコードは 1 秒分だけで、
  その後 2 秒・4 秒と大きくするので、全体の合成を待たずに再生を始められます。返す内容は一度に返す場合と同じで、
  合成の途中で失敗したときは接続を切ります（それより前の失敗はこれまでどおり JSON のエラー）。
  MeanFlow 版の ONNX モデル、14 秒の音声での実測:

  | 実行方式 | 最初のバイトまで | 全体 |
  | --- | --- | --- |
  | WebGPU / RTX 4050 | 0.55 秒 | 1.95 秒 |
  | CPU（i7-13700H） | 3.1 秒 | 13.4 秒 |

  キャラクター作成画面（`/`）は届いた分から再生します。最初の音声が届くまで 1.5 秒を超えたとき（CPU など）は、
  途中で音が途切れないよう 3 秒分たまってから再生を始めます
- 尺予測より手前で音声が終わる（末尾が平らになる）部分は、デコードせずに切り捨てます
- クライアントが切断すると、合成をステップの合間で打ち切ります（長い文章なら残りの文も合成しません）。
  後ろで待っているリクエストが、切断されたリクエストの合成を待たされることはありません
- 長い文章は句読点で分けて 1 つずつ合成し、つなげて返します（Python 版の Irodori-TTS-Server と同じ規則と名前）。
  区切りは `。、，,．.!！?？` と改行で、空白を除いて `chunk_min_chars`（既定 80）文字以上たまった区切りで分けます。
  `irodori.chunking_enabled`（または最上位の `chunking_enabled` / `chunking`）、`irodori.chunk_min_chars`、
  `irodori.first_sentence_chunk_min_chars`（最初の区切りにだけ使う最小文字数）で指定でき、サーバーの既定は
  `--chunking` / `--chunk-min-chars` / `--first-sentence-chunk-min-chars`（環境変数 `IRODORI_DEFAULT_CHUNKING_ENABLED` /
  `IRODORI_DEFAULT_CHUNK_MIN_CHARS` / `IRODORI_DEFAULT_FIRST_SENTENCE_CHUNK_MIN_CHARS`）です。`irodori.seconds` を指定したときは分けません
  - 分けた片はデコードしながら続けて返します（長さが最後まで決まらないので、WAV のヘッダーの長さは 0xFFFFFFFF の
    ストリーミング形式）。シードを指定しないときも全部の片に同じシードを使い、`X-Irodori-Seed` で全体を再現できます
  - 分けないと 1 回の合成は `max_seconds`（30 秒）に収められるため、長い文章は詰めて読まれていました。
    188 文字の例で、分けないと 30.0 秒、分けると本来の 40.9 秒になります（RTX 4050 / WebGPU、最初の音声まで 0.85 秒 → 0.62 秒）。
    `first_sentence_chunk_min_chars` を最初の文の長さ以下（例: 5）にすると、最初の文だけ先に合成して 0.28 秒になります
  - `stream_format: "sse"` にも対応しました。片ごとに `audio_chunk`（`index`, `text`, `format`, `media_type`,
    `audio_base64` = その片の完全な音声ファイル, `seed`, `total_to_decode`）を送り、最後に `done`（`chunks`）、
    失敗したときは `error` を送ります
- 合成のオプションは本家と同じく `irodori.X` → 最上位の `X` → サーバーの既定（環境変数 `IRODORI_DEFAULT_X`）の順で読みます。
  `seed`, `num_steps`, `caption`, `seconds`, `duration_scale`, `min_seconds` / `max_seconds`, `max_ref_seconds`,
  `ref_normalize_db`（`null` で無効）, `ref_ensure_max`, `num_candidates`, `decode_mode`, `max_text_len` / `max_caption_len`,
  `cfg_scale_*`, `cfg_scale`, `cfg_guidance_mode`, `cfg_min_t` / `cfg_max_t`, `truncation_factor`, `rescale_k` / `rescale_sigma`,
  `context_kv_cache`, `speaker_kv_scale` / `speaker_kv_min_t` / `speaker_kv_max_layers`, `t_schedule_mode`, `sway_coeff`,
  `trim_tail`, `tail_*` に対応します。`seconds` も `speed` で割ります（本家と同じ）
- 既定値の環境変数: `IRODORI_DEFAULT_RESPONSE_FORMAT`, `_NUM_STEPS`, `_T_SCHEDULE_MODE`, `_SWAY_COEFF`, `_DURATION_SCALE`,
  `_MIN_SECONDS`, `_MAX_SECONDS`, `_CFG_SCALE_TEXT`, `_CFG_SCALE_SPEAKER`, `_CFG_GUIDANCE_MODE`, `_CFG_MIN_T`, `_CFG_MAX_T`,
  `_CONTEXT_KV_CACHE`, `_MAX_REF_SECONDS`, `_REF_NORMALIZE_DB`, `_REF_ENSURE_MAX`, `_TRIM_TAIL`, `_TAIL_WINDOW_SIZE`,
  `_TAIL_STD_THRESHOLD`, `_TAIL_MEAN_THRESHOLD`, `_NUM_CANDIDATES`, `_DECODE_MODE`。
  モデルの指定も `IRODORI_CHECKPOINT` / `IRODORI_HF_CHECKPOINT` / `IRODORI_CODEC_REPO` / `IRODORI_MODEL_DEVICE` /
  `IRODORI_CODEC_DEVICE` / `IRODORI_MODEL_PRECISION` / `IRODORI_CODEC_PRECISION` で行えます（コマンドラインが優先）
- 参照はリクエストでも指定できます（`ref_wav(s)`, `ref_latent(s)`, `ref_embed`, `no_ref`。組み合わせの検証も本家と同じ）。
  声フォルダの `*.pt` / `*.pth`（参照潜在）と、`voices.json` の `ref_latent(s)` / `no_ref` も使えます。
  `none` のほか `no_ref` / `no-ref` / `null` / `text-only` も参照なしの声です
- `response_format: "flac"` は純 C# のエンコーダーで作ります（可逆。WAV の約 4 割の大きさ。ffmpeg と libsndfile で
  デコードして WAV とビット単位で同じことを確認）。FLAC はデコードしながらではなく、でき上がってから返します
- `opus` は Ogg Opus（RFC 7845）です。符号化は Concentus（libopus の C# 移植、BSD-3-Clause）、Ogg への格納はこのリポジトリの実装で、
  64 kbps（VBR）、20 ms のフレームです。ffmpeg と libsndfile でエラーなくデコードでき、長さも WAV とサンプル単位で同じです
  （WAV の約 1/12 の大きさ。対数メルスペクトルの差 0.35、Whisper の書き起こしも同じ）
- `mp3` / `aac` は、PATH にある ffmpeg（または環境変数 `IRODORI_FFMPEG`）を別のプロセスとして使います（本家と同じ
  libmp3lame / aac）。ffmpeg は同梱もリンクもしていません。見つからないときは 400 と理由を返します
- `irodori.lora_adapter` で LoRA アダプターのフォルダを指定できます（[下記](#lora-アダプター)。TorchSharp 版のみ）
- Python 版との違い: 状態コードは以前のこのサーバーのまま（不明なモデル・声は 404。本家は 400 / 422）です

### 複数のモデル（v4 と v5 を並べて出す）

TorchSharp で動かすとき、サーバーは起動時のモデル（`irodori-tts`、v4.1 系）に加えて、次の 2 つを出します。
リクエストの `model` で選びます（`GET /v1/models` に全部が載ります）。

| モデル ID | 中身（既定） | 読み込み |
| --- | --- | --- |
| `irodori-tts` | `--checkpoint` / `--hf-checkpoint`（既定 v4.1-Small。GPU がなければ v4.1-Small-MF） | 起動時 |
| `irodori-tts-v5` | `Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only`（約 1.4 GB） | 最初のリクエストのとき（ダウンロードも） |
| `irodori-tts-v5-mf` | `Aratako/Irodori-TTS-v5-Small-MF`（4 ステップ・CFG なし。v5 より速く、読みの正確さと声の再現は少し下） | 同上 |

- 先に読み込んでおくには `POST /v1/models/{id}/load`（すぐ状態を返します）。状態は `/health` の `models[]`
  （`status`: `not_loaded` / `loading` / `loaded` / `failed`、`error`、GPU では `on_gpu` / `memory_saving`）
- v5 用のリクエストのオプション（`irodori.X` または最上位）: `voice_caption`、`style_caption`、`max_voice_len` / `max_style_len`、
  `cfg_scale_voice` / `cfg_scale_style` / `cfg_scale_tag`、`cfg_min_t_voice` / `cfg_min_t_style` / `cfg_min_t_tag`。`caption` は上記の v5 の規則で振り分けます
- オプション: `--no-v5` / `--no-v5-mf`（出さない）、`--v5-checkpoint <PATH>` / `--v5-hf-checkpoint <REPO>`、`--v5-model-name`、
  `--v5-model-precision`（既定は `--model-precision`）。MF 版は `--v5-mf-*` で同じく指定します
- 2 つ目以降のモデルは、ダウンロードしている間も 1 つ目のモデルで合成を続けます。モデルどうしでコーデックを共用するため（`DacVaeCodec.Share`）、
  合成は 1 本ずつです。ONNX 版のモデルを自動取得する PC（[下記](#サーバーによるモデルの自動取得)）でも、v5 は TorchSharp で動きます

### GPU のメモリへの載せ方

CUDA の GPU では、モデルを読み込む前の空きメモリを予算として、v4 と v5 が収まるように載せます（`GpuResidency.cs`）。

1. 設定どおりの精度で、すでに載っているモデルと一緒に収まる → そのまま載せる
2. 全部を省メモリの形（bf16）にすれば収まる → ほかのモデルも bf16 で読み直し、これも bf16 で載せる
3. それでも収まらない → ほかのモデルを GPU から外し、使うモデルだけを載せる（外したモデルは次のリクエストで数秒かけて読み直す）

- 「収まる」は、各モデルの重み + 共用部分（コーデック）1 回分 + 合成 1 本分の作業メモリ（`--gpu-workspace-mb`、既定 1536）で数えます。
  予算は `--gpu-memory-mb` で指定できます（既定: サーバーが何も読み込む前の空き）
- 6 GB の GPU（RTX 4050 Laptop）では、v4（fp32、約 3 GB）+ コーデック + v5（1.4 GB）が収まらず、共有メモリ（PC の RAM）に
  あふれて 5 秒の音声に 251 秒かかっていました。この仕組みで 2. の bf16 になり、同じ音声が 1.6 秒です
- 判断はログの `[gpu]` の行に、今の状態は `/health` の `models[].on_gpu` / `memory_saving` に出ます

### アプリに組み込む（ほかのアプリから起動する）

ほかのアプリ（読み上げソフトのプラグインなど）が、サーバーを子プロセスとして起動して使うための機能です。

| オプション・動き | 内容 |
| --- | --- |
| `--parent-pid <PID>` | そのプロセスが終わったら、サーバーも終わります（モデルが GPU のメモリを持ち続けないように） |
| `--log-file <PATH>` | コンソールなしで起動したとき、ログをファイルに書きます（ダウンロードの進み具合は行ごと） |
| 終了コード `3` | ポートが使われている。モデルを読む前に確かめて、すぐ終わります。起動する側は別のポートで起動し直せます |
| 終了コード `1` | オプションやモデルの指定の誤り（理由は標準エラー / ログ） |
| `--model-precision tf32` / `bf16` | CPU で動くことになったときは fp32 で動きます（起動する側は CUDA が使えるかを事前に知れないため） |
| `--model-precision int8` | 逆に CUDA で動くことになったときは fp32 で動きます（AVX2 のない CPU でも fp32） |
| ウォームアップ | GPU では、待ち受けを始めてから裏で 1 回合成します（`--no-warmup` で無効）。その後、声フォルダの全部の声の参照音声を処理します |
| `/health` | 起動の進み具合（`models[].status`、`onnx_model.state`）を UI に出すのに使えます |

- 状態をユーザーに見せる例: 起動後に `/health` を 1 秒ごとに読み、`models[].status` が `loading` の間は「読み込み中」、
  `onnx_model.state` が `downloading` の間は `downloaded_bytes / total_bytes` を表示する
- 声フォルダ（`--voices-dir`）は、アプリのデータフォルダなど、アプリを入れ直しても消えない場所を指定してください

### VOICEVOX から使う

`--voicevox` を付けると、VOICEVOX ENGINE 互換の API（`/version`、`/speakers`、`/audio_query`、`/synthesis` など）も出します。
声フォルダの声が話者に、サーバーのモデル（v4 / v5 / v5 高速）がスタイルになります。VOICEVOX にエンジンとして追加する
VVPP の作り方・使い方・制限は [for-voicevox/README.md](for-voicevox/README.md) を見てください。

```powershell
pwsh for-voicevox\build-vvpp.ps1      # → out\voicevox\Irodori-TTS-<版>.vvpp
```

### 配布用の発行（CPU 版を同梱し、CUDA 版は必要な PC だけが取得）

```powershell
dotnet publish src/IrodoriTts.Server -c Release -r win-x64 --self-contained true -p:TorchBackend=cpu -o out\irodori-tts
```

- 配布物は約 430 MB です。LibTorch は CPU 版だけを `libtorch-cpu\` に入れます（exe の隣には置きません）
- NVIDIA のドライバーがある PC では、初回の起動時に CUDA 版の LibTorch（nuget.org の `libtorch-cuda-12.8-win-x64` 2.10.0、
  約 2.7 GB）を `%LOCALAPPDATA%\IrodoriTts\runtime` へ取得し、以後はそれを使います。パッケージは nuget.org の SHA-512 で、
  分割された DLL はつなぎ直した後の SHA-256 で確かめます。途中で切れても続きから取り直します
- CPU 版と CUDA 版は torch_cpu.dll などが同名で、同じプロセスに両方が読み込まれると落ちます。そのため起動時に
  どちらか一方だけを、TorchSharp より先に読み込みます（`LibTorchRuntime`）
- 取得先はユーザーごとのフォルダなので、管理者権限（権限昇格）は要りません。環境変数 `IRODORI_TTS_CACHE` を設定すると、
  モデルと同じく `%IRODORI_TTS_CACHE%\runtime` に置きます（C ドライブが小さい PC 向け）
- 取得の前に空き容量を確かめます（取得中は約 6.8 GB、完了後は約 4.1 GB）。足りないとき・保存先が無いとき・
  ポリシーでユーザーフォルダの DLL が読み込めないときは、CPU で動きます
- `--no-cuda-download` で取得せずに CPU で動かします。`--cuda-runtime-dir <DIR>` で保存先を変えられます
  （torch_cuda.dll が入っているフォルダなら、ほかの PC から写したものをそのまま使います）
- 取得できなかったとき（オフラインなど）は CPU で動きます。`-p:TorchBackend=cuda` で発行すると、従来どおり CUDA 版を同梱します（約 4 GB）

## どの PC でも動かす（ONNX Runtime + WebGPU）

`IrodoriTts.Onnx` は libtorch を使わず、ONNX Runtime で推論します。WebGPU（Windows では D3D12 / Vulkan）経由で
**AMD・Intel・NVIDIA の GPU** を使えるほか、CPU でも動きます。

1. モデルを ONNX に書き出す（開発者が 1 回だけ。手順は [tools/onnx_export](tools/onnx_export/README.md)）
2. CLI に `--onnx-dir` を渡すと、`--backend auto`（既定）で次のように自動選択します

| PC | 選ばれる実行方式 |
| --- | --- |
| NVIDIA GPU（CUDA 版 CLI） | TorchSharp CUDA |
| 単体 GPU（AMD Radeon、Intel Arc など） | ONNX Runtime + WebGPU |
| 内蔵 GPU のみ / GPU なし | ONNX Runtime CPU（`--onnx-dir` がない場合は TorchSharp CPU + MeanFlow 版） |

内蔵 GPU は計測すると CPU より遅かったため（下表）、自動選択では使いません。`--backend onnx --webgpu-power low-power`
で明示的に使うことはできます。

### サーバーによるモデルの自動取得

`--onnx-dir` を渡さなくても、**NVIDIA 以外の単体 GPU**（AMD Radeon、Intel Arc など）の PC では、
`irodori-tts-server` が ONNX モデル（MeanFlow 版）を Hugging Face の
[mikasa0231/Irodori-TTS-v4.1-Small-MF-ONNX](https://huggingface.co/mikasa0231/Irodori-TTS-v4.1-Small-MF-ONNX) から自動で取得して切り替えます。
取得するのは、その PC で使うファイルだけです（リポジトリ全体は約 4.1 GB。WebGPU では約 3.4 GB、AVX-VNNI のある CPU では
int8 の DiT と int8 デコーダーの重みだけで約 2.2 GB、AVX2 だけの CPU では約 3.4 GB）。

1. 起動直後は、すぐ使える TorchSharp CPU + MeanFlow 版で受け付けます
2. 裏でリポジトリの `main` をコミットに解決し、そのコミットのファイルを `%LOCALAPPDATA%\IrodoriTts\onnx`
   （`IRODORI_TTS_CACHE` があればその下の `onnx`）に取得します。ファイルごとに Hub の示すハッシュ（大きいファイルは SHA-256、
   ほかは git の blob ID）を確かめ、途中で切れたら続きから取り直します。ファイルは、ランタイムがそのデバイスとオプション
   （`--onnx-dit-float` / `--onnx-decoder-fp32`）で開くもの（`OnnxInferenceRuntime.FilesToOpen`）を選びます。
   あとでオプションやデバイスが変わって別のファイルが要るようになったら、その分だけを取得した版に足します
3. そろったら完了の印を書き、ONNX モデルを読み込んでウォームアップし、合成の合間に切り替えます
   （合成中のリクエストは終わるのを待ちます）。以前のエンジンは解放します
4. 次回からは最初から ONNX モデルで起動します。リポジトリが更新されると、**変わったファイルだけ**を取得し
   （同じファイルは手元の版から複写）、切り替えて古い版を消します。以前の GitHub Releases の分割 ZIP で取得したものがあれば、
   同じファイルはそこから複写し、最後に消します

進み具合は `/health` の `onnx_model`（`state`: pending / checking / downloading / verifying / loading / ready / failed、
`downloaded_bytes` / `total_bytes`）で分かります。失敗しても今のエンジンのまま動き続けます。

| オプション | 内容 |
| --- | --- |
| `--no-onnx-download` | 取得・更新しない（取得済みのものは使う） |
| `--onnx-auto` | NVIDIA や単体 GPU のない PC でも使う（単体 GPU がなければ CPU で動かす） |
| `--onnx-repo <REPO>` / `--onnx-revision <REV>` | 取得元の Hugging Face のリポジトリ（`IRODORI_ONNX_REPO`）/ ブランチ・タグ・コミット（`IRODORI_ONNX_REVISION`、既定 `main`） |
| `--onnx-store <DIR>` | 保存先 |

`--onnx-dir`・`--checkpoint`・`--hf-checkpoint`・`--model-device` を指定したときは、指定のとおりに動き、取得もしません。
配布するリポジトリは [tools/onnx_export/publish_onnx_hf.py](tools/onnx_export/README.md) で作ります。モデルカードと `LICENSES/` に、
元のモデルのライセンス（MIT: Aratako, SB Intuitions / Apache-2.0: Meta の DACVAE）と倫理上の制限を入れています。

```powershell
irodori-tts --onnx-dir D:\models\irodori-v4.1-small-mf-onnx --text "こんにちは。" --ref-wav reference.wav --output-wav out.wav
```

ライブラリから使う場合:

```csharp
using IrodoriTts;
using IrodoriTts.Onnx;

bool gpu = OnnxInferenceRuntime.HasDiscreteWebGpu();
using var tts = OnnxInferenceRuntime.Load(new OnnxRuntimeOptions
{
    ModelDirectory = @"D:\models\irodori-v4.1-small-mf-onnx",
    Device = gpu ? OnnxDevice.WebGpu : OnnxDevice.Cpu,
});
var result = tts.Synthesize(new SamplingRequest { Text = "こんにちは。", NoRef = true });
```

必要なパッケージは `Microsoft.ML.OnnxRuntime` と `Microsoft.ML.OnnxRuntime.EP.WebGpu` です（`IrodoriTts.Onnx` が参照済み）。

**実測（MeanFlow 版、10 秒の音声、参照音声 + キャプション、2 回目以降。下記のアテンション修正より前の書き出し）**

| 実行方式 | 合計 | Python 版との一致（同じ初期ノイズ） |
| --- | --- | --- |
| ONNX / WebGPU / RTX 4050（DiT fp32） | 約 2.1 秒 | SNR 82 dB（実質一致） |
| ONNX / WebGPU / RTX 4050（DiT fp16） | 約 1.8 秒 | SNR 19 dB（fp16 の丸め差） |
| ONNX / CPU（i7-13700H, DiT fp32） | 約 9.3 秒 | SNR 83 dB |
| ONNX / WebGPU / Intel Iris Xe（内蔵, DiT fp16） | 約 21.5 秒 | SNR 19 dB |
| 参考: TorchSharp CUDA bf16 | 約 1.3 秒 | — |

通常版（RF 40 ステップ）は ONNX / WebGPU / RTX 4050 で約 18 秒（初回実行）かかります（アテンション修正後は 17.5 秒の音声で約 14 秒）。
NVIDIA GPU では TorchSharp CUDA のほうが大幅に速いので、自動選択でもそちらを使います。

アテンションの書き出し方（17.5 秒の音声、参照音声 + キャプション、RTX 4050 での実測）:

- マスク付きアテンションをそのまま書き出すと、全部マスクされた行を 0 にするための `IsNaN` が入ります。
  WebGPU には `IsNaN` がないため、アテンション層ごとにスコア行列を CPU に送って戻していました（DiT の 1 ステップ 276 ms のうち約 155 ms）。
  書き出しスクリプトはマスクをスコアに足し込む形で書き出すので、`IsNaN` は入りません（Irodori のマスクは、結果に使う行には必ず有効なキーが残ります）
- 効果: DiT の 1 ステップ 225 ms → 103 ms。合計は MeanFlow 版 3.7 秒 → 2.5 秒、通常版（RF, DiT fp16）33〜43 秒 → 14 秒、
  CPU 実行（MeanFlow 版）18.2 秒 → 15.8 秒。音声は修正前とほぼ同じです（MeanFlow 版で SNR 79 dB）
- **以前に書き出したモデルフォルダには効きません。** `export_onnx.py --only text_encoder speaker_encoder duration dit_context dit_step_kv` で書き出し直してください。
  `IsNaN` が残っていると、書き出し時に `[warn]` を表示します

デコーダー（潜在 → 波形。MeanFlow 版では合成時間の大半）の高速化（17.5 秒の音声、RTX 4050 での実測）:

| | WebGPU | CPU |
| --- | --- | --- |
| 以前（区切りの前後 12 フレームを重ねる） | 1.83 秒 | 13.3 秒 |
| 重ねる量を 8 フレームに | 1.74 秒 | — |
| ＋ 転置畳み込みを通常の畳み込みに書き換えた書き出し（fp32） | 1.38 秒 | 11.3 秒 |
| ＋ fp16 のデコーダー（WebGPU の既定） | **0.91 秒** | （使わない） |

- デコーダーの受容野は前後 8 フレームに収まり、8 フレーム重ねれば 12 フレームとビット単位で同じ結果になります（6 では変わる）
- 書き出しでは、アップサンプリングの転置畳み込み（stride s, kernel 2s）を、2 タップの通常の畳み込み（出力 s 倍のチャンネル）と
  並べ替えに置き換えます（数学的に同じ。PyTorch で差 8e-7、WebGPU ではビット単位で同じ音声）。WebGPU・CPU とも速くなります
- `dacvae_decoder_fp16.onnx` があれば WebGPU ではそちらを使います（`--onnx-decoder-fp32` / `OnnxRuntimeOptions.DecoderFp16 = false` で無効）。
  fp32 のデコーダーとの差は SNR 44 dB（PyTorch で fp16 にしたときは 57 dB）。Intel Iris Xe（WebGPU）でも正しく動き、24.8 秒 → 17.9 秒でした。
  WebGPU の fp16 の転置畳み込みは結果が壊れる（14 dB）ため、上の書き換えは fp16 を使う前提にもなっています
- 以前のモデルフォルダでも重ねる量の変更は効きます。書き換えと fp16 は `export_onnx.py --only dacvae_decoder` で書き出し直すと使えます

メモリと CPU（MeanFlow 版、17.5 秒の音声、WebGPU / RTX 4050 での実測）:

- デコードは TorchSharp 版と同じく区切って行います（`OnnxInferenceRuntime.DecodeChunkFrames`）。
  GPU メモリの最大使用量が 5.8 GB から 5.0 GB に、プロセスのメモリが 9.9 GB から 6.6 GB に減ります
- GPU メモリをさらに減らしたいときは `--onnx-encoders-on-cpu`（`OnnxRuntimeOptions.EncoderDevice = OnnxDevice.Cpu`）を指定します。
  5.0 GB から 3.3 GB に減る代わりに、1 回あたり約 1 秒遅くなります
- ONNX Runtime のスレッドは、仕事を待つ間に空回りしない設定にしています。CPU 使用率は WebGPU で 10% → 2%、
  CPU 実行では 71% → 35% に下がり、CPU 実行は 22.4 秒から 16.3 秒に速くなりました

テキストの詰め物と文脈の K/V（17.5 秒の音声、参照音声 + キャプション、WebGPU / RTX 4050 での実測、2 回目以降）:

- Python 版はテキストとキャプションを `max_text_len`（256）まで詰め物で埋め、DiT は毎ステップその詰め物にもアテンションを
  計算します。C# 版は最も長い行の長さまでしか埋めません（切り詰めは `max_text_len` のまま）。詰め物はマスクで
  アテンションから外れるので、有効な位置の結果は変わりません（TorchSharp CPU fp32 で切り詰めの有無を比べて SNR 99 dB）。
  書き出し直しは不要で、TorchSharp 版にも効きます
  - ONNX 通常版（RF, DiT fp16）の DiT: 12.1 秒 → 8.0 秒、MeanFlow 版: 0.54 秒 → 0.40 秒
  - TorchSharp CPU（通常版、5 秒の音声）: 44.1 秒 → 33.5 秒
  - fp16 の通常版は 40 ステップで丸め差が広がるため波形は一致しませんが、メルスペクトルの差（対数の平均絶対差）は 0.43 で、
    シードを変えたときの 4.8 よりずっと小さく、同じ発話です
- 文脈（テキスト・話者・キャプション）の K/V は `x_t` と `t` によらないので、Python 版は 1 回だけ計算して使い回します
  （`build_context_kv_cache`）。以前の `dit_step.onnx` は毎ステップ全層で計算し直していたので、書き出しを
  `dit_context.onnx`（K/V を計算）と `dit_step_kv.onnx`（K/V を受け取る 1 ステップ）に分けました。
  K/V は GPU に置いたまま（IOBinding）各ステップに渡します。音声は分ける前とビット単位で同じです
  - DiT: 通常版 7.9 秒 → 7.6 秒、MeanFlow 版 0.40 秒 → 0.38 秒、CPU 実行（MeanFlow 版）2.8 秒 → 2.5 秒
  - `SpeakerKvScale` / `SpeakerKvMinT` / `SpeakerKvMaxLayers` に対応しました（話者の K/V に掛ける係数を `dit_context.onnx` に渡します）。
    TorchSharp 版と同じ初期ノイズで比べたメルスペクトルの差は、指定なしで 0.025、`SpeakerKvScale=1.5` で 0.032 です
  - `dit_step.onnx` しかない以前のモデルフォルダもそのまま動きます（`SpeakerKvScale` は無視）。
    `export_onnx.py --only dit_context dit_step_kv` で書き出すと新しい形になります

ONNX 版の制限:

- 初期ノイズは独自の乱数生成器で作るため、同じシードでも TorchSharp 版・Python 版とは別の音声になります
  （`OnnxRuntimeOptions.NoiseGenerator` で外部のノイズを与えることはできます）
- `RefLatents`（`.pt` の参照潜在）は未対応です。`SpeakerKvScale` は `dit_context.onnx` のある（新しく書き出した）モデルフォルダでのみ使えます
- v4 系（ModernBERT を使うチェックポイント）のみ対応です（v4-Large の T5Gemma 2 は TorchSharp 版のみ）
- DirectML は検証時に実行時エラーとなったため対応していません（DirectML 自体も機能追加が止まっています）
- AMD の GPU は手元に実機がなく、動作は未確認です（この PC の NVIDIA と Intel の GPU では WebGPU 経由で確認済み）

## v4-Large

`Aratako/Irodori-TTS-v4-Large` は、テキストとキャプションのエンコーダーに Google の T5Gemma 2（`google/t5gemma-2-1b-1b`）の
双方向テキストエンコーダーを使います。トークナイザーも Gemma の BPE です。

```powershell
irodori-tts --hf-checkpoint Aratako/Irodori-TTS-v4-Large --model-device cuda --model-precision bf16 `
            --text "こんにちは。" --caption "落ち着いた女性の声" --ref-wav reference.wav --output-wav out.wav
```

- 移植したもの: `Model/T5Gemma2.cs`（GQA のアテンション、Gemma の RMSNorm `x*(1+w)`、前後の正規化、
  層の種類ごとの RoPE（全体: θ=1e6・線形 8 倍、スライディング: θ=1e4）、双方向のスライディングウィンドウ、EOI トークンの埋め込み）と
  `Text/BpeTokenizer.cs`（追加トークンの最長一致、`Replace` 正規化、順位順のマージ、`byte_fallback`、`fuse_unk`）
- 検証（CPU, fp32）:
  - トークナイザー: HF `tokenizers` と 97 例（絵文字・特殊トークン・未知文字・制御文字・空白・ランダム文字列）で完全一致
  - テキストエンコーダー: `transformers.T5Gemma2TextEncoder`（5.12.1）と、`max_length` まで詰め物した入力でビット単位で一致。
    最も長い行までの詰め物（C# 版の動作）では最大誤差 1.3e-5（ピーク 17）。421 トークンの入力でウィンドウの境界も確認
  - チェックポイントの 1391 個のテンソルすべてが、C# のモデルのパラメーター名・形と一致
  - 同じ構造で小さくしたランダムなモデルで、`InferenceRuntime` の全経路（BPE トークナイザー → T5Gemma 2 → 話者パッチ 4 →
    尺予測 `token_sum_dual_adarn_zero_no_aux` → RF サンプリング → デコード、参照なし・空のキャプションも）が動くことを確認
- 実際の重みでの合成: 量子化版 `Aratako/Irodori-TTS-v4-Large-Quantized`（int8-weight-only、3.8 GB）を CPU（4 コア、メモリ 15 GB）で
  合成し、Whisper で書き起こして文のとおりに読めていることを確認しました（最大メモリ 9.3 GB、8 ステップで 30 秒）。
  fp32 版（重み 13 GB）は GPU + bf16（約 6.6 GB）か、メモリの多い PC で使ってください
- ONNX 版は未対応です

## 量子化チェックポイント

本家の `quantize_checkpoint.py` で作られた torchao の量子化チェックポイント（`Aratako/Irodori-TTS-v4.1-Small-Quantized`、
`Aratako/Irodori-TTS-v4-Large-Quantized` の各フォルダ）をそのまま読めます。torchao は不要です（ファイルの形式を読んで C# で実装）。

```powershell
irodori-tts --hf-checkpoint Aratako/Irodori-TTS-v4-Large-Quantized/int8-weight-only --text "こんにちは。" --caption "落ち着いた女性の声" --no-ref --output-wav out.wav
```

| 種類 | 対応 | 動き |
| --- | --- | --- |
| `int8-weight-only` | ○ | 重みは int8 のままメモリに置き、層ごとに計算の精度へ戻してから掛けます |
| `int8-dynamic` | ○ | 重みは同じ。torchao は入力も int8 にして掛けますが、C# 版は入力を浮動小数点のまま掛けます（より精密で、結果は少し違う） |
| `float8-weight-only` / `float8-dynamic` | ○ | 同じく float8（e4m3）のまま置きます。dynamic の入力の量子化はしません |
| `int4-weight-only` | × | GPU 向けの詰め方（tile packed）のため未対応 |

- 検証: torchao 0.16 自身が読んだ重み（`unflatten_tensor_state_dict` → `dequantize()`、bf16）と、332 層すべてでビット単位で一致
  （`tools/parity/gen_quant_ref.py`）
- v4.1-Small（RF、8 ステップ、同じシード）の fp32 版との違い（対数メルスペクトルの平均絶対差。シードを変えたときは 2.9）:
  int8 は 0.17（同じ発話）、float8 は 1.4。Whisper の書き起こしは fp32 と int8 で同じ、float8 は一部が崩れました。float8 より int8 をおすすめします
- CPU（4 コア）でのメモリと速度: fp32 は最大 5.2〜5.5 GB、int8 は 3.5〜3.9 GB。サンプリングは重みを戻す分だけ遅くなります
  （fp32 5.2 秒 → int8 6.3 秒、float8 8.7 秒）。量子化されていない層は、チェックポイントの bf16 から指定の精度に戻します

## LoRA アダプター

本家の LoRA 学習（`train.py` + `configs/*_lora.yaml`）で保存されたアダプターのフォルダ（`adapter_config.json` と
`adapter_model.safetensors` / `adapter_model.bin`）を、ベースのモデルにマージせずに使えます。

```powershell
irodori-tts --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small --lora-adapter D:\lora\checkpoint_final --text "こんにちは。" --ref-wav ref.wav --output-wav out.wav
```

- リクエストごとに切り替えられます（`SamplingRequest.LoraAdapter`、サーバーでは `irodori.lora_adapter`）。`none` / `off` / `base` などで
  ベースのモデルに戻ります。一度読んだアダプターは保持し、2 回目以降は参照を差し替えるだけです（初回の読み込みは約 0.2 秒）
- 各層は `y = W x + b + B(A x) · lora_alpha / r` を計算します（rsLoRA は `/ sqrt(r)`、`rank_pattern` / `alpha_pattern` にも対応）。
  `modules_to_save`（尺予測器など）とアダプターに入ったバイアスは、使う間だけ値を差し替え、外すと元の値に戻します。
  量子化したベースのモデルにも使えます
- 検証: 本家のモデルに本家の `apply_lora`（PEFT 0.21）でランダムなアダプターを付けた出力（テキスト状態・DiT の速度・尺予測）と、
  DiT 用（`diffusion_attn_mlp` + 尺予測器）とテキストバックボーン用（`pretrained_backbone_attn_mlp` + バイアス）の 2 種類で一致
  （相対誤差 1e-4 以内）。外した後はベースの出力とビット単位で同じ（`tools/parity/gen_lora_ref.py`）
- 未対応: DoRA、Embedding / Conv への LoRA、ONNX 版

## テスト

```powershell
dotnet test
```

- `IrodoriTts.Tests`: テキスト正規化・トークナイザ・尺特徴量（Python 版のゴールデンデータ）と音声 DSP。
  トークナイザのテストは `IRODORI_TOKENIZER_DIR`（`tokenizer.json` のあるフォルダ）か HF キャッシュがあるときに実行。
  `IRODORI_TEST_CODEC`（`weights.pth`）を設定すると、区切ったデコードが一度のデコードと一致するかも確認。
  v4-Large の BPE トークナイザーのテストは `IRODORI_BPE_TOKENIZER_DIR` か HF キャッシュがあるときに、T5Gemma 2 のテストは
  `IRODORI_TEST_T5GEMMA2_BACKBONE`（バックボーンの重み）と `IRODORI_TEST_T5GEMMA2_REF`（`tools/parity/gen_t5gemma2_ref.py` の出力）で実行。
  量子化チェックポイントのテストは `IRODORI_TEST_QUANT_CHECKPOINTS`（`model.safetensors=参照.safetensors` を `;` 区切り。
  参照は `tools/parity/gen_quant_ref.py` で作成）で、LoRA のテストは `IRODORI_TEST_LORA_CHECKPOINT`（ベースの model.safetensors）と
  `IRODORI_TEST_LORA_DIR`（`tools/parity/gen_lora_ref.py` の出力フォルダ）で実行
- `IrodoriTts.Server.Tests`: HTTP サーバーの全 API（VOICEVOX 互換 API・複数のモデル・GPU のメモリ配分を含む。偽エンジンで GPU 不要）。
  `IRODORI_TEST_CHECKPOINT`（`model.safetensors`）と `IRODORI_TEST_CODEC`（`weights.pth`）を設定すると、
  実モデルで HTTP → 合成 → WAV まで通すテストも実行（MeanFlow 版なら CPU で数十秒）

## Python 版との違い・未対応

- **学習系は未移植**: `train.py`、LoRA 学習、Speaker Inversion の学習、MeanFlow 蒸留、`prepare_manifest.py`
- **LoRA アダプタの動的ロード**（`--lora-adapter`）は TorchSharp 版のみ（[下記](#lora-アダプター)）。ONNX 版は未対応
- **torchao 量子化チェックポイント**は int8 / float8 に対応（[下記](#量子化チェックポイント)）。int4-weight-only は未対応
- **`.pt` 形式の学習チェックポイント**は未対応（safetensors に変換して使用）。参照潜在（`--ref-latent` の `.pt`）は読めます
- **SilentCipher 透かし**は入りません（Python 版でもパッケージ未導入時は透かしなしで出力されます）
- `torch.compile` / FlashAttention-3 による高速化は使っていません（SDPA を使用）
- 入力音声は WAV のみ（PCM 8/16/24/32bit, float 32/64bit）。MP3 などは事前に WAV へ変換してください
- 出力 WAV は既定で 16-bit PCM（`--float-wav` で 32-bit float）
- Gradio UI は移植していません

## ライセンス

コードは元リポジトリと同じ MIT License です（`LICENSE` を参照、Copyright (c) 2026 Aratako）。
モデルの重みのライセンスは各 HuggingFace モデルカード（[Irodori-TTS-v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) など）に従ってください。
v4-Large は Google の T5Gemma 2 を含むため、Gemma の利用規約（Gemma Terms of Use / Prohibited Use Policy）にも従ってください。

- 移植したコードは、本家（Irodori-TTS / Irodori-TTS-Server、MIT）からの移植と、ファイル形式・論文・仕様（safetensors、
  torchao の量子化の格納形式、PEFT の LoRA、T5Gemma 2 / Gemma のトークナイザー、FLAC、Ogg / Opus の RFC）からの独自の実装です。
  他のライセンスのコード（torchao は BSD-3-Clause、PEFT・transformers は Apache-2.0）は写していません。これらは
  `tools/parity` の検証スクリプトで、比較の相手として使うだけです（配布物には入りません）
- サーバーと CLI の発行物には、含まれるすべての第三者のファイルのライセンスを `license\`（`src/IrodoriTts.Server/license/README.txt`）として
  同梱します。ONNX Runtime の WebGPU EP に入っている `dxil.dll` は Microsoft の再頒布可能コードで、受け取る人・再配布する人には
  その条件（Microsoft とそのソフトウェアを保護する条件）が付きます。`dxcompiler.dll` は LLVM の NCSA ライセンスです
- 依存を加えるときは MIT / BSD などの許容型のものに限り、GPL / LGPL のもの（LAME、ffmpeg など）はリンク・同梱しません
