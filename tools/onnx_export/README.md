# ONNX 書き出し（IrodoriTts.Onnx 用）

`IrodoriTts.Onnx`（ONNX Runtime + WebGPU / CPU）で使うモデル一式を書き出します。
**書き出しは開発者が 1 回行うだけ**で、エンドユーザーの PC には Python は不要です。
書き出したフォルダをアプリと一緒に配布してください（モデルの重みのライセンスは各モデルカードに従ってください）。

## 準備

1. [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) の Python 環境（`uv sync --extra cpu` など）
2. 追加パッケージ: `uv pip install onnx onnxscript onnxruntime`
3. チェックポイント `model.safetensors`（同じフォルダに `tokenizer/`）と DACVAE の `weights.pth`

## 実行

```bash
python export_onnx.py --irodori-repo /path/to/Irodori-TTS \
    --checkpoint /path/to/Irodori-TTS-v4.1-Small-MF/model.safetensors \
    --codec /path/to/Semantic-DACVAE-Japanese-32dim/weights.pth \
    --out ./irodori-v4.1-small-mf-onnx
```

- 対応: v4 系（事前学習テキストエンコーダ = ModernBERT を使うチェックポイント）。通常版・MeanFlow 版の両方
- `--dit-precision auto`（既定）: MeanFlow 版は fp32（Python と実質一致）、通常版は fp16（40 ステップを高速化）
- `--only dit_context dit_step_kv ...` で一部だけ書き出し直せます（DiT を選ぶと int8 版も書き出し直します）
- `--legacy-dit-step` で以前の `dit_step.onnx`（文脈の K/V を毎ステップ計算する 1 ファイル版）も書き出します。
  今のランタイムは `dit_context.onnx` があればそちらを使い、なければ `dit_step.onnx` を使います
- `dit_step_kv.onnx` は書き出し時に、元の `forward_with_encoded_conditions` と同じ結果になるかを確かめます（`[check]`）
- 所要時間は約 3 分、出力は約 3〜4.5 GB

出力フォルダ:

| ファイル | 内容 |
| --- | --- |
| `irodori_onnx.json` | モデル・コーデック・推論設定 |
| `tokenizer/` | トークナイザ（チェックポイントからコピー） |
| `text_embedding.safetensors` | ModernBERT の単語埋め込み表（C# 側で参照） |
| `text_encoder.onnx` | ModernBERT + テキスト/キャプション射影 |
| `speaker_encoder.onnx` | 参照音声の潜在 → 話者状態 |
| `duration.onnx` | 尺予測 |
| `dit_context.onnx` | DiT の各層の文脈（テキスト・話者・キャプション）の K/V。リクエストごとに 1 回 |
| `dit_step_kv.onnx` | DiT の 1 ステップ（速度予測）。文脈の K/V を入力に取る |
| `dacvae_encoder.onnx` / `dacvae_decoder.onnx` | コーデック |
| `dacvae_decoder_fp16.onnx` | デコーダーの fp16 版（入出力は float32）。WebGPU で使う。`--no-decoder-fp16` で書き出さない |
| `dacvae_decoder_weights.safetensors` | デコーダーの重み（weight norm を適用、畳み込みは fp16 で 131 MB）。ONNX のグラフではなく、CPU でランタイム自身の int8 デコーダー（`IrodoriTts.Codec.Int8Decoder`、AVX2 が要る）が読む。`--no-decoder-int8` で書き出さない |
| `dit_context_int8.onnx` / `dit_step_kv_int8.onnx` | DiT の int8 版（重みは出力チャンネルごとのスケールで int8、入力は呼び出しごとに量子化）。CPU で使う（AVX-VNNI / AVX512-VNNI がある CPU のみ。AVX2 だけの CPU では ONNX Runtime の int8 の積が飽和しうるため、実行時は fp32 の DiT を選ぶ）。fp32 から作る（通常版の fp16 の DiT は fp32 で書き出し直してから量子化）。`--no-dit-int8` で書き出さない |

## WebGPU 対策として行っている書き換え

ONNX Runtime 1.30 + WebGPU EP 0.4.0 では、次の状況でエラーメッセージなしにプロセスが強制終了しました（0xC0000409）。
書き出しスクリプトはこれらを自動で回避します。

- bool テンソルに対するデータ移動系の演算（`Slice`, `Unsqueeze` など）→ int32 に変換して実行
- bool のグラフ入出力が CPU と GPU の両方の演算から使われる → 入出力のマスクは int32（0/1）で受け渡し
- 315 MB の単語埋め込み表に対する `Gather`（GPU のバッファ上限超過）→ 埋め込みはグラフ外（C#）で参照
- `int(query_len)` による可変長軸の固定化 → 書き出し後に可変長のはずの軸が固定されていないか検査
- マスク付きアテンションの `IsNaN`（全部マスクされた行を 0 にする処理）→ WebGPU にないため層ごとに CPU と往復していた。
  マスクをスコアに足し込む形で書き出す（DiT 1 ステップ 225 ms → 103 ms）。`IsNaN` が残ると書き出し時に `[warn]` を表示
- デコーダーの転置畳み込み（stride s, kernel 2s）→ 2 タップの通常の畳み込みと並べ替え（多相分解。数学的に同じ）。
  WebGPU の fp16 の転置畳み込みは結果が壊れ（stride 10 の層で CPU との差が 14 dB）、fp32 でも通常の畳み込みのほうが速い。
  書き出し時に元の転置畳み込みとの差を `[check]` で表示します
- デコーダーの Snake 活性化の `sin(...)**2` は `s * s` で書き出す（WGSL の `pow` は負の底で未定義）

デコーダーは、CPU では int8 デコーダー（`dacvae_decoder_weights.safetensors`）、WebGPU では `dacvae_decoder_fp16.onnx`、
AVX2 のない CPU と `--onnx-decoder-fp32` では `dacvae_decoder.onnx` を使います。サーバーが自動で取得するときは、
このうち使うものだけを取得します（`OnnxInferenceRuntime.FilesToOpen`）。

## 検証（verify/）

書き出したフォルダ（または公開したリポジトリを取得したもの）を、元の PyTorch のモデルと比べます。16 文 × 2 シード
（参照音声あり・なし、キャプションあり・なしを順に割り当て）を、同じ初期ノイズで合成します。

```bash
# 1. PyTorch（CPU, fp32）で参照を作る。別のシードの版（torch_alt）も作り、同じ文の別テイクとの差の目安にする
python verify/make_reference.py --irodori-repo <Irodori-TTS> --checkpoint <model.safetensors> --codec <weights.pth> \
    --voices <女声4.wav と 男声1.wav のあるフォルダ> --out <作業フォルダ>
# 2. ONNX の各構成（fp32 / int8 の DiT / int8・fp16 のデコーダー / CPU と WebGPU の既定）で合成する
dotnet run --project ../parity/ParityCheck -c Release -- onnx <ONNX のフォルダ> <作業フォルダ>
# 3. 尺の差、SNR、log-mel の差、ASR（TKU410410103/hubert-large-japanese-asr、ひらがな）の CER を出す
python verify/score.py <作業フォルダ> --markdown <作業フォルダ>/score.md
```

初期ノイズは、PyTorch と同じ `torch.Generator("cpu").manual_seed(seed)` からの `randn` を TorchSharp で作って
ランタイムに渡します（`OnnxRuntimeOptions.NoiseGenerator`）。CER は、読みと認識結果の両方で、同じ音の書き分け
（は／わ、へ／え、を／お、ぢ／じ、づ／ず）をそろえてから数えます。

## 配布（publish_onnx_hf.py）

書き出したフォルダを、サーバーが取得する Hugging Face のモデルリポジトリとして公開します（`hf auth login` でログインしておくか、
`HF_TOKEN` を設定）。

```bash
python publish_onnx_hf.py --model-dir D:\models\irodori-v4.1-small-mf-onnx --repo mikasa0231/Irodori-TTS-v4.1-Small-MF-ONNX
python publish_onnx_hf.py ... --dry-run   # README.md と LICENSES/ を書くだけ
python publish_onnx_hf.py ... --verification verification.md   # モデルカードの「検証」の節（測った条件と verify/ の結果）
python publish_onnx_hf.py ... --export-revision 0036ec1   # 前に書き出したフォルダ（Hub から取得したものなど）のカードを作り直すとき
```

- モデルカードのファイルの表と、構成ごとの取得量の表は、フォルダの実際のファイルサイズから作ります。`--verification` を
  渡さないと、「検証」の節は「まだ測っていません」になります
- フォルダに `README.md`（モデルカード: 中身、元のモデル、ライセンス、倫理上の制限）と `LICENSES/`（`licenses/` のライセンス本文と
  一覧）を書き、フォルダ全体を 1 つのコミットとしてアップロードします。フォルダにないファイルは同じコミットでリポジトリから消します
- サーバー（`OnnxModelStore`）は `main` をコミットに解決して、そのコミットのファイルを取得します。ファイルごとに Hub の示す
  ハッシュを確かめ、手元の版と同じファイルは複写するので、更新では変わったファイルだけが届きます。取得するのは、その PC の
  デバイスとオプションで使うファイルだけです
- ライセンス: MIT（Aratako: Irodori-TTS と Semantic-DACVAE、SB Intuitions: modernbert-ja-310m）と Apache-2.0（Meta: DACVAE）。
  再配布の条件（ライセンス本文と著作権表示を添える、Apache-2.0 の部分は変更点を示す）は、`LICENSES/` とモデルカードで満たします
