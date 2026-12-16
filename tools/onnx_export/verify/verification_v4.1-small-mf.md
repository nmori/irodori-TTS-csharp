元のモデル（PyTorch、CPU、fp32）と比べました（2026-12-16。測ったのは、このリポジトリのコミット `7d88048` のファイルです）。
**同じ文・同じ条件・同じ初期ノイズ**で合成し、ONNX の各構成の出力を PyTorch の出力と比べています。

- 16 文 × 2 シード = 32 件。参照音声あり（女声・男声）・なし、キャプションあり・なしを順に割り当て。MeanFlow 4 ステップ、CFG は既定値
- ONNX は Irodori-TTS-csharp のランタイム（ONNX Runtime 1.30、CPU は Core i7-13700H、WebGPU は RTX 4050 Laptop）。
  初期ノイズは PyTorch と同じ `torch.Generator("cpu").manual_seed(seed)` の `randn` を渡しています
- PyTorch 同士の別シード（同じ文の別テイク）も並べ、差の大きさの目安にしています
- CER は ASR（[TKU410410103/hubert-large-japanese-asr](https://huggingface.co/TKU410410103/hubert-large-japanese-asr)、
  ひらがなで出力）の認識結果と文の読み（計 868 文字）の文字誤り率。助詞の「は／わ」「へ／え」と、を／お・ぢ／じ・づ／ず の書き分けはそろえて数えます（助詞でない「は」は区別します）。
  ASR 自体の誤り（「十時」を「じゅうとき」と読むなど）を含むので、PyTorch の値との差を見てください

| 構成 | DiT | デコーダー | 尺の差（フレーム） | SNR（中央値 / 最小） | log-mel の差（主な帯域 / 全帯域） | CER | PyTorch より誤りが多い件数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PyTorch（基準） | fp32 | fp32 | — | — | — | 7.4% | — |
| PyTorch・別シード（参考） | fp32 | fp32 | — | −2.9 / −7.1 dB | 18.5 / 14.7 dB | 8.3% | 11 / 32 |
| ONNX fp32（CPU） | fp32 | fp32 | 0.1 以内 | 61.2 / 32.9 dB | 0.02 / 0.01 dB | 7.3% | 0 / 32 |
| ONNX、int8 の DiT だけ | int8 | fp32 | 0.1 以内 | 6.6 / −0.2 dB | 2.37 / 1.58 dB | 6.9% | 3 / 32 |
| ONNX、int8 デコーダーだけ | fp32 | int8 | 0.1 以内 | 31.9 / 25.6 dB | 0.31 / 0.63 dB | 7.6% | 2 / 32 |
| ONNX、fp16 デコーダーだけ（CPU で実行） | fp32 | fp16 | 0.1 以内 | 58.0 / 32.9 dB | 0.02 / 0.02 dB | 7.3% | 0 / 32 |
| **CPU の既定**（AVX-VNNI） | int8 | int8 | 0.1 以内 | 6.6 / −0.2 dB | 2.40 / 1.88 dB | 6.9% | 4 / 32 |
| **WebGPU の既定** | fp32 | fp16 | 0.1 以内 | 40.5 / 32.8 dB | 0.14 / 5.35 dB | 7.5% | 2 / 32 |

- **尺**（`duration`）: PyTorch と ONNX の予測フレーム数の差は、ログに出る桁（0.1 フレーム = 4 ms）以内でした（32 件中 28 件は同じ値）
- **fp32 の変換**: SNR の中央値 61 dB で、波形として実質一致します。参照音声なしでは中央値 95 dB、参照音声ありでは
  41〜47 dB（最小 33 dB）です。参照音声の経路を部品ごとに比べると、音量の正規化は 127 dB、`dacvae_encoder` の潜在は
  68 dB、`speaker_encoder` は 113 dB で一致していて、エンコーダーの fp32 の計算順の差が話者の CFG（scale 5）で
  増幅されたものと見ています
- **int8 の DiT**（MeanFlow の少ないステップでの影響）: SNR 6.6 dB で、波形は一致しません。サンプリングの道筋が少し変わり、
  同じ文の少し違うテイクになります。ただし別シードの PyTorch（log-mel の差 18.5 dB）よりはずっと近く（2.4 dB）、
  CER は 7.4% → 6.9% と悪くなっていません（この件数では ASR のゆれの範囲です）
- **int8 デコーダー**: 同じ潜在からの波形で SNR 約 32 dB です。主な帯域の log-mel の差は 0.3 dB で、CER は変わりません
- **fp16 デコーダー**: CPU で動かすと SNR 67 dB（ONNX の fp32 デコーダーとの比較）です。WebGPU（RTX 4050、DiT も GPU）では CPU の fp32 との比較で 42 dB で、
  全帯域の log-mel の差（5.35 dB）が大きく見えますが、主な帯域では 0.14 dB です。差は 12 kHz より上のほぼ空の帯域に乗る、
  約 −87 dBFS の平らな雑音（WebGPU の fp16 演算の丸め）でした

測っていないもの: 通常版（RF、40 ステップ、DiT fp16）の書き出し、AMD / Intel の GPU での WebGPU、AVX2 だけの CPU
（int8 の DiT は使わず fp32 になります）、主観評価。手順は Irodori-TTS-csharp の
[tools/onnx_export/README.md](https://github.com/nmori/irodori-TTS-csharp/blob/main/tools/onnx_export/README.md#検証verify) にあります。
