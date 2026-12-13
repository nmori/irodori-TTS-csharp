# Irodori-TTS（VOICEVOX 互換エンジン）利用規約

このエンジンは、日本語音声合成モデル [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（Aratako 氏）の推論部分を
C# に移植した [Irodori-TTS-csharp](https://github.com/nmori/irodori-TTS-csharp) を、VOICEVOX から呼べるようにしたものです。
VOICEVOX 公式のエンジンではありません。このエンジンについての問い合わせを、VOICEVOX の開発元にしないでください。

## ソフトウェアのライセンス

- Irodori-TTS-csharp: MIT License
- 同梱しているライブラリ（TorchSharp、LibTorch、ONNX Runtime ほか）のライセンスは、
  VOICEVOX の「設定 → エンジン」に表示される「依存ライブラリのライセンス」と、エンジンのフォルダの `license\` にあります。

## モデル

音声合成モデルは、初めて使うときに Hugging Face から取得します（配布物には含まれていません）。
モデルの利用条件は、各モデルのモデルカードに従ってください。

- Aratako/Irodori-TTS-v4.1-Small / v4.1-Small-MF / v5-Small-Quantized / v5-Small-MF（MIT License）
- Aratako/Semantic-DACVAE-Japanese-32dim（コーデック）

## 声（参照音声）について

このエンジンの話者は、声フォルダに置いた参照音声の声を真似て話します。

- 参照音声に使う声の権利は、その声の持ち主にあります。本人の許可なく他人の声を使わないでください。
- 生成した音声を、本人へのなりすまし、詐欺、そのほか人を誤解させる目的に使わないでください。
- 合成音声であることを、必要に応じて明示してください。
- 最初から入っている「女声1〜6」「男声1〜4」は、参照音声なしで生成した声を参照音声にしたもので、実在の人物の声ではありません。

## 免責

このソフトウェアは現状のまま提供され、明示・黙示を問わず、いかなる保証もありません。
このソフトウェアの利用によって生じたいかなる損害についても、作者は責任を負いません。
