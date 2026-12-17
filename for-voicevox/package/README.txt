Irodori-TTS（VOICEVOX 互換エンジン）
====================================

日本語音声合成モデル Irodori-TTS（Aratako 氏）を、VOICEVOX から使えるようにしたエンジンです。
VOICEVOX 公式のエンジンではありません。
https://github.com/nmori/irodori-TTS-csharp

使い方
- VOICEVOX を起動すると、このエンジンも起動します。話者一覧の「女声1」「男声1」などが Irodori-TTS の声です。
- 1 つの声に 3 つのスタイルがあります。スタイルごとに使うモデルが違います。
    v4       Irodori-TTS v4.1（起動時に読み込み。CPU モードでは高速な MeanFlow 版）
    v5       Irodori-TTS v5（最初に使うときにダウンロード。読みの正確さ・声の再現が最も良い）
    v5 高速  Irodori-TTS v5 MeanFlow 版（最初に使うときにダウンロード。v5 より速い）
- 初回はモデルのダウンロード（v4 で約 3 GB）があるため、最初の音声まで数分かかります。
- GPU を使うには、VOICEVOX の「設定 → オプション → エンジン」で、エンジンに Irodori-TTS を選び、エンジンモードを GPU にします。
  NVIDIA の GPU では、初回に CUDA 版の LibTorch（約 2.7 GB）を取得します。

設定
- 「ヘルプ → Irodori-TTS → 利用規約」の先頭の「エンジンの設定を開く」で、設定画面がブラウザーで開きます
  （「エンジン → マルチエンジンの管理」の Irodori-TTS の URL からも開けます）。
- 音の品質（速さ優先 / 標準 / 品質優先）は次の合成から変わります。
- GPU の種類（自動 / NVIDIA / WebGPU）、計算の精度、CPU モードの v4 のモデルは、VOICEVOX の
  「エンジン → Irodori-TTS → 再起動」のあとに反映されます。
- 設定は %LOCALAPPDATA%\IrodoriTts\voicevox-settings.json に保存します（エンジンを更新しても残ります）。

声（キャラクター）
- 声は %LOCALAPPDATA%\IrodoriTts\voicevox-voices にあります（環境変数 IRODORI_TTS_CACHE を設定したときはその下）。
  初回の起動時に、このフォルダの voices\ にあるプリセットの声を写します。
- 声を足すには、そのフォルダに WAV ファイル（数秒〜30 秒、雑音の少ない 1 人の声）を置き、
  VOICEVOX の「エンジン → Irodori-TTS → 再起動」をします。ファイル名が話者名になります。
- 同じフォルダに「声の名前.png」を置くと、話者のアイコンと立ち絵になります。
- 「キャラクター作成.cmd」で、ランダムな声を試聴して気に入った声を保存できます。

できないこと
- イントネーション（モーラごとの音高）・音素の長さ・全体の音高と抑揚の調整、歌唱、モーフィング、ユーザー辞書。
  Irodori-TTS は文章から直接音声を作るため、VOICEVOX のアクセント句は文章の受け渡しにだけ使っています。
- 話速・音量・前後の無音・サンプリングレート・ステレオ出力は使えます。

利用上の注意とライセンス
- engine_manifest_assets\terms_of_service.md と license\ を見てください。
- 他人の声を本人の許可なく参照音声に使わないでください。
