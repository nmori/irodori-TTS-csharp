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
| モーラ・音素の調整 | 使わない（既定）/ 使う（下記） | エンジンの再起動後 |
| ソング（試験的） | 使わない（既定）/ 使う（下記） | エンジンの再起動後 |
| VOICEVOX の歌い方（ソングを使うとき） | 使う（既定）/ 使わない、VOICEVOX ENGINE の URL（既定 `http://127.0.0.1:50021`、この PC のみ） | エンジンの再起動後 |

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
  （ページにキーを入れる欄が出ます。キーはそのタブを閉じるまで覚えます）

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
- 声のセットを「音声ライブラリ」（`.vvlib`）として入れる・外すこともできます（下記。VOICEVOX のエディタには画面がないので、API から）

## エディタで使える機能

VOICEVOX の「設定 → オプション → エンジン」の対応機能の一覧で、14 項目のうち 11 項目が「対応」です。エンジンの設定で「モーラ・音素の調整」を使うにすると、モーラごとの音高と音素の長さも「対応」になり、13 項目です。「ソング（試験的）」も使うにすると、歌唱も「対応」になり、14 項目すべてです。

| 機能 | このエンジン |
| --- | --- |
| 全体の音高・抑揚（`pitchScale` / `intonationScale`） | 合成した音声の基本周波数（F0）を推定し（YIN）、VOICEVOX と同じ式で動かして（音高は ×2^pitchScale、抑揚は有声区間の平均のまわりで伸縮）、TD-PSOLA で作り直します |
| 句読点の無音の長さ（`pauseLength` / `pauseLengthScale`） | 音声の無音区間を句読点と順に対応づけ、その長さを VOICEVOX と同じ式（`(pauseLength ?? 元の長さ) × pauseLengthScale ÷ 話速`）で伸縮します。句読点のない息継ぎの間は変えません。モデルが句読点で間を置かずに読んだところには、間を足しません（文を分けて合成したつなぎ目は除きます。ほかは音声のどこで区切ればよいかが分からず、語の途中に無音を入れてしまうため） |
| 疑問文の語尾上げ（`enable_interrogative_upspeak`） | 「？」で終わる句の終わり 0.15 秒（÷ 話速）の音高を、VOICEVOX と同じく ln F0 で +0.3 まで上げます（Irodori-TTS がもう上げているときも足します）。エディタでは「設定 → オプション → 実験的機能」 |
| ストリーミング合成 | スタイルを `streaming_talk` にしているので、エディタは再生も書き出しも `/streaming_synthesis` で受けます。音声の頭から、デコードしたところまで順に送ります（全体にかかる調整・長い文・48 kHz 以外のときは、作り終えてから送ります） |
| モーフィング | 同じモデルのスタイル同士で、2 人の話者の条件をモデルの中で混ぜて合成します（v4 / v5 / ONNX）。エディタでは「設定 → オプション → 実験的機能」 |
| ユーザー辞書 | 単語の表記を読み（カタカナ）に置き換えてから合成します。アクセント型と品詞は保存しますが、読み上げには使いません |
| 英単語のカタカナ読み | 文中の英単語をカタカナにしてから合成します（`enable_katakana_english`、既定はオン）。大文字だけの語（`AI`、`NHK`）は 1 文字ずつ（エーアイ）、ほかは VOICEVOX の [kanalizer](https://github.com/VOICEVOX/kanalizer) のモデルで（`voice` → ボイス）。Irodori-TTS は英単語をそのままでは読み違えやすく、変換すると音声認識の文字誤り率が v4 で 0.38 → 0.22、v5 で 0.16 → 0.07 に下がりました |
| キャラクター情報のリソースを URL で返す | 立ち絵・サンプル音声を `/_resources/<sha256>` の URL で返します |
| 音声ライブラリの管理 | 声のセットを入れる・外す（下記） |
| 話速（`speedScale`） | モデルはいつもの速さで話させ、できた音声を音の高さを変えずに伸縮します（WSOLA）。モデルに尺を指定して速さを変えると発話が崩れるため（音声認識の文字誤り率が、v4 では話速 0.5 で 0.92・2.0 で 0.80。伸縮では 0.22・0.16）。VOICEVOX と同じく、前後の無音と句読点の間も ÷ 話速 になります |
| 音量・前後の無音・サンプリングレート・ステレオ | 従来どおり |

| モーラごとの音高・音素の長さ（設定で「使う」にしたとき） | 文を入れた時点で一度合成し、その音声から読み（モーラ）と子音・母音の長さ・音高を読み取って返します。調整した分だけ、その音声を加工して鳴らします（下記） |
| 歌唱（設定で「使う」にしたとき。試験的） | 歌詞をいったん読み上げ、その音声を音符の長さ・高さに合わせて加工して歌わせます（下記） |

- ユーザー辞書は `%LOCALAPPDATA%\IrodoriTts\voicevox-user-dict.json`（`IRODORI_TTS_CACHE` があればその下）に保存します。エディタは起動時に
  自分の辞書をすべてのエンジンに写すので、エディタの「辞書 → 読み方＆アクセント辞書」で登録した単語がそのまま効きます
  （起動時に読めない単語があったときは、その単語だけを外して起動し、元のファイルを `voicevox-user-dict.json.bak` に残します）
- kanalizer のモデル（約 4.4 MB、MIT License）は初回の起動時に Hugging Face（`VOICEVOX/kanalizer-model` の決まった版）から取得します。
  取得できないときは英単語をそのまま渡します
- 音高・抑揚・無音・語尾上げの調整は合成した音声を後から加工するので、大きく動かすほど音が不自然になります

## モーラ・音素の調整（設定で「使う」にしたとき）

Irodori-TTS は文章から直接音声を作り、モーラや音素の並びを持ちません。そこでこのエンジンは、エディタが文を受け取った時点で（`audio_query`）
その文を一度合成し、音素認識のモデルでその音声を聞き取って、聞こえた読み（モーラ）と、その音声で測った子音・母音の長さと音高（ln F0）を返します。
アクセント句は、句読点のほか、ひらがなのあとに漢字・カタカナなどが来るところ（明日の／会議は／午後三時から／始まります）で分けます。
エディタに出る値は、どれも実際に鳴る音声の値です。同じ文・同じスタイルなら同じ音声になるので（シードを文とスタイルから決めています）、
合成のときに測り直した値とクエリの値を比べ、違うところだけを調整として音声に当てます。

| エディタの操作 | 音声への当て方 |
| --- | --- |
| 子音・母音の長さ | その区間を音の高さを変えずに伸縮します（WSOLA） |
| モーラの音高 | そのモーラの F0 を動かします（TD-PSOLA。母音の中ほどで指定の高さにし、隣のモーラとは直線でつなぎます） |
| 句読点の無音の長さ | その句読点の無音を指定の長さにします |
| アクセントの型 | 音を作り直さず、東京式の型（1 拍目は低く、アクセントの拍まで高く、そのあと低い）で高・低が入れ替わるモーラだけを、その句で測った高低の差（0.1〜0.25）だけ上げ下げします。ほかのモーラは元の音声のままで、元の型に戻すと測った値に戻ります |
| 読みの打ち直し | その句を打ち直したカナで読ませて、文を合成し直します |
| 句の分割・結合、スタイルの変更、リセット | 測り直した値を返します（音は変わりません） |

- 合成した音声は覚えておくので（24 文まで）、再生はすぐです。文を入れるたびに 1 回合成が走ります（v4 の MeanFlow 版・速さ優先・CPU で 1 文に約 1〜1.5 秒）
- 音素認識のモデル（[japanese-hubert-base-phoneme-ctc-v4](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v4) の ONNX 版、
  約 120 MB、Apache License 2.0）は、使うにして起動したときに Hugging Face（`mikasa0231/japanese-hubert-base-phoneme-ctc-v4-onnx` の決まった版）から取得し、
  ハッシュを確かめます。取得できないときは、使わないときと同じ動き（文の各文字をモーラとして返す）になります
- クエリにはカナの読みしか載らないので、どの読みがどの文（漢字かな交じり）だったかを `%LOCALAPPDATA%\IrodoriTts\voicevox-readings.json`
  （`IRODORI_TTS_CACHE` があればその下）に覚えておきます。入れた文がこのファイルに残ります（3000 文まで、古いものから消します）。
  覚えていない読みは、カナのまま読ませます。読みが同じ文（「雨」と「飴」）は、クエリのモーラの値（その文の音声で測った値）でどちらかを見分けます
- 認識を間違えることがあります（「今日」→ ジョー、など）。そのときは読みを打ち直してください（その句をカナで読ませて合成し直します）
- 1 行が長すぎると（音声が 4 分ほどを超えると）、モーラの位置は聞き取らず、音声を均等に割ります（その行の調整は大まかになります）
- 表示するアクセントは、測った音高から推した型です。音素の長さ・音高の調整は音声を後から加工するので、大きく動かすほど音が不自然になります
- 使わないときに作ったクエリ（文の各文字のモーラ）は、使うにしたあとも今までどおり合成し、モーラの値は読みません
- 調整のあるクエリは、ストリーミング合成でも作り終えてから送ります

## ソング（設定で「使う」にしたとき。試験的）

Irodori-TTS は歌えないので、歌詞を読み上げた音声を楽譜に合わせて加工します。本物の歌声ではなく「話し声を歌わせた」ものです。

- 設定で使うにして再起動すると、どの声も「歌手」になり（スタイルの名前はトークと同じ。ID は別）、エディタのソングで選べます。
  歌い方を決める「歌唱スタイル」（エディタの「歌い方」）も同じ声のものを使います
- 楽譜を受け取ると（`sing_frame_audio_query`）、休符で区切った歌詞を、各モーラを伸ばしたカナ（「さくら」→ サークーラー）で読み上げ、
  音素認識のモデルで子音・母音の位置を聞き取ります。子音は VOICEVOX と同じく前の音符の終わりに置き、母音が音符の頭から始まるようにします
- 合成（`frame_synthesis`）では、1 回の TD-PSOLA で長さと高さを同時に変えます。母音の頭と終わりは話したときの速さのまま、
  中ほどだけを引き延ばし、音高を音符の高さにします（音符の間はなめらかにつなぎ、長い音符には軽いビブラート）。
  エディタで動かした音高（ピッチ）・音量・音素の長さも当てます
- 測った音高のずれは音符ごとに ±31 セント以内でした（v4、音階・長い音符・2 オクターブの音域）。歌詞の聞き取りの文字誤り率は
  0.53 です（3 人 × 4 フレーズ。伸ばさずに読ませると 0.57、音高のずれも最大 −114 セント）
- 話し声の高さから 2 倍（1 オクターブ）を超えて上げ下げはしないので、それより高い・低い音符は届きません。長い音符の終わりは、
  話し声の語尾の下がりにつられて少し下がることがあります
- 休符で区切ったフレーズごとに 1 回合成が走ります（v4 の MeanFlow 版・速さ優先・CPU で約 1〜2 秒）。合成した音声は覚えておくので、
  歌詞が同じなら、音符の高さや長さを変えても読み直しません
- 歌詞は 1 音符に 1 モーラ（「きゃ」「ん」「っ」「ー」も 1 つ）です
- 音素認識のモデルは「モーラ・音素の調整」と同じもの（約 120 MB）を使います。取得できないときは、ソングの API は 503 を返します

### VOICEVOX の歌い方

トラックの「歌い方」で、VOICEVOX ENGINE の歌い方（今は「波音リツ（VOICEVOX）」）も選べます。音素の長さ・音の高さ・音量を
VOICEVOX の歌唱モデルが作り、声は Irodori-TTS の歌手のままです。しゃくりやオーバーシュートなど、音高の動きが歌らしくなり、
子音の長さも歌に合わせたものになります（歌詞の聞き取りやすさは今の歌い方と同じで、文字誤り率 0.53）。

- VOICEVOX のエディタは、歌い方の問い合わせを歌手と同じエンジンに送ります。そこでこのエンジンが VOICEVOX ENGINE の歌い方を
  自分のスタイル（`singing_teacher`、歌い方専用）として出し、問い合わせを VOICEVOX ENGINE に取り次ぎます
- VOICEVOX ENGINE（エディタと一緒に起動する `http://127.0.0.1:50021`）が動いている必要があります。動いていないときは、
  前に見つけた歌い方を一覧に出し、問い合わせは 503 を返します。VOICEVOX のエンジンのポートを変えたときは、設定画面で URL を変えます
- 音量は VOICEVOX の値の 0.07 を、このエンジンの 1（読み上げたままの大きさ）にします（低い音は小さく、高い音は大きく歌う強弱が残ります）
- この歌い方では、歌詞を読み上げるのは最初の合成のときです（今の歌い方は楽譜を受け取ったとき）
- アイコンはこのエンジンが作ったものです。キャラクターの利用規約は、VOICEVOX ENGINE から取り寄せて、歌い方の利用規約に載せます

## 音声ライブラリ（`.vvlib`）

声のファイルをまとめた ZIP を、`POST /install_library/<UUID>` に送ると声フォルダに入り、`POST /uninstall_library/<UUID>` で外れます。
入れた声は、エディタでは「エンジン → Irodori-TTS → 再起動」のあとに話者一覧に出ます。

```text
my-voices.vvlib（ZIP）
  vvlib_manifest.json    下記
  mio.wav                声（ファイル名が話者名。.speaker.safetensors も可）
  mio.png                その声のアイコンと立ち絵（任意）
```

```json
{
  "manifest_version": "0.15.0",
  "name": "ライブラリの名前",
  "version": "1.0.0",
  "uuid": "送り先の URL と同じ UUID",
  "brand_name": "Irodori-TTS",
  "engine_name": "Irodori-TTS",
  "engine_uuid": "955137e4-328e-43b3-b97d-86a1692f25d6"
}
```

```powershell
curl.exe -X POST --data-binary "@my-voices.vvlib" http://127.0.0.1:50121/install_library/<UUID>
curl.exe http://127.0.0.1:50121/installed_libraries
curl.exe -X POST http://127.0.0.1:50121/uninstall_library/<UUID>
```

- ファイルは ZIP の一番上に置きます。入れられるのは `.wav`・`.speaker.safetensors`・`.png` だけで、合わせて 1 GB までです
- 声フォルダにもとからある声やほかのライブラリの声と同じ名前のものは入れません（422）。もとからあるファイルは置き換えも削除もしません
- 同じ UUID の新しい版を送ると、古い版のファイルと入れ替えます。何を入れたかは声フォルダの `.libraries\<UUID>.json` に記録します
- VOICEVOX ENGINE はダウンロード一覧（`/downloadable_libraries`）にあるライブラリだけを入れますが、このエンジンには一覧がない（空）ので、
  このエンジン向け（`engine_uuid` が一致）のものなら入れます

## 仕組み（API の対応）

VOICEVOX のエディタが呼ぶ API のうち、トーク（読み上げ）に要るものを `--voicevox` で足しています（`VoicevoxApi.cs`）。

| VOICEVOX ENGINE の API | このエンジン |
| --- | --- |
| `GET /version`・`/engine_manifest`・`/supported_devices`・`/core_versions` | 版・マニフェスト・使える装置（`cuda` = NVIDIA のドライバーがある、`dml` = NVIDIA 以外の単体 GPU） |
| `GET /speakers`・`/speaker_info` | 声フォルダの声 = 話者、サーバーのモデル = スタイル。ID は声とモデルの名前から作るので、再起動しても変わりません |
| `POST /initialize_speaker`・`GET /is_initialized_speaker` | そのスタイルのモデルを読み込む（初回はダウンロード）／読み込み済みか |
| `POST /audio_query`・`/accent_phrases` | 文を句読点で区切り、1 文字を 1 モーラとして返します（下記）。モーラ・音素の調整を使うときは、合成した音声から読んだモーラと長さ・音高（上記） |
| `POST /mora_data`・`/mora_length`・`/mora_pitch` | 受け取ったアクセント句をそのまま返します。モーラ・音素の調整を使うときは、合成した音声で測った値（アクセントを変えた句は、その型の音高） |
| `POST /synthesis`・`/cancellable_synthesis`・`/multi_synthesis` | 合成（WAV / ZIP） |
| `POST /streaming_synthesis` | ストリーミング合成（`start_offset` / `segment_length` も） |
| `POST /morphable_targets`・`/synthesis_morphing` | モーフィングできる組み合わせ（同じモデルのスタイル同士）／モーフィング合成 |
| `GET /user_dict`、`POST /user_dict_word`・`/import_user_dict`、`PUT` / `DELETE /user_dict_word/<UUID>` | ユーザー辞書 |
| `GET /downloadable_libraries`・`/installed_libraries`、`POST /install_library/<UUID>`・`/uninstall_library/<UUID>` | 音声ライブラリ（ダウンロード一覧は空） |
| `GET /_resources/<sha256>` | `/speaker_info?resource_format=url` の立ち絵・サンプル音声 |
| `POST /connect_waves` | WAV をつなぐ |
| `GET /setting`・`GET` / `POST /setting/values` | このエンジンの設定画面と、その値（上記。VOICEVOX ENGINE の `/setting` とは中身が違います） |
| `GET /singers`・`/singer_info` | ソングを使うときは、すべての話者（スタイルは歌唱用、`type` は `sing`）と、VOICEVOX の歌い方（`singing_teacher`）。使わないときは空 |
| `POST /sing_frame_audio_query`・`/sing_frame_f0`・`/sing_frame_volume`・`/frame_synthesis` | ソングを使うときの歌唱（上記）。VOICEVOX の歌い方のスタイルは VOICEVOX ENGINE に取り次ぎます。使わないときは 404 |
| `GET /presets`、`POST /validate_kana` | 対応していない機能。空の答えを返します |

- **文の受け渡し**: Irodori-TTS は漢字かな交じりの文から直接音声を作り、アクセントやモーラを持ちません。そこで `audio_query` の
  アクセント句は「句読点で区切った文の各文字」をモーラの文字として持たせ、`synthesis` で文字をつなぎ直して元の文に戻します。
  エディタでアクセント句をつないだり分けたり、読みをカナで打ち直したりしても、文字をつなげば文になります
- **使える調整**: 話速（`speedScale`。できた音声を 1/話速 倍に伸縮）、音量（`volumeScale`）、前後の無音（`prePhonemeLength` / `postPhonemeLength`）、
  サンプリングレート（`outputSamplingRate`。既定 48 kHz）、ステレオ（`outputStereo`）、全体の音高（`pitchScale`、-1〜1）と抑揚（`intonationScale`、0〜10）、
  句読点の無音（`pauseLength`、null か 0〜30 秒。`pauseLengthScale`、0〜10）、疑問文の語尾上げ（上記）
- **モーラごとの調整**: 既定では、モーラごとの音高・音素の長さ（アクセント句の `pitch` / `consonant_length` / `vowel_length`）は読まず、マニフェストの `supported_features` で「なし」にしているので、エディタはこれらを出しません。設定で使うにすると、`adjust_mora_pitch` / `adjust_phoneme_length` を「あり」にして、上記のとおり読みます
- 長い文は、サーバーの `/v1/audio/speech` と同じ規則（句読点で 80 文字ごと）で分けて合成し、つなげて返します
- CORS: エディタ（`app://.`）と、`http://localhost` / `127.0.0.1` のページからの呼び出しを許可します（VOICEVOX ENGINE の既定と同じ）。
  それ以外のサイトのページからブラウザ経由で来た呼び出し（`Origin` が付いたもの）は、CORS の事前確認がない単純なリクエストも含めて 403 で断ります。
  ブラウザ以外のプログラム（`Origin` を付けない）はそのまま使えます。受け付けるホスト名は IP アドレス・`localhost`・この PC の名前だけです（DNS rebinding 対策。`--allowed-hosts` で追加）
- 入力の上限: 文は 4096 文字まで、前後の無音は 0〜30 秒、`multi_synthesis` は 1 回に 100 個まで、無音の調整後の音声は 600 秒まで。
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
