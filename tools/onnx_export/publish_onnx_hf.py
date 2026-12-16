"""
Publish an exported ONNX model folder (export_onnx.py output) as a Hugging Face model repository, where
irodori-tts-server downloads it from (IrodoriTts.IO.OnnxModelStore).

Writes into --model-dir first:
    README.md        model card: what the files are, where they come from, licenses, ethical restrictions
    LICENSES/        the license texts of the sources (licenses/*.txt)
then uploads the folder as one commit. Files of the repository that the folder no longer has are deleted in the
same commit, so the repository is exactly the folder. The server checks each file against the hash the Hub lists
and fetches only the files that changed since the version it has.

Usage (log in first with `hf auth login`, or set HF_TOKEN):
    python publish_onnx_hf.py --model-dir D:\\models\\irodori-v4.1-small-mf-onnx \\
        --repo mikasa0231/Irodori-TTS-v4.1-Small-MF-ONNX
    python publish_onnx_hf.py ... --dry-run     # write README.md and LICENSES/ only
    python publish_onnx_hf.py ... --export-revision 0036ec1   # a folder exported earlier (downloaded from the Hub)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
LICENSES = HERE / "licenses"

CARD = """\
---
license: other
license_name: mit-and-apache-2.0
license_link: https://huggingface.co/{repo}/blob/main/LICENSES/README.md
language:
- ja
pipeline_tag: text-to-speech
library_name: onnx
base_model:
- {model}
tags:
- onnx
- irodori-tts
---

# {name}

[Irodori-TTS]({model_url}) ({model}) を ONNX 形式に変換したモデル一式です。
[Irodori-TTS-csharp](https://github.com/nmori/irodori-TTS-csharp)（Irodori-TTS の C# 版）の `irodori-tts-server` が、
ONNX Runtime（WebGPU / CPU）で使うときに自動で取得します。手で使うときは、このリポジトリの中身を置いたフォルダを
`--onnx-dir` に指定してください。

```
irodori-tts-server --backend onnx --onnx-dir <このリポジトリを置いたフォルダ>
```

## 中身

{tool} の `tools/onnx_export/export_onnx.py` で書き出したものです。

- **計算は元のモデルと同じです**（fp32 の各グラフ）。ただし WebGPU で動かすため、数学的に同じ形への書き換えをしています:
  DACVAE は weight norm を適用した重みで保存、デコーダーの転置畳み込みは通常の畳み込みと並べ替え（多相分解）、
  Snake の `sin²` は掛け算、アテンションのブールのマスクは加算のマスク、ブールの入出力は int32（0/1）。
  ModernBERT の単語埋め込み表はグラフの外（`text_embedding.safetensors`）に出し、ランタイムが引きます
- **精度を落としたもの**: 名前に `_int8` / `_fp16` が付くグラフと `dacvae_decoder_weights.safetensors` です（下の表）。
  元のモデルとの差は「検証」に書きました

| ファイル | 中身 | 使う構成 | 精度 | サイズ |
| --- | --- | --- | --- | --- |
{files_table}

`dacvae_decoder_weights.safetensors` は ONNX のグラフではありません。CPU では、ONNX Runtime ではなく Irodori-TTS-csharp の
int8 デコーダー（`IrodoriTts.Codec.Int8Decoder`、AVX2 / AVX-VNNI）がこの重みを読み、畳み込みを int8 で計算します
（重みは出力チャンネルとタップごと、入力はフレームごとのスケール）。`dacvae_decoder_fp16.onnx` は WebGPU 用、
`dacvae_decoder.onnx`（fp32）は AVX2 のない CPU と `--onnx-decoder-fp32` 用です。

### 入出力

宣言は `irodori_onnx.json` にあります。グラフだけ読むときの対応は次のとおりです。

- `text_encoder`: 入力は単語埋め込み（768 次元。`text_embedding.safetensors` を ID で引いたもの）、出力は `text_dim`（512）
- `speaker_encoder`: `ref_latent` の 128 次元は、DACVAE の潜在 32 次元（`latent_dim`）を `speaker_patch_size`（4）フレームずつ
  まとめたもの。出力の先頭 1 要素はマスク付き平均のトークン
- `duration`: `features` は `duration_aux_dim`（14）次元の補助特徴、出力は対数のフレーム数（1 フレーム = 1920 サンプル = 40 ms）
- `dit_context`: K/V は `num_layers`（12）× バッチ × 文脈長 × `num_heads`（20）× 64
- `dacvae_encoder`: 波形（48 kHz、長さは 1920 の倍数）→ 潜在（長さ = サンプル数 ÷ 1920）。`dacvae_decoder` はその逆で、出力は `1920*frames`

## 取得するファイル

`irodori-tts-server` は、その PC で使うファイルだけを取得します（ライセンスと設定は常に取得）。オプションやデバイスが
変わって別のファイルが要るようになると、その分だけ追加で取得します。

| 構成 | 取得するもの | 合計 |
| --- | --- | --- |
{download_table}

## 検証

{verification}

## 元のモデル

| ファイル | 元のモデル | 内容 |
| --- | --- | --- |
| `dit_context`, `dit_step_kv`（とその `_int8`）, `duration`, `speaker_encoder` | [{model}]({model_url}) | 拡散モデル（DiT）、尺の予測、話者の特徴 |
| `text_encoder`, `text_embedding.safetensors`, `tokenizer/` | [sbintuitions/modernbert-ja-310m](https://huggingface.co/sbintuitions/modernbert-ja-310m) と {model} の射影層 | テキストのエンコーダー |
| `dacvae_encoder`, `dacvae_decoder`（とその `_fp16`）, `dacvae_decoder_weights.safetensors` | [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)（元は [facebook/dacvae-watermarked](https://huggingface.co/facebook/dacvae-watermarked)） | 音声のコーデック |

## ライセンス

元のモデルのライセンスに従います。本文は [LICENSES/](LICENSES/) にあります。

- MIT: {model}、Aratako/Semantic-DACVAE-Japanese-32dim（Aratako） → `LICENSES/Irodori-TTS_MIT.txt`
- MIT: sbintuitions/modernbert-ja-310m（SB Intuitions） → `LICENSES/modernbert-ja-310m_MIT.txt`
- Apache License 2.0: facebook/dacvae-watermarked（Meta） → `LICENSES/DACVAE_Apache-2.0.txt`。
  このリポジトリでは ONNX 形式への変換と、上に書いた精度の変更をしています

facebook/dacvae-watermarked は、Hugging Face のメタデータと GitHub（facebookresearch/dacvae）の LICENSE と README が
Apache-2.0 です。Hugging Face のモデルカードの本文には "SAM License" の一文が残っていますが、該当する LICENSE ファイルは
置かれていないため、Apache-2.0 として扱っています。

## 倫理上の制限

[Irodori-TTS のモデルカード]({model_url}) の制限が、ライセンスとは別に適用されます。

1. 本人の明示的な同意なく、実在の人物（声優・有名人・公人など）の声を複製・なりすましに使わないこと
2. 人をだます目的のディープフェイクや、誤情報を広める合成音声を作らないこと
3. 参照音声なしで生成した声が、偶然実在の人物に似ることがあります（意図して学習したものではありません）
4. 悪用について開発者は責任を負いません。生成物の利用が法令に沿うかは利用者の責任です

---

ONNX conversion of [{model}]({model_url}) for irodori-tts-server ([Irodori-TTS-csharp](https://github.com/nmori/irodori-TTS-csharp)),
which downloads only the files its device uses (ONNX Runtime on WebGPU / CPU). The fp32 graphs compute what the original
model does (rewritten into mathematically equivalent forms for WebGPU); the `_int8` / `_fp16` files and
`dacvae_decoder_weights.safetensors` (read by the runtime's own int8 decoder, not by ONNX Runtime) are reduced precision.
See the verification section for how far each is from the PyTorch model. Licenses: MIT (Aratako; SB Intuitions)
and Apache-2.0 (Meta, DACVAE): see `LICENSES/`. The source model card's ethical restrictions apply: no voice cloning or
impersonation without explicit consent, no deceptive deepfakes or misinformation; users are responsible for lawful use.
"""

LICENSE_INDEX = """\
# Licenses

| File | Applies to | License |
| --- | --- | --- |
| [Irodori-TTS_MIT.txt](Irodori-TTS_MIT.txt) | {model}, Aratako/Semantic-DACVAE-Japanese-32dim (Aratako) | MIT |
| [modernbert-ja-310m_MIT.txt](modernbert-ja-310m_MIT.txt) | sbintuitions/modernbert-ja-310m (SB Intuitions): text_encoder, text_embedding, tokenizer | MIT |
| [DACVAE_Apache-2.0.txt](DACVAE_Apache-2.0.txt) | facebook/dacvae-watermarked (Meta): dacvae_* | Apache License 2.0 |

Changes made here: the weights were converted to ONNX (and safetensors); the `_int8` / `_fp16` files and the
convolution weights in `dacvae_decoder_weights.safetensors` were rounded to int8 / fp16.
"""


# The files of an export, grouped: (names, what it is, where it is used, precision). A name stands for name.onnx and
# name.onnx.data, or for the file or folder itself. "{dit}" is the precision of the float DiT (irodori_onnx.json).
GROUPS = [
    (["text_encoder", "text_embedding.safetensors", "tokenizer"], "テキストのエンコーダー（ModernBERT と射影層）、単語埋め込み、トークナイザー", "すべて", "fp32"),
    (["speaker_encoder"], "参照音声の潜在 → 話者の特徴", "すべて", "fp32"),
    (["duration"], "尺の予測", "すべて", "fp32"),
    (["dacvae_encoder"], "参照音声 → 潜在（コーデックのエンコーダー）", "すべて", "fp32"),
    (["dit_context", "dit_step_kv"], "DiT: 文脈の K/V（リクエストごとに 1 回）と 1 ステップ", "WebGPU、AVX-VNNI のない CPU、`--onnx-dit-float`", "{dit}"),
    (["dit_context_int8", "dit_step_kv_int8"], "同じ DiT の int8 版", "AVX-VNNI / AVX512-VNNI のある CPU（既定）",
     "重みは出力チャンネルごとの int8、入力は呼び出しごとに量子化（アテンションの積は fp32）"),
    (["dit_step"], "旧形式の DiT（1 グラフ、`--legacy-dit-step` で書き出したとき）", "`dit_context.onnx` のないフォルダーだけ（あれば取得しません）", "{dit}"),
    (["dacvae_decoder_weights.safetensors"], "デコーダーの重み（weight norm 適用済み）。ランタイムの int8 デコーダーが読む", "AVX2 のある CPU（既定）",
     "畳み込みは fp16 で保存、計算は int8"),
    (["dacvae_decoder_fp16"], "コーデックのデコーダー（潜在 → 波形）の fp16 版", "WebGPU（既定）", "fp16（入出力は fp32）"),
    (["dacvae_decoder"], "コーデックのデコーダー", "AVX2 のない CPU、`--onnx-decoder-fp32`", "fp32"),
]
# What the server downloads for each setting: the groups of GROUPS by their first name, besides the shared ones.
SHARED = ["text_encoder", "speaker_encoder", "duration", "dacvae_encoder"]
SETTINGS = [
    ("WebGPU", ["dit_context", "dacvae_decoder_fp16"], "fp32 の DiT、fp16 のデコーダー"),
    ("CPU（AVX-VNNI / AVX512-VNNI）", ["dit_context_int8", "dacvae_decoder_weights.safetensors"], "int8 の DiT、int8 デコーダーの重み"),
    ("CPU（AVX2 だけ）", ["dit_context", "dacvae_decoder_weights.safetensors"], "fp32 の DiT、int8 デコーダーの重み"),
]


def group_files(model_dir: Path, names: list[str]) -> list[Path]:
    out = []
    for n in names:
        p = model_dir / n
        if p.is_dir():
            out += [f for f in p.rglob("*") if f.is_file()]
        elif p.is_file():
            out.append(p)
        else:
            out += [f for f in (model_dir / f"{n}.onnx", model_dir / f"{n}.onnx.data") if f.is_file()]
    return out


def model_files(model_dir: Path) -> list[Path]:
    """The files that are uploaded: not the tool caches (.cache/ of `hf download`, __pycache__)."""
    return [p for p in model_dir.rglob("*") if p.is_file()
            and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(model_dir).parts)]


def mb(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def tables(model_dir: Path, dit_precision: str) -> tuple[str, str]:
    rows, size = [], {}
    for names, what, where, precision in GROUPS:
        files = group_files(model_dir, names)
        if not files:
            continue
        size[names[0]] = sum(f.stat().st_size for f in files)
        label = ", ".join(f"`{n}`" if "." in n else f"`{n}/`" if (model_dir / n).is_dir() else f"`{n}.onnx`" for n in names)
        rows.append(f"| {label} | {what} | {where} | {precision.format(dit=dit_precision)} | {mb(size[names[0]])} |")
    everything = sum(f.stat().st_size for f in model_files(model_dir))
    other = everything - sum(size.values())  # configuration, model card, licenses
    shared = sum(size.get(n, 0) for n in SHARED) + other
    dl = [f"| 共通（エンコーダー、尺の予測、トークナイザー、設定、ライセンス） | — | {mb(shared)} |"]
    for name, groups, what in SETTINGS:
        if all(g in size for g in groups):
            dl.append(f"| {name} | 共通 ＋ {what} | **{mb(shared + sum(size[g] for g in groups))}** |")
    dl.append(f"| （参考）リポジトリ全体 | すべて | {mb(everything)} |")
    return "\n".join(rows), "\n".join(dl)


NO_VERIFICATION = "この版の、元のモデル（PyTorch）との比較はまだ測っていません。"


def tool_revision() -> str:
    try:
        rev = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return f"Irodori-TTS-csharp {rev}"
    except (OSError, subprocess.CalledProcessError):
        return "Irodori-TTS-csharp"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="export_onnx.py output folder")
    ap.add_argument("--repo", required=True, help="Hugging Face model repository, owner/name")
    ap.add_argument("--source-model", default=None, help="Hugging Face repo of the checkpoint (default: from the flow)")
    ap.add_argument("--verification", default=None,
                    help="Markdown for the card's verification section (verify/score.py --markdown, with how it was measured)")
    ap.add_argument("--export-revision", default=None,
                    help="the Irodori-TTS-csharp commit the folder was exported with, for the card (default: this checkout); "
                         "give it when republishing a folder exported earlier, such as one downloaded from the Hub")
    ap.add_argument("--private", action="store_true", help="create the repository as private")
    ap.add_argument("--dry-run", action="store_true", help="write README.md and LICENSES/ only")
    args = ap.parse_args()

    model_dir = Path(args.model_dir).resolve()
    config = json.loads((model_dir / "irodori_onnx.json").read_text(encoding="utf-8"))
    flow = str(config["model"].get("flow_parameterization", "rf")).lower()
    source = args.source_model or ("Aratako/Irodori-TTS-v4.1-Small-MF" if flow == "meanflow" else "Aratako/Irodori-TTS-v4.1-Small")
    fields = dict(model=source, model_url=f"https://huggingface.co/{source}", repo=args.repo, name=args.repo.split("/")[1],
                  tool=f"Irodori-TTS-csharp {args.export_revision}" if args.export_revision else tool_revision())
    # The card's own files are rewritten below: leave them out of the sizes.
    for stale in (model_dir / "README.md",):
        stale.unlink(missing_ok=True)
    shutil.rmtree(model_dir / "LICENSES", ignore_errors=True)
    files_table, download_table = tables(model_dir, str(config.get("dit_precision", "fp32")))
    verification = Path(args.verification).read_text(encoding="utf-8").strip() if args.verification else NO_VERIFICATION
    fields.update(files_table=files_table, download_table=download_table, verification=verification)

    (model_dir / "README.md").write_text(CARD.format(**fields), encoding="utf-8", newline="\n")
    licenses = model_dir / "LICENSES"
    licenses.mkdir(exist_ok=True)
    for p in sorted(LICENSES.glob("*.txt")):
        # With LF whatever the checkout has (core.autocrlf): the same bytes, so the same hash, from every machine.
        text = p.read_text(encoding="utf-8").replace("\r\n", "\n")
        (licenses / p.name).write_text(text, encoding="utf-8", newline="\n")
    (licenses / "README.md").write_text(LICENSE_INDEX.format(**fields), encoding="utf-8", newline="\n")
    files = sorted(model_files(model_dir))
    print(f"[card] {model_dir / 'README.md'}; {len(files)} files, {sum(p.stat().st_size for p in files) / 2**30:.2f} GiB", flush=True)
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    commit = api.upload_folder(
        repo_id=args.repo, repo_type="model", folder_path=str(model_dir),
        commit_message=f"ONNX export ({fields['tool']}), card by {tool_revision()}",
        delete_patterns=["*"],  # the repository becomes exactly the folder
        ignore_patterns=["__pycache__/*", ".cache/*", "*.partial", "*.lock"],
    )
    print(f"[done] {commit.commit_url}", flush=True)


if __name__ == "__main__":
    main()
