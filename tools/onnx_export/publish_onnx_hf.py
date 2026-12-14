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

{tool} の `tools/onnx_export/export_onnx.py` で書き出したものです。重みの値は変えていません。ただし名前に
`_int8` / `_fp16` が付くものと、`dacvae_decoder_weights.safetensors` の畳み込みの重みは、精度を落として（int8 / fp16 に
丸めて）あります。

| ファイル | 元のモデル | 内容 |
| --- | --- | --- |
| `dit_context`, `dit_step_kv`（とその `_int8`）, `duration`, `speaker_encoder` | [{model}]({model_url}) | 拡散モデル（DiT）、尺の予測、話者の特徴 |
| `text_encoder`, `text_embedding.safetensors`, `tokenizer/` | [sbintuitions/modernbert-ja-310m](https://huggingface.co/sbintuitions/modernbert-ja-310m) と {model} の射影層 | テキストのエンコーダー |
| `dacvae_encoder`, `dacvae_decoder`（とその `_fp16`）, `dacvae_decoder_weights.safetensors` | [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)（元は [facebook/dacvae-watermarked](https://huggingface.co/facebook/dacvae-watermarked)） | 音声のコーデック |

`*_int8.onnx` と `dacvae_decoder_weights.safetensors` は CPU で使い、WebGPU では float の版を使います。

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
which downloads it for ONNX Runtime (WebGPU / CPU). Weights are unchanged, except the `_int8` / `_fp16` files and the
convolution weights in `dacvae_decoder_weights.safetensors` (rounded to int8 / fp16). Licenses: MIT (Aratako; SB Intuitions)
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
    ap.add_argument("--private", action="store_true", help="create the repository as private")
    ap.add_argument("--dry-run", action="store_true", help="write README.md and LICENSES/ only")
    args = ap.parse_args()

    model_dir = Path(args.model_dir).resolve()
    config = json.loads((model_dir / "irodori_onnx.json").read_text(encoding="utf-8"))
    flow = str(config["model"].get("flow_parameterization", "rf")).lower()
    source = args.source_model or ("Aratako/Irodori-TTS-v4.1-Small-MF" if flow == "meanflow" else "Aratako/Irodori-TTS-v4.1-Small")
    fields = dict(model=source, model_url=f"https://huggingface.co/{source}", repo=args.repo, name=args.repo.split("/")[1],
                  tool=tool_revision())

    (model_dir / "README.md").write_text(CARD.format(**fields), encoding="utf-8", newline="\n")
    licenses = model_dir / "LICENSES"
    licenses.mkdir(exist_ok=True)
    for p in sorted(LICENSES.glob("*.txt")):
        shutil.copyfile(p, licenses / p.name)
    (licenses / "README.md").write_text(LICENSE_INDEX.format(**fields), encoding="utf-8", newline="\n")
    files = sorted(p for p in model_dir.rglob("*") if p.is_file())
    print(f"[card] {model_dir / 'README.md'}; {len(files)} files, {sum(p.stat().st_size for p in files) / 2**30:.2f} GiB", flush=True)
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    commit = api.upload_folder(
        repo_id=args.repo, repo_type="model", folder_path=str(model_dir),
        commit_message=f"ONNX export ({fields['tool']})",
        delete_patterns=["*"],  # the repository becomes exactly the folder
        ignore_patterns=["__pycache__/*", "*.partial", "*.lock"],
    )
    print(f"[done] {commit.commit_url}", flush=True)


if __name__ == "__main__":
    main()
