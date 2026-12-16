"""
Score the ONNX runs (ParityCheck onnx) against the PyTorch reference (make_reference.py).

    python score.py <work dir> [--asr TKU410410103/hubert-large-japanese-asr] [--markdown report.md]

For each folder of WAVs in the work dir (torch, torch_alt and one per ONNX setting):
  - duration: the ONNX duration predictor's frames against PyTorch's
  - SNR (dB) of the waveform against PyTorch's (same text, condition and initial noise)
  - log-mel distance: mean absolute difference of the log-mel spectrograms (dB), against PyTorch's, over the bins
    within 60 dB of the reference's maximum (main) and over all bins. torch_alt (the same case with another seed)
    is another take of the sentence: its timing differs, so it is far apart frame by frame
  - CER of an ASR transcript (hiragana) against the sentence's reading. In the reading, a particle written <は> or
    <へ> also matches わ / え; elsewhere は and へ count as written
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

# Spellings that always sound the same, folded on both sides before the CER (を is only ever the particle).
FOLD = str.maketrans({"を": "お", "ぢ": "じ", "づ": "ず"})
# Particles, marked <は> / <へ> in the reading: either spelling is right there, and only there.
PARTICLE = re.compile(r"<([はへ])>")
SOUNDS = {"は": "わ", "へ": "え"}


def kana(text: str) -> str:
    text = "".join(chr(ord(ch) - 0x60) if "ァ" <= ch <= "ヶ" else ch for ch in text)
    return "".join(ch for ch in text if "ぁ" <= ch <= "ゖ").translate(FOLD)


def reading(text: str) -> list[set[str]]:
    """The reading as what each character may be heard as."""
    out = []
    for i, part in enumerate(PARTICLE.split(text)):
        if i % 2:
            out.append({part, SOUNDS[part]})
        else:
            out += [{ch} for ch in kana(part)]
    return out


def edit_distance(a: list[set[str]], b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cb not in ca)))
        prev = cur
    return prev[-1]


def snr_db(ref: np.ndarray, x: np.ndarray) -> float:
    n = min(len(ref), len(x))
    ref, x = ref[:n].astype(np.float64), x[:n].astype(np.float64)
    noise = np.sum((ref - x) ** 2)
    return float("inf") if noise == 0 else 10 * math.log10(np.sum(ref ** 2) / noise)


class LogMel:
    def __init__(self, sr: int):
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_fft=2048, hop_length=480, n_mels=80)

    def __call__(self, x: np.ndarray) -> torch.Tensor:
        return 10 * torch.log10(self.mel(torch.from_numpy(x.astype(np.float32))) + 1e-5)


def logmel_distance(m: LogMel, ref: np.ndarray, x: np.ndarray, top_db: float | None = None) -> float:
    """Mean |difference| of the log-mel spectrograms (dB); with top_db, only over the bins of the reference within
    top_db of its maximum (where the speech is: near-empty bins are dominated by tiny noise floors)."""
    a, b = m(ref), m(x)
    n = min(a.shape[-1], b.shape[-1])
    a, b = a[..., :n], b[..., :n]
    d = (a - b).abs()
    return float(d.mean() if top_db is None else d[a > a.max() - top_db].mean())


class Asr:
    def __init__(self, repo: str):
        from transformers import AutoModelForCTC, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(repo)
        self.model = AutoModelForCTC.from_pretrained(repo).eval()

    @torch.inference_mode()
    def __call__(self, audio: np.ndarray, sr: int) -> str:
        x = torchaudio.functional.resample(torch.from_numpy(audio.astype(np.float32)), sr, 16000)
        inputs = self.processor(x.numpy(), sampling_rate=16000, return_tensors="pt")
        ids = self.model(**inputs).logits.argmax(-1)
        return self.processor.batch_decode(ids)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--asr", default="TKU410410103/hubert-large-japanese-asr")
    ap.add_argument("--markdown")
    args = ap.parse_args()
    work = Path(args.work)
    cases = json.loads((work / "cases.json").read_text(encoding="utf-8"))
    folders = ["torch", "torch_alt"] + sorted(
        p.name for p in work.iterdir() if (p / "results.json").exists())
    asr = Asr(args.asr)

    def load(folder: str, cid: str) -> tuple[np.ndarray, int]:
        x, sr = sf.read(str(work / folder / f"{cid}.wav"), dtype="float32")
        return x, sr

    torch_audio = {c["id"]: load("torch", c["id"]) for c in cases}
    sr = next(iter(torch_audio.values()))[1]
    logmel = LogMel(sr)
    fp32 = {c["id"]: load("cpu-fp32", c["id"])[0] for c in cases} if "cpu-fp32" in folders else None

    rows, detail = [], {}
    for folder in folders:
        meta = json.loads((work / folder / "results.json").read_text(encoding="utf-8")) if folder.startswith(("cpu", "webgpu")) else None
        frames = {r["id"]: r["frames"] for r in meta["cases"]} if meta else {}
        snrs, dists, all_dists, cers, dfr, dec_snrs, per = [], [], [], [], [], [], []
        errors = chars = 0
        for c in cases:
            x, _ = load(folder, c["id"])
            ref = torch_audio[c["id"]][0]
            hyp = asr(x, sr)
            ref_reading = reading(c["reading"])
            e = edit_distance(ref_reading, kana(hyp))
            errors += e
            chars += len(ref_reading)
            cers.append(e / len(ref_reading))
            if folder != "torch":
                snrs.append(snr_db(ref, x))
                dists.append(logmel_distance(logmel, ref, x, top_db=60))
                all_dists.append(logmel_distance(logmel, ref, x))
            if c["id"] in frames and frames[c["id"]] is not None and c.get("torch_frames") is not None:
                dfr.append(frames[c["id"]] - c["torch_frames"])
            if fp32 is not None and (folder.startswith("cpu-dec") or folder == "webgpu-default"):
                dec_snrs.append(snr_db(fp32[c["id"]], x))
            per.append({"id": c["id"], "asr": hyp, "errors": e, "snr": snrs[-1] if snrs else None})
        detail[folder] = per
        rows.append({
            "folder": folder,
            "dit": meta["dit"] if meta else "torch fp32",
            "decoder": meta["decoder"] if meta else "torch fp32",
            "dur_mean_abs": float(np.mean(np.abs(dfr))) if dfr else None,
            "dur_max_abs": float(np.max(np.abs(dfr))) if dfr else None,
            "snr_median": float(np.median(snrs)) if snrs else None,
            "snr_min": float(np.min(snrs)) if snrs else None,
            "logmel": float(np.mean(dists)) if dists else None,
            "logmel_all": float(np.mean(all_dists)) if all_dists else None,
            "vs_fp32_snr_median": float(np.median(dec_snrs)) if dec_snrs else None,
            "cer": errors / chars,
            "cer_cases_worse_than_torch": None,
            "seconds": float(np.mean([r["seconds"] for r in meta["cases"]])) if meta else None,
        })
    base = {d["id"]: d["errors"] for d in detail["torch"]}
    for row in rows:
        if row["folder"] != "torch":
            row["cer_cases_worse_than_torch"] = sum(d["errors"] > base[d["id"]] for d in detail[row["folder"]])

    def f(v, fmt):
        return "—" if v is None else format(v, fmt)

    lines = [
        f"{len(cases)} cases ({len({c['text'] for c in cases})} sentences), {cases[0]['num_steps']} MeanFlow steps; "
        f"ASR {args.asr}, {chars} characters of reading",
        "",
        "| run | DiT | decoder | duration diff (frames, mean / max) | SNR vs PyTorch (median / min) | log-mel diff (dB, main / all bins) "
        "| decoder SNR vs ONNX fp32 | CER | cases worse than PyTorch | s / case |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['folder']} | {r['dit']} | {r['decoder']} | {f(r['dur_mean_abs'], '.4f')} / {f(r['dur_max_abs'], '.4f')} "
            f"| {f(r['snr_median'], '.1f')} / {f(r['snr_min'], '.1f')} | {f(r['logmel'], '.2f')} / {f(r['logmel_all'], '.2f')} "
            f"| {f(r['vs_fp32_snr_median'], '.1f')} | {r['cer'] * 100:.1f}% | {f(r['cer_cases_worse_than_torch'], 'd')} "
            f"| {f(r['seconds'], '.1f')} |")
    report = "\n".join(lines)
    (work / "score.json").write_text(json.dumps({"rows": rows, "detail": detail}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    if args.markdown:
        Path(args.markdown).write_text(report + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
