"""
Synthesize the verification cases with the original PyTorch model (Irodori-TTS, CPU, float32): the reference that the
ONNX runs (ParityCheck onnx) are compared against.

    python make_reference.py --irodori-repo <Irodori-TTS> --checkpoint <model.safetensors> --codec <weights.pth> \
        --voices <folder with the reference WAVs named in sentences.json> --out <work dir>

Writes <out>/cases.json (each case's text, condition, seed and the predicted duration), <out>/torch/<id>.wav and
<out>/torch_alt/<id>.wav (the same case with another seed: how far apart two takes of one sentence are).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--irodori-repo", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--codec", required=True)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sentences", default=str(HERE / "sentences.json"))
    ap.add_argument("--num-steps", type=int, default=4)
    args = ap.parse_args()

    sys.path.insert(0, args.irodori_repo)
    import soundfile as sf
    import torch
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    torch.set_num_threads(max(1, torch.get_num_threads()))
    spec = json.loads(Path(args.sentences).read_text(encoding="utf-8"))
    out = Path(args.out)
    (out / "torch").mkdir(parents=True, exist_ok=True)
    (out / "torch_alt").mkdir(parents=True, exist_ok=True)

    rt = InferenceRuntime.from_key(RuntimeKey(checkpoint=args.checkpoint, model_device="cpu", codec_repo=args.codec,
                                              codec_device="cpu"))
    rt.watermarker.model = None  # the ONNX runtime does not watermark either

    conds = spec["conditions"]
    cases = []
    for si, sentence in enumerate(spec["sentences"]):
        for ki, seed in enumerate(spec["seeds"]):
            cond = conds[(si + ki) % len(conds)]
            cases.append({
                "id": f"s{si:02d}_k{ki}",
                "text": sentence["text"],
                "reading": sentence["reading"],
                "condition": cond["name"],
                "caption": cond.get("caption"),
                "ref": str(Path(args.voices) / cond["ref"]) if cond.get("ref") else None,
                "seed": seed,
                "alt_seed": seed + spec["alt_seed_offset"],
                "num_steps": args.num_steps,
            })

    for case in cases:
        for folder, seed in (("torch", case["seed"]), ("torch_alt", case["alt_seed"])):
            t0 = time.time()
            res = rt.synthesize(SamplingRequest(
                text=case["text"], caption=case["caption"], ref_wav=case["ref"], no_ref=case["ref"] is None,
                seed=seed, num_steps=case["num_steps"]))
            audio = res.audio.detach().float().cpu().reshape(-1).numpy()
            sf.write(str(out / folder / f"{case['id']}.wav"), audio, res.sample_rate, subtype="FLOAT")
            frames = next((float(m) for msg in res.messages
                           for m in re.findall(r"predicted duration frames=([0-9.]+)", msg)), None)
            if folder == "torch":
                case["torch_frames"] = frames
                case["torch_samples"] = int(audio.shape[0])
            print(f"[{folder}] {case['id']} {case['condition']:14s} frames={frames} {time.time() - t0:.1f}s", flush=True)

    (out / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(cases)} cases to {out}")


if __name__ == "__main__":
    main()
