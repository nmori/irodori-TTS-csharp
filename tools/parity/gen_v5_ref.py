"""Reference outputs of an Irodori-TTS v5 checkpoint (Rectified Flow or MeanFlow) for ParityCheck v5 (CPU, fp32, no watermark).
usage: gen_v5_ref.py <model.safetensors> <dacvae weights.pth> <ref.wav> <out.safetensors>"""
import json, os, sys, time, torch
sys.path.insert(0, os.environ["IRODORI_TTS_REPO"])
from safetensors.torch import save_file
import irodori_tts.inference_runtime as ir
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from irodori_tts.text_normalization import normalize_text
from irodori_tts.tokenizer import encode_strict

ckpt, codec, refwav, out = sys.argv[1:5]
rt = InferenceRuntime.from_key(RuntimeKey(checkpoint=ckpt, model_device="cpu", codec_repo=codec, codec_device="cpu"))
class _NoWatermark:
    ready = False
rt.watermarker = _NoWatermark()

outs = {}
texts = [
    "こんにちは、私はAIです。",
    "<whisper>ねえ、聞こえる？</whisper>[笑い]本当に〜！？",
    "<emphasis>絶対</emphasis>に<slow>ゆっくり</slow>…話して。\tABC-DEF ―― ①",
    "Voice: 落ち着いた女性の声",
]
norm = [normalize_text(t, preserve_tags=True) for t in texts]
for i, t in enumerate(norm):
    ids, mask = encode_strict(rt.tokenizer, [t], 1024, "text")
    outs[f"tok_{i}"] = ids[0][mask[0]].contiguous()

latents = {}
orig = ir.generate_latents
def tap(*a, **k):
    x = orig(*a, **k)
    latents["x"] = x.clone()
    return x
ir.generate_latents = tap

cases = {
    "design": SamplingRequest(text=texts[1], voice_caption="落ち着いた若い女性の声", style_caption="ささやくように優しく", num_steps=6, seed=42),
    "ref": SamplingRequest(text="今日はいい天気ですね。散歩に行きましょう。", ref_wav=refwav, style_caption="楽しそうに", num_steps=6, seed=7, num_candidates=2, cfg_guidance_mode="alternating", seconds=2.0),
    "plain": SamplingRequest(text=texts[2], num_steps=4, seed=3),
}
if rt.is_meanflow:
    # A MeanFlow model takes no voice caption and no guidance; num_steps left unset uses its default (4).
    # Keep in sync with the MeanFlow cases of ParityCheck V5.cs.
    cases = {
        "design": SamplingRequest(text=texts[1], style_caption="ささやくように優しく", seed=42),
        "ref": SamplingRequest(text="今日はいい天気ですね。散歩に行きましょう。", ref_wav=refwav, style_caption="楽しそうに", num_steps=3, seed=7, num_candidates=2, seconds=2.0),
        "plain": SamplingRequest(text=texts[2], seed=3),
    }
for name, req in cases.items():
    t0 = time.time()
    res = rt.synthesize(req)
    print(name, "time", round(time.time() - t0, 1), [m for m in res.messages if "duration" in m], flush=True)
    outs[f"{name}_latent"] = latents["x"].float().contiguous()
    for i, a in enumerate(res.audios):
        outs[f"{name}_{i}"] = a.float().contiguous()
save_file(outs, out, metadata={"normalized": json.dumps(norm, ensure_ascii=False), "meanflow": str(rt.is_meanflow)})
