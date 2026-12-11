using System.Text.Json;
using IrodoriTts;
using IrodoriTts.IO;
using IrodoriTts.Sampling;
using IrodoriTts.V5;
using TorchSharp;
using static TorchSharp.torch;

/// <summary>Compares the v5 runtime with tools/parity/gen_v5_ref.py (CPU, fp32).</summary>
static class V5Check
{
    static double MaxAbs(float[] a, float[] b)
    {
        double m = 0;
        for (int k = 0; k < Math.Min(a.Length, b.Length); k++) m = Math.Max(m, Math.Abs(a[k] - b[k]));
        return m;
    }

    public static void Run(string ckpt, string codec, string refwav, string refPath)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var rt = InferenceRuntimeV5.Load(new RuntimeOptions { Checkpoint = ckpt, CodecWeights = codec, ReferenceCacheDirectory = null });
        Console.WriteLine($"load {sw.Elapsed.TotalSeconds:F1}s");
        using var r = new SafeTensorsFile(refPath);
        var texts = new[]
        {
            "こんにちは、私はAIです。",
            "<whisper>ねえ、聞こえる？</whisper>[笑い]本当に〜！？",
            "<emphasis>絶対</emphasis>に<slow>ゆっくり</slow>…話して。\tABC-DEF ―― ①",
            "Voice: 落ち着いた女性の声",
        };
        var expectedNorm = JsonSerializer.Deserialize<string[]>(r.Metadata["normalized"])!;
        var ckptDir = Path.GetDirectoryName(Path.GetFullPath(ckpt))!;
        var tokenizerDir = Directory.Exists(Path.Combine(ckptDir, "tokenizer")) ? Path.Combine(ckptDir, "tokenizer") : Path.Combine(Path.GetDirectoryName(ckptDir)!, "tokenizer");
        var enc = new TextConditionEncoderV5(new IrodoriTts.Text.TextTokenizer(IrodoriTts.Text.SubwordTokenizer.FromDirectory(tokenizerDir), true));
        for (int i = 0; i < texts.Length; i++)
        {
            var n = TextNormalizerV5.Normalize(texts[i], true);
            var (ids, _) = enc.EncodeStrict(new[] { n }, 1024, "text");
            var got = Enumerable.Range(0, ids.GetLength(1)).Select(c => ids[0, c]).ToArray();
            var exp = r.Read($"tok_{i}").data<long>().ToArray();
            Console.WriteLine($"text {i}: norm {(n == expectedNorm[i] ? "OK" : $"DIFF c#=[{n}] py=[{expectedNorm[i]}]")} tokens {(got.SequenceEqual(exp) ? "OK" : $"DIFF c#={string.Join(",", got)} py={string.Join(",", exp)}")}");
        }
        Tensor? latent = null;
        rt.LatentTap = z => latent = z.clone().DetachFromDisposeScope();
        var cases = new (string, SamplingRequest)[]
        {
            ("design", new SamplingRequest { Text = texts[1], VoiceCaption = "落ち着いた若い女性の声", StyleCaption = "ささやくように優しく", NumSteps = 6, Seed = 42 }),
            ("ref", new SamplingRequest { Text = "今日はいい天気ですね。散歩に行きましょう。", RefWavs = new[] { refwav }, StyleCaption = "楽しそうに", NumSteps = 6, Seed = 7, NumCandidates = 2, CfgGuidanceMode = CfgGuidanceMode.Alternating, Seconds = 2.0 }),
            ("plain", new SamplingRequest { Text = texts[2], NumSteps = 4, Seed = 3 }),
        };
        if (rt.ModelConfig.IsMeanFlow)
        {
            // The MeanFlow cases of gen_v5_ref.py: no voice caption, no guidance options, default steps (4).
            cases = new (string, SamplingRequest)[]
            {
                ("design", new SamplingRequest { Text = texts[1], StyleCaption = "ささやくように優しく", Seed = 42 }),
                ("ref", new SamplingRequest { Text = "今日はいい天気ですね。散歩に行きましょう。", RefWavs = new[] { refwav }, StyleCaption = "楽しそうに", NumSteps = 3, Seed = 7, NumCandidates = 2, Seconds = 2.0 }),
                ("plain", new SamplingRequest { Text = texts[2], Seed = 3 }),
            };
            try
            {
                rt.Synthesize(new SamplingRequest { Text = texts[0], VoiceCaption = "落ち着いた若い女性の声", Seed = 1 });
                Console.WriteLine("voice caption: NOT rejected (expected an ArgumentException)");
            }
            catch (ArgumentException e)
            {
                Console.WriteLine($"voice caption: rejected OK ({e.Message})");
            }
        }
        if (r.Metadata.TryGetValue("meanflow", out var refMeanFlow) && refMeanFlow != rt.ModelConfig.IsMeanFlow.ToString())
        {
            Console.WriteLine($"WARNING: the reference was made with meanflow={refMeanFlow}, the checkpoint has meanflow={rt.ModelConfig.IsMeanFlow}");
        }
        foreach (var (name, req) in cases)
        {
            sw.Restart();
            var res = rt.Synthesize(req);
            Console.WriteLine($"{name} time {sw.Elapsed.TotalSeconds:F1}s {string.Join(" | ", res.Messages.Where(m => m.Contains("duration")))}");
            var expLatent = r.Read($"{name}_latent");
            if (latent is not null)
            {
                Console.WriteLine($"  latent c#={string.Join("x", latent.shape)} py={string.Join("x", expLatent.shape)}"
                    + (latent.shape.SequenceEqual(expLatent.shape) ? $" maxabs={(latent - expLatent).abs().max().item<float>():E3} absmax={expLatent.abs().max().item<float>():F3}" : ""));
            }
            for (int i = 0; i < res.Audios.Count; i++)
            {
                var exp = r.Read($"{name}_{i}")[0].data<float>().ToArray();
                var got = res.Audios[i];
                Console.WriteLine($"  cand {i}: len c#={got.Length} py={exp.Length} maxabs={MaxAbs(exp, got):E3} peak={exp.Max(Math.Abs):F3}");
            }
        }
    }
}
