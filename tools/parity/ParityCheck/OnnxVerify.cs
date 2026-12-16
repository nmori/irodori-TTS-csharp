using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using IrodoriTts;
using IrodoriTts.Audio;
using IrodoriTts.Onnx;
using static TorchSharp.torch;

/// <summary>
/// Synthesize the cases of tools/onnx_export/verify (make_reference.py wrote cases.json) with an ONNX model folder,
/// once per precision setting, with the initial noise of the PyTorch run (torch.Generator(seed) on the CPU, one
/// randn of the latent's size, as irodori_tts.meanflow draws it). score.py compares the WAVs with the PyTorch ones.
/// </summary>
static class OnnxVerify
{
    static readonly (string Name, OnnxDevice Device, bool? DitInt8, bool? DecoderInt8, bool? DecoderFp16)[] Settings =
    [
        ("cpu-fp32", OnnxDevice.Cpu, false, false, false),       // the conversion alone
        ("cpu-dit-int8", OnnxDevice.Cpu, true, false, false),    // + int8 DiT
        ("cpu-dec-int8", OnnxDevice.Cpu, false, true, false),    // + int8 decoder (dacvae_decoder_weights.safetensors)
        ("cpu-dec-fp16", OnnxDevice.Cpu, false, false, true),    // + fp16 decoder (the WebGPU one, run on the CPU)
        ("cpu-default", OnnxDevice.Cpu, null, null, null),       // what the server picks on this CPU
        ("webgpu-default", OnnxDevice.WebGpu, null, null, null), // what the server picks on a discrete GPU
    ];

    public static void Run(string onnxDir, string workDir, string[] only)
    {
        // The runtime writes its log (the duration read below) in the current culture: with this one, 123.4 not 123,4.
        System.Globalization.CultureInfo.CurrentCulture = System.Globalization.CultureInfo.InvariantCulture;
        System.Globalization.CultureInfo.DefaultThreadCurrentCulture = System.Globalization.CultureInfo.InvariantCulture;
        var cases = JsonNode.Parse(File.ReadAllText(Path.Combine(workDir, "cases.json")))!.AsArray();
        Console.WriteLine($"CPU integer products exact: {OnnxInferenceRuntime.CpuIntegerProductsExact}");
        foreach (var s in Settings.Where(s => only.Length == 0 || only.Contains(s.Name)))
        {
            if (s.Device == OnnxDevice.WebGpu && !OnnxInferenceRuntime.HasDiscreteWebGpu())
            {
                Console.WriteLine($"[{s.Name}] skipped: no discrete WebGPU adapter");
                continue;
            }
            using var rt = OnnxInferenceRuntime.Load(new OnnxRuntimeOptions
            {
                ModelDirectory = onnxDir,
                Device = s.Device,
                DitInt8 = s.DitInt8,
                DecoderInt8 = s.DecoderInt8,
                DecoderFp16 = s.DecoderFp16,
                ReferenceCacheDirectory = null,
                NoiseGenerator = TorchNoise,
            });
            string dir = Path.Combine(workDir, s.Name);
            Directory.CreateDirectory(dir);
            var results = new JsonArray();
            Console.WriteLine($"[{s.Name}] DiT {rt.DitPrecision}, decoder {rt.DecoderPrecision}");
            foreach (var c in cases.Select(c => c!.AsObject()))
            {
                string id = c["id"]!.GetValue<string>();
                string? refWav = c["ref"]?.GetValue<string>();
                var req = new SamplingRequest
                {
                    Text = c["text"]!.GetValue<string>(),
                    Caption = c["caption"]?.GetValue<string>(),
                    RefWavs = refWav is null ? null : [refWav],
                    NoRef = refWav is null,
                    Seed = c["seed"]!.GetValue<long>(),
                    NumSteps = c["num_steps"]!.GetValue<int>(),
                };
                var sw = Stopwatch.StartNew();
                var res = rt.Synthesize(req);
                double seconds = sw.Elapsed.TotalSeconds;
                WavFile.WriteFloat32(Path.Combine(dir, id + ".wav"), [res.Audio], res.SampleRate);
                double? frames = res.Messages.Select(m => System.Text.RegularExpressions.Regex.Match(m, @"predicted duration frames=([0-9.]+)"))
                    .Where(m => m.Success).Select(m => (double?)double.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture)).FirstOrDefault();
                results.Add(new JsonObject
                {
                    ["id"] = id, ["frames"] = frames, ["samples"] = res.Audio.Length, ["seconds"] = Math.Round(seconds, 3),
                });
                Console.WriteLine($"[{s.Name}] {id} frames={frames:F2} (torch {c["torch_frames"]}) {seconds:F1}s");
            }
            File.WriteAllText(Path.Combine(dir, "results.json"), new JsonObject
            {
                ["setting"] = s.Name, ["device"] = s.Device.ToString(), ["adapter"] = rt.AdapterDescription,
                ["dit"] = rt.DitPrecision, ["decoder"] = rt.DecoderPrecision, ["cases"] = results,
            }.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }
    }

    /// <summary>The noise irodori_tts draws: torch.randn of the latent's size from torch.Generator("cpu").manual_seed(seed).</summary>
    static float[] TorchNoise(long seed, long count)
    {
        using var g = new TorchSharp.torch.Generator((ulong)seed);
        using var t = randn([count], generator: g);
        return t.data<float>().ToArray();
    }
}
