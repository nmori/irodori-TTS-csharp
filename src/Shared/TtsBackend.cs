using IrodoriTts.IO;
using IrodoriTts.Onnx;

namespace IrodoriTts.Hosting;

/// <summary>
/// A loaded engine (TorchSharp or ONNX Runtime) behind one synthesize call.
/// Shared by the CLI and the HTTP server (compiled into both).
/// </summary>
internal sealed class TtsBackend(
    Func<SamplingRequest, Action<string>?, SamplingResult> synthesize,
    IDisposable owner,
    string description,
    bool isMeanFlow,
    bool supportsSpeakerEmbedding) : IDisposable
{
    public string Description { get; } = description;
    public bool IsMeanFlow { get; } = isMeanFlow;
    /// <summary>Speaker Inversion embeddings (*.speaker.safetensors) work on both backends; .pt latents only on TorchSharp.</summary>
    public bool SupportsSpeakerEmbedding { get; } = supportsSpeakerEmbedding;

    public SamplingResult Synthesize(SamplingRequest r, Action<string>? log = null) => synthesize(r, log);

    /// <summary>Encode a request's reference clips ahead of time (no-op when the engine cannot).</summary>
    public void PrepareReference(SamplingRequest r) => PrepareReferenceAction?.Invoke(r);

    public Action<SamplingRequest>? PrepareReferenceAction { get; init; }

    /// <summary>An Irodori-TTS v5 model (separate voice / style captions, annotation tags).</summary>
    public bool IsV5 { get; init; }

    /// <summary>The ONNX model folder in use (null on TorchSharp).</summary>
    public string? OnnxDirectory { get; init; }

    /// <summary>
    /// Set when the PC should run the downloadable ONNX model (a discrete non-NVIDIA GPU, nothing chosen by hand):
    /// the server keeps it installed and up to date and switches to it (see <see cref="OnnxModelStore"/>).
    /// </summary>
    public OnnxAutoPlan? OnnxAuto { get; init; }

    /// <summary>How a TorchSharp engine was loaded (null on ONNX): to load it again with another precision.</summary>
    public TorchLoadPlan? TorchPlan { get; init; }

    /// <summary>The codec of a TorchSharp engine (null on ONNX), for sharing with a second model.</summary>
    public IrodoriTts.Codec.DacVaeCodec? Codec { get; init; }

    /// <summary>
    /// Free and total memory of the CUDA GPU just before this engine was loaded (null when not on CUDA): what the
    /// server's models can use, other programs and the CUDA context already taken off.
    /// </summary>
    public (long Free, long Total)? GpuMemoryBeforeLoad { get; private set; }

    public void Dispose() => owner.Dispose();

    /// <summary>
    /// Load an engine. <paramref name="option"/> returns an option value (or null) for keys such as
    /// "backend", "onnx-dir", "checkpoint"; <paramref name="flag"/> reports boolean switches.
    /// auto: NVIDIA GPU → TorchSharp CUDA; otherwise, with onnx-dir, ONNX on a discrete WebGPU GPU
    /// (AMD / Intel Arc ...) or ONNX on the CPU; without onnx-dir, TorchSharp CPU with the MeanFlow
    /// checkpoint. Integrated GPUs are skipped: they measured slower than the CPU.
    /// On a discrete non-NVIDIA GPU with nothing chosen by hand, the downloaded ONNX model
    /// (<see cref="OnnxModelStore"/>) is used when installed, and <see cref="OnnxAuto"/> is set.
    /// </summary>
    public static async Task<TtsBackend> LoadAsync(Func<string, string?> option, Func<string, bool> flag, Action<string> log)
    {
        string backend = (option("backend") ?? "auto").ToLowerInvariant();
        string? onnxDir = option("onnx-dir");
        // The distributed server carries only the CPU build of LibTorch; on an NVIDIA PC the CUDA build is
        // downloaded once. Either way it has to be loaded before the first TorchSharp call below.
        string? requestedDevice = option("model-device");
        string? libtorch = await LibTorchRuntime.Prepare(
            option("cuda-runtime-dir"),
            allowDownload: !flag("no-cuda-download"),
            wantCuda: backend != "onnx" && (requestedDevice is null || requestedDevice.StartsWith("cuda", StringComparison.OrdinalIgnoreCase)),
            log,
            new Progress<(string File, long D, long? T)>(x => ReportDownload(x.File, x.D, x.T)));
        if (libtorch is not null) log($"[runtime] LibTorch: {libtorch}");
        bool cuda = TorchSharp.torch.cuda.is_available();
        string? autoOnnxDevice = null;
        OnnxAutoPlan? onnxAuto = null;
        // The downloadable ONNX model: by default on a discrete non-NVIDIA GPU (NVIDIA is left out even when CUDA
        // is not up yet: the CUDA build of LibTorch is the faster path there); with --onnx-auto on any PC.
        if (backend == "auto" && onnxDir is null && requestedDevice is null
            && option("checkpoint") is null && option("hf-checkpoint") is null
            && (option("onnx-store") ?? OnnxModelStore.DefaultRoot) is string store)
        {
            bool discrete = OnnxInferenceRuntime.HasDiscreteWebGpu();
            if (flag("onnx-auto") || (discrete && !cuda && !LibTorchRuntime.HasNvidiaDriver))
            {
                // --onnx-device wins over the detection, as in the load below: the files picked are the ones it opens.
                var device = option("onnx-device") is string chosen
                    ? (chosen.Equals("cpu", StringComparison.OrdinalIgnoreCase) ? OnnxDevice.Cpu : OnnxDevice.WebGpu)
                    : discrete ? OnnxDevice.WebGpu : OnnxDevice.Cpu;
                string repo = option("onnx-repo") ?? Environment.GetEnvironmentVariable("IRODORI_ONNX_REPO") ?? OnnxModelStore.DefaultRepo;
                string revision = option("onnx-revision") ?? Environment.GetEnvironmentVariable("IRODORI_ONNX_REVISION") ?? OnnxModelStore.DefaultRevision;
                var files = OnnxFiles(device, option, flag);
                if (OnnxModelStore.FindInstalled(store, repo, revision, files) is string installed)
                {
                    onnxDir = installed;
                    backend = "onnx";
                    autoOnnxDevice = device == OnnxDevice.Cpu ? "cpu" : "webgpu";
                    log($"[backend] auto -> onnx ({autoOnnxDevice}), downloaded model: {installed}");
                }
                if (!flag("no-onnx-download"))
                {
                    onnxAuto = new OnnxAutoPlan(store, repo, revision, device, files);
                }
            }
        }
        if (backend == "auto")
        {
            if (cuda || option("model-device") is not null || onnxDir is null)
            {
                backend = "torch";
                log($"[backend] auto -> torch ({(cuda ? "cuda" : "cpu")})");
            }
            else
            {
                backend = "onnx";
                var adapters = OnnxInferenceRuntime.ListWebGpuAdapters();
                foreach (var a in adapters)
                {
                    log($"[backend] webgpu adapter: {a.Description} ({(a.Discrete ? "discrete" : "integrated")}, {a.VideoMemoryMB} MB)");
                }
                autoOnnxDevice = adapters.Any(a => a.Discrete) ? "webgpu" : "cpu";
                log($"[backend] auto -> onnx ({autoOnnxDevice})");
            }
        }

        if (backend == "onnx")
        {
            if (onnxDir is null) throw new ArgumentException("--backend onnx requires --onnx-dir (see tools/onnx_export).");
            var device = (option("onnx-device") ?? autoOnnxDevice ?? "webgpu").ToLowerInvariant() == "cpu"
                ? OnnxDevice.Cpu : OnnxDevice.WebGpu;
            return LoadOnnx(onnxDir, device, option, flag, log, onnxAuto);
        }
        if (backend != "torch") throw new ArgumentException($"Unknown --backend {backend}. Use auto, torch or onnx.");
        var plan = await ResolveTorchAsync(option, log).ConfigureAwait(false);
        // Measured before loading, on the device the model goes to: the memory this server's models may share (see the
        // server's GPU residency).
        var gpu = plan.OnCuda ? GpuMemory.Query(TorchSharp.torch.device(plan.ModelDevice)) : null;
        var loaded = LoadTorch(plan, log, onnxAuto);
        loaded.GpuMemoryBeforeLoad = gpu;
        return loaded;
    }

    /// <summary>
    /// Load a TorchSharp engine; LibTorch must already be prepared (<see cref="LoadAsync"/> does it). A v5
    /// checkpoint gets the v5 runtime. Also used to load a second model next to the first (the server's v5 model).
    /// </summary>
    public static async Task<TtsBackend> LoadTorchAsync(Func<string, string?> option, Action<string> log, OnnxAutoPlan? onnxAuto = null) =>
        LoadTorch(await ResolveTorchAsync(option, log).ConfigureAwait(false), log, onnxAuto);

    /// <summary>
    /// The files (downloaded when needed) and the placement of a TorchSharp engine, without loading it: a server
    /// downloads first and decides afterwards how the model fits on the GPU (<see cref="TorchLoadPlan"/>).
    /// </summary>
    public static async Task<TorchLoadPlan> ResolveTorchAsync(Func<string, string?> option, Action<string> log)
    {
        bool cuda = TorchSharp.torch.cuda.is_available();
        string modelDevice = option("model-device") ?? (cuda ? "cuda" : "cpu");
        string codecDevice = option("codec-device") ?? modelDevice;
        string? hfCheckpoint = option("hf-checkpoint");
        if (option("checkpoint") is null && hfCheckpoint is null && modelDevice == "cpu")
        {
            hfCheckpoint = "Aratako/Irodori-TTS-v4.1-Small-MF";
            log("[backend] no GPU: using the MeanFlow checkpoint (4 steps). Pass --hf-checkpoint to override.");
        }
        string precision = FitPrecisionToDevice(ModelPrecision(option("model-precision"), modelDevice), modelDevice, log);
        string codecPrecision = option("codec-precision") ?? DefaultPrecision(codecDevice);
        // A precision the device cannot run fails now, not after the model download.
        InferenceRuntime.ResolveDType(precision, TorchSharp.torch.device(modelDevice));
        InferenceRuntime.ResolveCodecDType(codecPrecision, TorchSharp.torch.device(codecDevice));
        var progress = new Progress<(string File, long D, long? T)>(x => ReportDownload(x.File, x.D, x.T));
        string checkpoint = option("checkpoint")
            ?? await HuggingFaceHub.DownloadCheckpointAsync(hfCheckpoint ?? "Aratako/Irodori-TTS-v4.1-Small", progress);
        string codecWeights = option("codec-weights")
            ?? await HuggingFaceHub.DownloadAsync(
                option("codec-repo") ?? "Aratako/Semantic-DACVAE-Japanese-32dim", "weights.pth",
                progress: new Progress<(long D, long? T)>(x => ReportDownload("weights.pth", x.D, x.T)));
        Console.Error.WriteLine();
        return new TorchLoadPlan(checkpoint, codecWeights, option("tokenizer-dir"), modelDevice, precision, codecDevice, codecPrecision);
    }

    /// <summary>
    /// Load a TorchSharp engine from <paramref name="plan"/>. <paramref name="sharedCodec"/>: a codec another engine
    /// already holds, used instead of loading a second copy when it has the plan's device and precision.
    /// </summary>
    public static TtsBackend LoadTorch(TorchLoadPlan plan, Action<string> log, OnnxAutoPlan? onnxAuto = null, IrodoriTts.Codec.DacVaeCodec? sharedCodec = null)
    {
        var loadWatch = System.Diagnostics.Stopwatch.StartNew();
        log($"[load] checkpoint={plan.Checkpoint}");
        var runtimeOptions = new RuntimeOptions
        {
            Checkpoint = plan.Checkpoint,
            CodecWeights = plan.CodecWeights,
            TokenizerDirectory = plan.TokenizerDirectory,
            ModelDevice = plan.ModelDevice,
            ModelPrecision = plan.Precision,
            CodecDevice = plan.CodecDevice,
            CodecPrecision = plan.CodecPrecision,
            SharedCodec = sharedCodec,
        };
        bool modelInt8 = plan.Precision.Trim().Equals("int8", StringComparison.OrdinalIgnoreCase);
        if (modelInt8 && !IrodoriTts.Model.Linear.CpuInt8Supported) log("[backend] model int8 needs AVX2, which this CPU lacks; the model runs in fp32");
        if (modelInt8 || plan.CodecPrecision.Trim().Equals("int8", StringComparison.OrdinalIgnoreCase))
        {
            log($"[backend] int8 kernel: {IrodoriTts.Codec.Int8Decoder.KernelDescription}");
        }
        if (IrodoriTts.V5.InferenceRuntimeV5.IsV5Checkpoint(plan.Checkpoint))
        {
            var v5 = IrodoriTts.V5.InferenceRuntimeV5.Load(runtimeOptions);
            log($"[load] v5 model done in {loadWatch.Elapsed.TotalSeconds:F1} s (model={plan.ModelDevice}, codec={plan.CodecDevice}{Shared(v5.Codec)})");
            return new TtsBackend(v5.Synthesize, v5, $"torch v5 ({plan.ModelDevice}, {plan.Precision})", isMeanFlow: v5.ModelConfig.IsMeanFlow, supportsSpeakerEmbedding: true)
            {
                OnnxAuto = onnxAuto,
                PrepareReferenceAction = v5.PrepareReference,
                IsV5 = true,
                TorchPlan = plan,
                Codec = v5.Codec,
            };
        }
        var runtime = InferenceRuntime.Load(runtimeOptions);
        log($"[load] done in {loadWatch.Elapsed.TotalSeconds:F1} s (model={plan.ModelDevice}, codec={plan.CodecDevice}{Shared(runtime.Codec)})");
        return new TtsBackend(runtime.Synthesize, runtime, $"torch ({plan.ModelDevice}, {plan.Precision})",
            runtime.ModelConfig.IsMeanFlow, supportsSpeakerEmbedding: true)
        {
            OnnxAuto = onnxAuto,
            PrepareReferenceAction = runtime.PrepareReference,
            TorchPlan = plan,
            Codec = runtime.Codec,
        };

        string Shared(IrodoriTts.Codec.DacVaeCodec codec)
        {
            bool wantInt8 = plan.CodecPrecision.Trim().Equals("int8", StringComparison.OrdinalIgnoreCase);
            if (wantInt8 && !codec.Int8) log("[backend] codec int8 needs AVX2, which this CPU lacks; the codec decodes in fp32");
            return (codec.Int8 ? ", int8 decoder" : "") + (ReferenceEquals(codec, sharedCodec) ? ", shared" : "");
        }
    }

    /// <summary>
    /// The model's and the codec's precision when none is given: int8 on the CPU (when it has AVX2), fp32 on CUDA.
    /// On v4.1-Small-MF on the CPU, int8 synthesized 8 sentences in 16.8 to 16.9 s instead of 49.9 to 52.2 s, with
    /// a log-mel difference from fp32 of 1.19 dB (ONNX's int8 DiT, the default there: 1.27 dB) and the same peak
    /// memory (i7-13700H, 2026-12-15).
    /// </summary>
    internal static string DefaultPrecision(string device) => DefaultPrecision(device, IrodoriTts.Model.Linear.CpuInt8Supported);

    internal static string DefaultPrecision(string device, bool cpuInt8Supported) =>
        device.StartsWith("cuda", StringComparison.OrdinalIgnoreCase) || !cpuInt8Supported ? "fp32" : "int8";

    /// <summary>
    /// The model's precision for <paramref name="given"/> (--model-precision; null: none, the default): auto is bf16
    /// on CUDA and the default elsewhere.
    /// </summary>
    internal static string ModelPrecision(string? given, string modelDevice)
    {
        string precision = given ?? DefaultPrecision(modelDevice);
        if (!precision.Equals("auto", StringComparison.OrdinalIgnoreCase)) return precision;
        return modelDevice.StartsWith("cuda", StringComparison.OrdinalIgnoreCase) ? "bf16" : DefaultPrecision(modelDevice);
    }

    /// <summary>
    /// tf32 / bf16 run only on CUDA, int8 only on the CPU. A launcher that asks for one as a speed preference (a
    /// host app's "quality" setting) cannot know where this PC ends up: the CUDA build of LibTorch may not be
    /// downloaded yet, or the user chose the CPU. Rather than refuse to start, such a request falls back to fp32,
    /// with a line in the log. An unknown name is left as is, so it still fails with its message.
    /// </summary>
    internal static string FitPrecisionToDevice(string precision, string modelDevice, Action<string> log)
    {
        bool cudaOnly = precision.Trim().Equals("tf32", StringComparison.OrdinalIgnoreCase)
            || precision.Trim().Equals("bf16", StringComparison.OrdinalIgnoreCase);
        bool cuda = modelDevice.StartsWith("cuda", StringComparison.OrdinalIgnoreCase);
        if (cudaOnly && !cuda)
        {
            log($"[backend] precision {precision.Trim()} needs CUDA; using fp32 on {modelDevice}");
            return "fp32";
        }
        if (cuda && precision.Trim().Equals("int8", StringComparison.OrdinalIgnoreCase))
        {
            log($"[backend] precision int8 runs on the CPU only; using fp32 on {modelDevice}");
            return "fp32";
        }
        return precision;
    }

    /// <summary>Load an ONNX model folder (also used to switch to a freshly downloaded one).</summary>
    public static TtsBackend LoadOnnx(string onnxDir, OnnxDevice device, Func<string, string?> option, Func<string, bool> flag,
        Action<string> log, OnnxAutoPlan? onnxAuto = null)
    {
        var loadWatch = System.Diagnostics.Stopwatch.StartNew();
        var onnx = OnnxInferenceRuntime.Load(OnnxOptions(onnxDir, device, option, flag));
        if (device == OnnxDevice.Cpu && !flag("onnx-dit-float") && !OnnxInferenceRuntime.CpuIntegerProductsExact)
        {
            log("[backend] the int8 DiT needs AVX-VNNI or AVX512-VNNI (ONNX Runtime's AVX2 int8 sums saturate); the DiT runs in fp32");
        }
        string desc = $"onnx ({device}{(onnx.AdapterDescription is string ad ? ": " + ad : "")}, DiT {onnx.DitPrecision}, decoder {onnx.DecoderPrecision})";
        log($"[load] {desc} done in {loadWatch.Elapsed.TotalSeconds:F1} s: {onnxDir}");
        return new TtsBackend(onnx.Synthesize, onnx, desc, onnx.ModelConfig.IsMeanFlow, supportsSpeakerEmbedding: true)
        {
            OnnxDirectory = Path.GetFullPath(onnxDir),
            OnnxAuto = onnxAuto,
            PrepareReferenceAction = onnx.PrepareReference,
        };
    }

    /// <summary>The ONNX runtime's options from the command line.</summary>
    private static OnnxRuntimeOptions OnnxOptions(string onnxDir, OnnxDevice device, Func<string, string?> option, Func<string, bool> flag) => new()
    {
        ModelDirectory = onnxDir,
        Device = device,
        EncoderDevice = flag("onnx-encoders-on-cpu") ? OnnxDevice.Cpu : null,
        WebGpuPowerPreference = option("webgpu-power") ?? "high-performance",
        DecoderFp16 = flag("onnx-decoder-fp32") ? false : null,
        DecoderInt8 = flag("onnx-decoder-fp32") ? false : null,
        DitInt8 = flag("onnx-dit-float") ? false : null,
    };

    /// <summary>
    /// The files of the downloadable model that <see cref="LoadOnnx"/> opens with these options on this machine:
    /// what the store downloads (a CPU does not need the WebGPU graphs, and the other way round).
    /// </summary>
    private static OnnxModelStore.FileSelector OnnxFiles(OnnxDevice device, Func<string, string?> option, Func<string, bool> flag) =>
        files => OnnxInferenceRuntime.FilesToOpen(OnnxOptions("", device, option, flag), files);

    /// <summary>
    /// Download progress as whole lines every 10% (or 100 MB) instead of a "\r" status line updated per
    /// chunk. Set when the log goes to a file, where the status line would add a line per chunk.
    /// </summary>
    public static bool LineProgress { get; set; }

    private static readonly Dictionary<string, long> s_lastProgressStep = new();

    private static void ReportDownload(string file, long done, long? total)
    {
        bool known = total is long t && t > 0;
        long step = known ? done * (LineProgress ? 10 : 1000) / total!.Value : done / (LineProgress ? 100 : 1) / 1048576;
        lock (s_lastProgressStep)
        {
            if (s_lastProgressStep.TryGetValue(file, out long last) && last == step) return;
            s_lastProgressStep[file] = step;
        }
        string pct = known ? $"{done * 100.0 / total!.Value,5:F1}%" : $"{done / 1048576.0:F0} MB";
        if (LineProgress) Console.Error.WriteLine($"[download] {file}: {pct}");
        else Console.Error.Write($"\r[download] {file}: {pct}   ");
    }
}

/// <summary>Where the downloadable ONNX model is kept and which one (see <see cref="TtsBackend.OnnxAuto"/>).</summary>
/// <summary>The files and placement of a TorchSharp engine (<see cref="TtsBackend.ResolveTorchAsync"/>).</summary>
internal sealed record TorchLoadPlan(string Checkpoint, string CodecWeights, string? TokenizerDirectory,
    string ModelDevice, string Precision, string CodecDevice, string CodecPrecision)
{
    public bool OnCuda => ModelDevice.StartsWith("cuda", StringComparison.OrdinalIgnoreCase);

    /// <summary>Bytes the model's weights take on its device in <paramref name="precision"/> (default: the plan's).</summary>
    public long EstimateModelBytes(string? precision = null) =>
        GpuMemory.EstimateWeightBytes(Checkpoint, InferenceRuntime.ResolveDType(precision ?? Precision, TorchSharp.torch.device(ModelDevice)));
}

/// <param name="Files">The files of the model to download: the ones the engine opens with this device and options.</param>
internal sealed record OnnxAutoPlan(string Root, string Repo, string Revision, OnnxDevice Device, OnnxModelStore.FileSelector Files);
