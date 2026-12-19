using System.Globalization;
using IrodoriTts;
using IrodoriTts.Hosting;
using IrodoriTts.IO;
using IrodoriTts.Server;

var opts = Args.Parse(args);
if (opts.ContainsKey("help") || opts.ContainsKey("h"))
{
    Console.WriteLine(Args.Usage);
    return 0;
}

// VOICEVOX (--voicevox): the VOICEVOX editor starts the engine with "--host <H> --port <P>", plus "--use_gpu" in its
// GPU mode, and reads its output as UTF-8 (VV_OUTPUT_LOG_UTF8=1).
bool voicevox = opts.ContainsKey("voicevox");
if (voicevox)
{
    if (Console.IsOutputRedirected) Console.OutputEncoding = new System.Text.UTF8Encoding(false);
    // VOICEVOX's CPU mode (no --use_gpu) stays on the CPU, as VOICEVOX ENGINE does: no CUDA download, and the
    // MeanFlow checkpoint (TtsBackend picks it on the CPU). The GPU mode chooses like the plain server does.
    if (!opts.ContainsKey("use_gpu") && Args.EngineOption(opts, "model-device", Environment.GetEnvironmentVariable) is null
        && Args.Str(opts, "backend") is null && Args.Str(opts, "onnx-dir") is null)
    {
        opts["model-device"] = ["cpu"];
    }
}
// The engine's settings (its settings page, GET /setting): the quality applies to each synthesis, the rest to the
// options the model loads with, here before it loads.
IrodoriTts.Server.Voicevox.VoicevoxSettingsStore? voicevoxSettings = null;
IrodoriTts.Server.Voicevox.VoicevoxUserDict? voicevoxUserDict = null;
Task<IrodoriTts.Text.Kanalizer?>? voicevoxKanalizer = null;
Task<IrodoriTts.Audio.IPhonemeRecognizer?>? voicevoxPhonemes = null;
IrodoriTts.Server.Voicevox.VoicevoxReadings? voicevoxReadings = null;
IrodoriTts.Server.Voicevox.VoicevoxTeachers? voicevoxTeachers = null;
List<string> voicevoxNotes = [];
var discreteWebGpuOnce = new Lazy<bool>(HasDiscreteWebGpu);
if (voicevox)
{
    voicevoxSettings = new(Path.Combine(VoicevoxDataDir(), "voicevox-settings.json"));
    if (voicevoxSettings.LoadError is string loadError) Console.WriteLine($"[voicevox] {loadError}");
    voicevoxUserDict = new(Path.Combine(VoicevoxDataDir(), "voicevox-user-dict.json"));
    if (voicevoxUserDict.LoadError is string dictError) Console.WriteLine($"[voicevox] {dictError}");
    // English words → katakana (kanalizer, ~4 MB, fetched once): the model reads them far better that way.
    voicevoxKanalizer = Task.Run<IrodoriTts.Text.Kanalizer?>(async () =>
    {
        try
        {
            string path = await IrodoriTts.IO.HuggingFaceHub.DownloadAsync(IrodoriTts.Text.Kanalizer.Repo, IrodoriTts.Text.Kanalizer.FileName,
                IrodoriTts.Text.Kanalizer.Revision);
            return new IrodoriTts.Text.Kanalizer(path);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[voicevox] English words are read as written: the katakana model could not be loaded ({ex.GetBaseException().Message})");
            return null;
        }
    });
    // Editing morae (setting mora_editing) and singing (song): the phoneme recognizer (~120 MB, fetched once), and
    // what the sentences read as, kept next to the settings.
    if (voicevoxSettings.Running.MoraEditingOn || voicevoxSettings.Running.SongOn)
    {
        voicevoxPhonemes = Task.Run<IrodoriTts.Audio.IPhonemeRecognizer?>(async () =>
        {
            try
            {
                var recognizer = await IrodoriTts.Onnx.PhonemeCtc.LoadAsync();
                Console.WriteLine("[voicevox] the phoneme recognizer is ready (mora editing / song)");
                return recognizer;
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[voicevox] morae cannot be edited nor songs sung: the phoneme recognizer could not be loaded ({ex.GetBaseException().Message})");
                return null;
            }
        });
        voicevoxReadings = new(Path.Combine(VoicevoxDataDir(), "voicevox-readings.json"));
        if (voicevoxReadings.LoadError is string readingsError) Console.WriteLine($"[voicevox] {readingsError}");
    }
    // VOICEVOX ENGINE's singing teachers as this engine's (the editor's 歌い方).
    if (voicevoxSettings.Running.SongTeacherOn && IrodoriTts.Server.Voicevox.VoicevoxSettings.IsLocalEngineUrl(voicevoxSettings.Running.SongTeacherUrl))
        voicevoxTeachers = new(voicevoxSettings.Running.SongTeacherUrl, Path.Combine(VoicevoxDataDir(), "voicevox-teachers.json"));
    bool useGpu = opts.ContainsKey("use_gpu");
    bool discreteWebGpu = useGpu && discreteWebGpuOnce.Value;
    voicevoxNotes = IrodoriTts.Server.Voicevox.VoicevoxStartup.Apply(opts, voicevoxSettings.Running, useGpu,
        LibTorchRuntime.HasNvidiaDriver, discreteWebGpu, Environment.GetEnvironmentVariable);
    Console.WriteLine($"[voicevox] settings {voicevoxSettings.Running.ToJson().ToJsonString()} ({voicevoxSettings.FilePath})");
    foreach (var note in voicevoxNotes) Console.WriteLine($"[voicevox] {note}");
}
string Opt(string key, string env, string fallback) =>
    Args.Str(opts, key) ?? Environment.GetEnvironmentVariable(env) ?? fallback;

// Started without a console (e.g. by a host app that launches the server): write the log to a file instead.
if (Args.Str(opts, "log-file") is string logFile)
{
    var dir = Path.GetDirectoryName(Path.GetFullPath(logFile));
    if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
    var writer = new StreamWriter(new FileStream(logFile, FileMode.Create, FileAccess.Write, FileShare.ReadWrite)) { AutoFlush = true };
    Console.SetOut(writer);
    Console.SetError(writer);
    TtsBackend.LineProgress = true;
    Console.WriteLine($"[server] started {DateTime.Now:yyyy-MM-dd HH:mm:ss} pid={Environment.ProcessId} args={string.Join(' ', args)}");
}

// Exit together with the process that launched us, so the model does not keep holding (GPU) memory.
using var parentExited = new CancellationTokenSource();
if (Args.Str(opts, "parent-pid") is string parentPidText)
{
    try
    {
        var parent = System.Diagnostics.Process.GetProcessById(int.Parse(parentPidText, CultureInfo.InvariantCulture));
        _ = Task.Run(async () =>
        {
            await parent.WaitForExitAsync();
            Console.WriteLine($"[server] parent process {parentPidText} exited; shutting down.");
            parentExited.Cancel();
        });
    }
    catch (ArgumentException)
    {
        Console.Error.WriteLine($"error: parent process {parentPidText} is not running.");
        return 1;
    }
}


var options = new ServerOptions
{
    Host = Opt("host", "IRODORI_HOST", "127.0.0.1"),
    Port = int.Parse(Opt("port", "IRODORI_PORT", voicevox ? "50121" : "8088"), CultureInfo.InvariantCulture),
    ModelName = Opt("model-name", "IRODORI_MODEL_NAME", "irodori-tts"),
    ApiKey = Args.Str(opts, "api-key") ?? Environment.GetEnvironmentVariable("IRODORI_API_KEY"),
    AllowedHosts = Opt("allowed-hosts", "IRODORI_ALLOWED_HOSTS", "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
    DefaultVoice = Args.Str(opts, "default-voice") ?? Environment.GetEnvironmentVariable("IRODORI_DEFAULT_VOICE"),
    AllowNoRef = !Opt("allow-no-ref-voice", "IRODORI_ALLOW_NO_REF_VOICE", "true").Equals("false", StringComparison.OrdinalIgnoreCase),
    VoicesDir = Args.Str(opts, "voices-dir") ?? Environment.GetEnvironmentVariable("IRODORI_VOICES_DIR") ?? (voicevox ? VoicevoxVoicesDir() : "voices"),
    ChunkingEnabled = !Opt("chunking", "IRODORI_DEFAULT_CHUNKING_ENABLED", "true").Equals("false", StringComparison.OrdinalIgnoreCase),
    ChunkMinChars = int.Parse(Opt("chunk-min-chars", "IRODORI_DEFAULT_CHUNK_MIN_CHARS", "80"), CultureInfo.InvariantCulture),
    FirstSentenceChunkMinChars = Opt("first-sentence-chunk-min-chars", "IRODORI_DEFAULT_FIRST_SENTENCE_CHUNK_MIN_CHARS", "") is { Length: > 0 } fs
        ? int.Parse(fs, CultureInfo.InvariantCulture) : null,
};

// The port is opened only after the model has loaded (seconds to minutes). Check it is free first, so that when
// another server already holds it (e.g. a second app on the same PC) we exit at once with a code the launcher
// recognizes (a host app can then start it again on a free port) instead of loading the model for nothing.
if (!PortIsFree(options.Host, options.Port))
{
    Console.Error.WriteLine($"error: port {options.Port} on {options.Host} is already in use.");
    return 3;   // exit code "port in use" (documented in README)
}

TtsBackend? backend = null;
SwitchableEngine? engine = null;
// On TorchSharp the main model and v5 share the codec and run one at a time, and on a GPU they are loaded so that
// they fit in its memory (GpuResidency). Not with the downloadable ONNX model, which replaces the main engine.
GpuResidency? residency = null;
IrodoriTts.Codec.DacVaeCodec? sharedCodec = null;
var onnxStatus = new StatusBox();

Task<TtsBackend> LoadBackendAsync() =>
    TtsBackend.LoadAsync(key => Args.EngineOption(opts, key, Environment.GetEnvironmentVariable), key => opts.ContainsKey(key), Console.WriteLine);

// The main engine. With --voicevox the port opens first and the model loads (and on first use downloads) behind it:
// the VOICEVOX editor gives an engine about 100 s to answer GET /version and would report a failed start.
Task<ISpeechEngine> mainTask;
if (voicevox)
{
    mainTask = Task.Run(async () =>
    {
        try
        {
            return SetUp(await LoadBackendAsync());
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"error: the model could not be loaded: {ex.Message}");
            throw;
        }
    });
}
else
{
    try
    {
        var loaded = await LoadBackendAsync();
        if (parentExited.IsCancellationRequested) return 0;
        mainTask = Task.FromResult(SetUp(loaded));
    }
    catch (Exception ex) when (ex is ArgumentException or FileNotFoundException or InvalidDataException or NotSupportedException or HttpRequestException)
    {
        Console.Error.WriteLine($"error: {ex.Message}");
        return 1;
    }
}

ISpeechEngine SetUp(TtsBackend loaded)
{
    backend = loaded;
    // The machine and the engine in use, so a report from another PC can be judged from this log alone.
    try
    {
        Console.WriteLine($"[diag] {SpeechDiagnostics.DescribeMachine()}");
        Console.WriteLine($"[diag] nvidia-driver={LibTorchRuntime.HasNvidiaDriver} cuda={TorchSharp.torch.cuda.is_available()} " +
                          $"cuda-devices={(TorchSharp.torch.cuda.is_available() ? TorchSharp.torch.cuda.device_count() : 0)}");
        foreach (var a in IrodoriTts.Onnx.OnnxInferenceRuntime.ListWebGpuAdapters())
        {
            Console.WriteLine($"[diag] gpu: {a.Description} (vendor {a.Vendor}, {(a.Discrete ? "discrete" : "integrated")}, {a.VideoMemoryMB} MB)");
        }
        Console.WriteLine($"[diag] backend={loaded.Description} meanflow={loaded.IsMeanFlow}");
    }
    catch (Exception ex)
    {
        Console.WriteLine($"[diag] machine info skipped: {ex.Message}");
    }

    var switchable = new SwitchableEngine(new BackendEngine(loaded));
    engine = switchable;
    if (loaded.OnnxAuto is not null)
    {
        onnxStatus.Value = loaded.OnnxDirectory is string inUse ? Ready(inUse) : new OnnxModelStatus("pending");
    }
    if (!(opts.ContainsKey("no-v5") && opts.ContainsKey("no-v5-mf")) && loaded.TorchPlan is { } mainPlan && loaded.Codec is { } mainCodec && loaded.OnnxAuto is null)
    {
        long? budget = !mainPlan.OnCuda ? null
            : Args.Str(opts, "gpu-memory-mb") is string budgetMb ? long.Parse(budgetMb, CultureInfo.InvariantCulture) * 1048576
            : loaded.GpuMemoryBeforeLoad?.Free;
        long workspace = long.Parse(Args.Str(opts, "gpu-workspace-mb") ?? "1536", CultureInfo.InvariantCulture) * 1048576;
        var gpu = new GpuResidency(budget, workspace, Console.WriteLine);
        var codec = mainCodec.Share();
        // Counted only when the codec is on the models' GPU (--codec-device can put it on the CPU or another GPU).
        var modelDevice = TorchSharp.torch.device(mainPlan.ModelDevice);
        bool codecOnModelGpu = codec.Device.type == modelDevice.type && Math.Max(codec.Device.index, 0) == Math.Max(modelDevice.index, 0);
        gpu.SharedBytes = codecOnModelGpu ? codec.ParameterBytes : 0;
        if (budget is long b)
        {
            Console.WriteLine($"[gpu] {b / 1048576} MB available to the models (free before loading" +
                $"{(loaded.GpuMemoryBeforeLoad is { } m ? $", of {m.Total / 1048576} MB" : "")}); " +
                $"{options.ModelName} {mainPlan.EstimateModelBytes() / 1048576} MB, codec {gpu.SharedBytes / 1048576} MB (shared), " +
                $"workspace {workspace / 1048576} MB");
        }
        (residency, sharedCodec) = (gpu, codec);
        var main = new ResidentModel(gpu, options.ModelName,
            saving => new BackendEngine(TtsBackend.LoadTorch(saving ? mainPlan with { Precision = "bf16" } : mainPlan, Console.WriteLine, sharedCodec: codec)),
            saving => mainPlan.EstimateModelBytes(saving ? "bf16" : null),
            loaded: switchable.Current);
        // Loaded as configured before the budget was known: on a GPU too small for it so, use the memory-saving form
        // rather than spill into shared system memory (many times slower).
        main.FitToBudget();
        return main;
    }
    return switchable;
}

// Irodori-TTS v5 and v5 MeanFlow, served as further models next to the first and loaded (and downloaded) on their
// first request.
var extraModels = new Dictionary<string, ISpeechEngine>(StringComparer.Ordinal);
var lazyModels = new List<LazyEngine>();
void AddLazyModel(string optionPrefix, string defaultName, string defaultHfCheckpoint)
{
    if (opts.ContainsKey($"no-{optionPrefix}")) return;
    string name = Args.Str(opts, $"{optionPrefix}-model-name") ?? defaultName;
    string? Option(string key) => key switch
    {
        "checkpoint" => Args.Str(opts, $"{optionPrefix}-checkpoint"),
        "hf-checkpoint" => Args.Str(opts, $"{optionPrefix}-checkpoint") is null ? Args.Str(opts, $"{optionPrefix}-hf-checkpoint") ?? defaultHfCheckpoint : null,
        "model-precision" => Args.Str(opts, $"{optionPrefix}-model-precision") ?? Args.EngineOption(opts, key, Environment.GetEnvironmentVariable),
        _ => Args.EngineOption(opts, key, Environment.GetEnvironmentVariable),
    };
    var lazy = new LazyEngine(() =>
    {
        // After the main model: it decides whether the models share the codec and the GPU (residency, sharedCodec).
        try
        {
            mainTask.Wait();
        }
        catch (AggregateException)
        {
        }
        Console.WriteLine($"[{optionPrefix}] loading model '{name}' on first use");
        // Downloaded first, while the main model keeps serving; then loaded where it fits (GpuResidency).
        var plan = TtsBackend.ResolveTorchAsync(Option, Console.WriteLine).GetAwaiter().GetResult();
        ISpeechEngine Load(bool memorySaving)
        {
            var loaded = TtsBackend.LoadTorch(memorySaving ? plan with { Precision = "bf16" } : plan, Console.WriteLine, sharedCodec: sharedCodec);
            if (!loaded.IsV5) Console.WriteLine($"[{optionPrefix}] warning: {loaded.Description} is not a v5 checkpoint");
            return new BackendEngine(loaded);
        }
        if (residency is null) return Load(false);
        var resident = new ResidentModel(residency, name, Load, saving => plan.EstimateModelBytes(saving ? "bf16" : null));
        try
        {
            resident.EnsureLoaded();
        }
        catch
        {
            resident.Dispose();
            throw;
        }
        return resident;
    }, name);
    extraModels[name] = lazy;
    lazyModels.Add(lazy);
    Console.WriteLine($"[server] model '{name}' available (loaded on first request)");
}
AddLazyModel("v5", "irodori-tts-v5", "Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only");
// MeanFlow distillation of v5-Small: 4 steps without guidance (one model evaluation per step instead of about
// 120), so far faster, slightly below v5 in reading accuracy and voice similarity, and no voice captions.
AddLazyModel("v5-mf", "irodori-tts-v5-mf", "Aratako/Irodori-TTS-v5-Small-MF");

ISpeechEngine served = mainTask.IsCompletedSuccessfully ? mainTask.Result : new PendingEngine(mainTask, options.ModelName);
using var stopping = CancellationTokenSource.CreateLinkedTokenSource(parentExited.Token);
try
{
    var app = ServerApp.Build(new ServerOptions
    {
        Host = options.Host, Port = options.Port, ModelName = options.ModelName, ApiKey = options.ApiKey,
        AllowedHosts = options.AllowedHosts,
        DefaultVoice = options.DefaultVoice, AllowNoRef = options.AllowNoRef, VoicesDir = options.VoicesDir,
        ChunkingEnabled = options.ChunkingEnabled, ChunkMinChars = options.ChunkMinChars,
        FirstSentenceChunkMinChars = options.FirstSentenceChunkMinChars,
        Defaults = SpeechOptions.DefaultsFromEnvironment(),
        ModelStatus = () => backend?.OnnxAuto is null ? null : onnxStatus.Value?.ToJson(),
        ExtraModels = extraModels,
        Voicevox = voicevox ? new IrodoriTts.Server.Voicevox.VoicevoxOptions
        {
            EngineVersion = EngineVersion(),
            SupportedDevices = SupportedDevices,
            Settings = voicevoxSettings!,
            UserDict = voicevoxUserDict!,
            Kanalizer = voicevoxKanalizer,
            Phonemes = voicevoxPhonemes,
            Readings = voicevoxReadings ?? new(null),
            Teachers = voicevoxTeachers,
            UseGpu = opts.ContainsKey("use_gpu"),
            HasDiscreteWebGpu = () => discreteWebGpuOnce.Value,
            StartupNotes = voicevoxNotes,
        } : null,
    }, served);
    app.Lifetime.ApplicationStopping.Register(stopping.Cancel);
    app.Lifetime.ApplicationStopping.Register(() => voicevoxReadings?.Save());
    Console.WriteLine($"[server] Irodori-TTS C# server listening on http://{options.Host}:{options.Port} (model='{options.ModelName}', voices='{Path.GetFullPath(options.VoicesDir)}')");
    if (voicevox) Console.WriteLine($"[voicevox] VOICEVOX ENGINE compatible API on; the model loads in the background ({(opts.ContainsKey("use_gpu") ? "GPU" : "CPU")} mode)");
    bool warm = !opts.ContainsKey("no-warmup");
    var background = Task.Run(async () =>
    {
        ISpeechEngine main;
        try
        {
            main = await mainTask;
        }
        catch (Exception)
        {
            return;  // reported by the loader; every synthesis answers with the error
        }
        // In the background so the port opens at once; a request arriving meanwhile waits for it (synthesis is serialized).
        // GPU only: the CPU has no kernel setup to amortize, and the warm-up would only hold up an early request.
        var warmup = warm && OnGpu(backend!) ? Task.Run(() => Warmup(main)) : Task.CompletedTask;
        // Then encode every voice's reference clips, so no voice is slow on its first request.
        var prepare = warmup.ContinueWith(_ => ServerApp.PrepareVoices(main, options.VoicesDir, options.AllowNoRef, Console.WriteLine, stopping.Token),
            TaskScheduler.Default);
        // On a discrete non-NVIDIA GPU: download (or update) the ONNX model while serving, then switch to it.
        var onnxUpdate = backend!.OnnxAuto is { } plan
            ? Task.Run(() => UpdateOnnxAsync(plan, warmup, warm, stopping.Token))
            : Task.CompletedTask;
        await warmup;
        await prepare;
        await onnxUpdate;
    });
    await app.RunAsync(parentExited.Token);
    stopping.Cancel();
    // A model still loading is left to the end of the process.
    if (mainTask.IsCompleted) await background;
}
finally
{
    foreach (var lazy in lazyModels) lazy.Dispose();
    if (mainTask.IsCompletedSuccessfully)
    {
        if (mainTask.Result is ResidentModel residentMain) residentMain.Dispose();
        else ((BackendEngine)engine!.Current).Dispose();
    }
    sharedCodec?.Dispose();
}
return 0;

static bool PortIsFree(string host, int port)
{
    try
    {
        var address = host.Equals("localhost", StringComparison.OrdinalIgnoreCase)
            ? System.Net.IPAddress.Loopback
            : System.Net.IPAddress.TryParse(host, out var parsed) ? parsed : System.Net.IPAddress.Any;
        var listener = new System.Net.Sockets.TcpListener(address, port) { ExclusiveAddressUse = true };
        listener.Start();
        listener.Stop();
        return true;
    }
    catch (System.Net.Sockets.SocketException)
    {
        return false;
    }
}

// The voices of the VOICEVOX engine: outside the engine's folder, which VOICEVOX replaces when the engine is updated.
// Created on first start with the preset voices shipped in the package.
static string VoicevoxVoicesDir()
{
    string dir = Path.Combine(VoicevoxDataDir(), "voicevox-voices");
    if (!Directory.Exists(dir))
    {
        Directory.CreateDirectory(dir);
        string bundled = Path.Combine(AppContext.BaseDirectory, "voices");
        if (Directory.Exists(bundled))
        {
            foreach (var file in Directory.GetFiles(bundled)) File.Copy(file, Path.Combine(dir, Path.GetFileName(file)), overwrite: false);
        }
    }
    return dir;
}

// Where the VOICEVOX engine keeps its voices and settings: %IRODORI_TTS_CACHE%, else %LOCALAPPDATA%\IrodoriTts.
static string VoicevoxDataDir() =>
    Environment.GetEnvironmentVariable("IRODORI_TTS_CACHE") is { Length: > 0 } cache ? cache
        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "IrodoriTts");

static bool HasDiscreteWebGpu()
{
    try
    {
        return IrodoriTts.Onnx.OnnxInferenceRuntime.HasDiscreteWebGpu();
    }
    catch (Exception)
    {
        return false;
    }
}

static string EngineVersion()
{
    var v = typeof(ServerApp).Assembly.GetName().Version ?? new Version(0, 0, 0);
    return $"{v.Major}.{v.Minor}.{Math.Max(0, v.Build)}";
}

// GET /supported_devices. "dml" (DirectML for VOICEVOX ENGINE) stands for a discrete non-NVIDIA GPU here, which the
// GPU mode runs through ONNX Runtime + WebGPU (D3D12).
static System.Text.Json.Nodes.JsonObject SupportedDevices()
{
    bool discrete = HasDiscreteWebGpu();
    return new() { ["cpu"] = true, ["cuda"] = LibTorchRuntime.HasNvidiaDriver, ["dml"] = discrete && !LibTorchRuntime.HasNvidiaDriver };
}

static bool OnGpu(TtsBackend b) =>
    b.Description.Contains("cuda", StringComparison.OrdinalIgnoreCase) || b.Description.Contains("webgpu", StringComparison.OrdinalIgnoreCase);

static OnnxModelStatus Ready(string dir, string? error = null) =>
    new("ready", Path.GetFileName(Path.GetDirectoryName(dir)) is { Length: > 12 } commit ? commit[..12] : Path.GetFileName(Path.GetDirectoryName(dir)),
        Directory: dir, Error: error);

// Install the manifest's current version (returns at once when it is already there) and, when that is not the
// model in use, load it, warm it up and swap it in; the previous engine is disposed. Any failure keeps the
// current engine.
async Task UpdateOnnxAsync(OnnxAutoPlan plan, Task warmup, bool warm, CancellationToken cancellationToken)
{
    try
    {
        string dir = await OnnxModelStore.InstallAsync(plan.Root, plan.Repo, plan.Revision,
            s => onnxStatus.Value = s, Console.WriteLine, cancellationToken, plan.Files);
        var current = ((BackendEngine)engine!.Current).Backend;
        if (current.OnnxDirectory is string inUse && string.Equals(inUse, Path.GetFullPath(dir), StringComparison.OrdinalIgnoreCase))
        {
            onnxStatus.Value = Ready(dir);
            return;
        }
        onnxStatus.Value = new OnnxModelStatus("loading", Directory: dir);
        await warmup;  // do not load next to a warm-up still running on the old engine
        var next = TtsBackend.LoadOnnx(dir, plan.Device, key => Args.Str(opts, key), key => opts.ContainsKey(key),
            Console.WriteLine, plan);
        var nextEngine = new BackendEngine(next);
        if (warm) Warmup(nextEngine);
        ServerApp.PrepareVoices(nextEngine, options.VoicesDir, options.AllowNoRef, Console.WriteLine, cancellationToken);
        var previous = (BackendEngine)engine!.Swap(nextEngine);
        previous.Backend.Dispose();
        onnxStatus.Value = Ready(dir);
        Console.WriteLine($"[onnx] now synthesizing with {next.Description}");
    }
    catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
    {
    }
    catch (Exception ex)
    {
        var current = ((BackendEngine)engine!.Current).Backend;
        onnxStatus.Value = current.OnnxDirectory is string inUse
            ? Ready(inUse, $"update failed: {ex.Message}")
            : new OnnxModelStatus("failed", Error: ex.Message);
        Console.WriteLine($"[onnx] could not install the ONNX model ({ex.Message}); keeping {current.Description}.");
    }
}

// The first synthesis pays for CUDA / WebGPU kernel setup and for the codec encoder (~1 s on an RTX 4050).
// Run it once at start-up: a no-reference sentence, then one step with (1 s of) that audio as the reference so
// the reference-encoding path is warm too.
static void Warmup(ISpeechEngine backend)
{
    var watch = System.Diagnostics.Stopwatch.StartNew();
    try
    {
        // 10 s, streamed: the decoder then runs the pass sizes requests use (1 s, 2 s, 4 s). WebGPU compiles kernels
        // for the shapes it meets, and the first request otherwise paid ~0.4 s for them.
        var first = backend.Synthesize(new SamplingRequest
        {
            Text = "こんにちは。今日は良い天気ですね。",
            NoRef = true,
            Seed = 0,
            Seconds = 10.0,
            OnAudioChunk = _ => { },
        });
        backend.Synthesize(new SamplingRequest
        {
            Text = "こんにちは。",
            RefAudio = [new IrodoriTts.Audio.AudioData([first.Audio[..Math.Min(first.Audio.Length, first.SampleRate)]], first.SampleRate)],
            NumSteps = 1,
            Seed = 0,
            OnAudioChunk = _ => { },  // no Seconds: the duration predictor's first run took ~0.5 s
        });
        Console.WriteLine($"[warmup] done in {watch.Elapsed.TotalSeconds:F1} s");
    }
    catch (Exception ex)
    {
        Console.WriteLine($"[warmup] skipped: {ex.Message}");
    }
}

/// <summary>Latest <see cref="OnnxModelStatus"/>, written by the download task and read by /health.</summary>
internal sealed class StatusBox
{
    private OnnxModelStatus? _value;
    public OnnxModelStatus? Value { get => Volatile.Read(ref _value); set => Volatile.Write(ref _value, value); }
}

/// <summary>Adapts the shared <see cref="TtsBackend"/> to the server's engine interface.</summary>
internal sealed class BackendEngine(TtsBackend backend) : ISpeechEngine, IDisposable
{
    public TtsBackend Backend => backend;
    public void Dispose() => backend.Dispose();
    public string Description => backend.Description;
    public bool IsMeanFlow => backend.IsMeanFlow;
    public SamplingResult Synthesize(SamplingRequest request) => backend.Synthesize(request);
    public void PrepareReference(SamplingRequest request) => backend.PrepareReference(request);
}

internal static class Args
{
    public const string Usage = """
        Usage: irodori-tts-server [options]

        Server (environment variables of Irodori-TTS-Server are honoured):
          --host <H>                 IRODORI_HOST, default 127.0.0.1
          --port <P>                 IRODORI_PORT, default 8088
          --voices-dir <DIR>         IRODORI_VOICES_DIR, default ./voices (*.wav, *.speaker.safetensors, voices.json)
          --model-name <NAME>        IRODORI_MODEL_NAME, default irodori-tts
          --api-key <KEY>            IRODORI_API_KEY (Bearer token for /v1/*, and with --voicevox its API)
          --allowed-hosts <H,H>      IRODORI_ALLOWED_HOSTS: host names the server answers besides IP addresses, localhost,
                                     --host and this PC's name ("*": any). Others get 403 (DNS rebinding)
          --default-voice <ID>       IRODORI_DEFAULT_VOICE
          --allow-no-ref-voice <B>   IRODORI_ALLOW_NO_REF_VOICE, default true (voice "none")
          --chunking <B>             IRODORI_DEFAULT_CHUNKING_ENABLED, default true: split long input at punctuation
          --chunk-min-chars <N>      IRODORI_DEFAULT_CHUNK_MIN_CHARS, default 80 (non-space characters per piece)
          --first-sentence-chunk-min-chars <N>  IRODORI_DEFAULT_FIRST_SENTENCE_CHUNK_MIN_CHARS (first boundary only)

          --log-file <PATH>          Write the log to a file (for launches without a console)
          --parent-pid <PID>         Exit when that process exits
          --no-warmup                Skip the background warm-up synthesis at start-up on a GPU (the first request is then ~1 s slower)

        VOICEVOX (see for-voicevox/README.md):
          --voicevox                 Also serve the VOICEVOX ENGINE API (/version, /speakers, /audio_query, /synthesis ...):
                                     the port opens at once and the model loads behind it; default port 50121; voices from
                                     %IRODORI_TTS_CACHE%\voicevox-voices or %LOCALAPPDATA%\IrodoriTts\voicevox-voices
          --use_gpu                  With --voicevox: VOICEVOX's GPU mode. Without it the engine stays on the CPU

        Irodori-TTS v5: served as a second model "irodori-tts-v5" (TorchSharp, same device), loaded and downloaded
        only on its first request or on POST /v1/models/irodori-tts-v5/load (status: /health "models"):
          --no-v5                    Do not serve it
          --v5-checkpoint <PATH> | --v5-hf-checkpoint <REPO>   default Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only
          --v5-model-name <NAME>     default irodori-tts-v5
          --v5-model-precision <P>   default: --model-precision
        Irodori-TTS v5 MeanFlow (v5-Small-MF): served the same way as "irodori-tts-v5-mf". 4 steps without guidance,
        so far faster than v5; slightly lower reading accuracy and voice similarity; no voice captions:
          --no-v5-mf  --v5-mf-checkpoint <PATH> | --v5-mf-hf-checkpoint <REPO>   default Aratako/Irodori-TTS-v5-Small-MF
          --v5-mf-model-name <NAME>  default irodori-tts-v5-mf
          --v5-mf-model-precision <P>   default: --model-precision
        On TorchSharp both models share the codec and synthesize one at a time. On a CUDA GPU they are loaded so that
        they fit in its memory: as configured when both fit; else both in bf16; else only the model in use stays on
        the GPU (the other is loaded again by its next request). Decisions: "[gpu]" lines; state: /health "models".
          --gpu-memory-mb <MB>       Memory the models may use (default: what is free before the server loads them)
          --gpu-workspace-mb <MB>    Working memory of one synthesis, default 1536
        Engine (same as the irodori-tts CLI):
          --backend auto|torch|onnx  --onnx-dir <DIR>  --onnx-device webgpu|cpu  --onnx-encoders-on-cpu  --onnx-decoder-fp32  --onnx-dit-float
          --webgpu-power high-performance|low-power
          --checkpoint <PATH> | --hf-checkpoint <REPO>   --codec-weights <PATH> | --codec-repo <REPO>
          --model-device cpu|cuda  --model-precision fp32|tf32|bf16|int8|auto (auto = the default: int8 on the CPU, fp32 on CUDA)  --codec-device <D>  --codec-precision <P>
                                     tf32: TF32 matmuls on CUDA (RF ~25% faster, audio almost the same);
                                     bf16: faster still, but may render the sentence differently
                                     (tf32 / bf16 fall back to fp32 on the CPU);
                                     int8: the CPU only, the DiT's linear layers multiply in int8 (AVX2)
          --no-cuda-download         Do not download the CUDA build of LibTorch on an NVIDIA PC (use the CPU)
          --cuda-runtime-dir <DIR>   Keep / find the CUDA build of LibTorch in DIR. Default: downloaded once,
                                     when an NVIDIA driver is present, to %IRODORI_TTS_CACHE%\runtime or else
                                     %LOCALAPPDATA%\IrodoriTts\runtime (per-user, no admin rights needed).
                                     Without enough free space (~7 GB while installing) the CPU is used

        Downloadable ONNX model (auto backend on a discrete non-NVIDIA GPU such as AMD Radeon / Intel Arc, when no
        --onnx-dir / --checkpoint / --hf-checkpoint / --model-device is given): served at once with TorchSharp CPU,
        while the ONNX model (~4 GB, from Hugging Face) is downloaded and verified; then synthesis switches to it.
        Later starts use it directly and pick up a newer commit of the repository. Progress: /health "onnx_model".
          --no-onnx-download         Do not download or update it (an installed one is still used)
          --onnx-auto                Use it on any PC (also NVIDIA / no discrete GPU; the CPU runs it without a discrete GPU)
          --onnx-repo <REPO>         Hugging Face repository of the model (IRODORI_ONNX_REPO),
                                     default mikasa0231/Irodori-TTS-v4.1-Small-MF-ONNX; only the files that changed are fetched
          --onnx-revision <REV>      Branch, tag or commit (IRODORI_ONNX_REVISION), default main
          --onnx-store <DIR>         Where it is kept, default %IRODORI_TTS_CACHE%\onnx or %LOCALAPPDATA%\IrodoriTts\onnx
        """;

    public static Dictionary<string, List<string>> Parse(string[] argv)
    {
        var result = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        string? current = null;
        foreach (var a in argv)
        {
            if (a.StartsWith("--", StringComparison.Ordinal))
            {
                current = a[2..];
                int eq = current.IndexOf('=');
                if (eq >= 0)
                {
                    result[current[..eq]] = new List<string> { current[(eq + 1)..] };
                    current = null;
                    continue;
                }
                result[current] = new List<string>();
            }
            else if (current is not null)
            {
                result[current].Add(a);
            }
        }
        return result;
    }

    public static string? Str(Dictionary<string, List<string>> o, string key) =>
        o.TryGetValue(key, out var v) && v.Count > 0 ? v[0] : null;

    private static readonly Dictionary<string, string> EngineEnv = new(StringComparer.Ordinal)
    {
        ["checkpoint"] = "IRODORI_CHECKPOINT",
        ["hf-checkpoint"] = "IRODORI_HF_CHECKPOINT",
        ["model-device"] = "IRODORI_MODEL_DEVICE",
        ["model-precision"] = "IRODORI_MODEL_PRECISION",
    };

    /// <summary>Engine option: command line first, else the Irodori-TTS-Server environment variable. "auto" means unset.</summary>
    public static string? EngineOption(Dictionary<string, List<string>> o, string key, Func<string, string?> env)
    {
        string? cli = Str(o, key);
        if (!string.IsNullOrEmpty(cli)) return cli == "auto" ? null : cli;

        // A checkpoint given on the command line suppresses the other source from the environment.
        if (key == "checkpoint" && !string.IsNullOrEmpty(Str(o, "hf-checkpoint"))) return null;
        if (key == "hf-checkpoint" && !string.IsNullOrEmpty(Str(o, "checkpoint"))) return null;

        if (!EngineEnv.TryGetValue(key, out var name)) return null;
        string? ev = env(name);
        return string.IsNullOrEmpty(ev) || ev == "auto" ? null : ev;
    }
}
