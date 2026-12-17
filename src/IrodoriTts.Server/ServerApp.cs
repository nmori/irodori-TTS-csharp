using System.Diagnostics;
using System.Globalization;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using IrodoriTts.Audio;
using IrodoriTts.Sampling;

namespace IrodoriTts.Server;

/// <summary>The synthesis engine behind the server (the real backend, or a fake in tests).</summary>
public interface ISpeechEngine
{
    string Description { get; }
    bool IsMeanFlow { get; }
    SamplingResult Synthesize(SamplingRequest request);

    /// <summary>Encode the request's reference clips ahead of time (see <c>InferenceRuntime.PrepareReference</c>).</summary>
    void PrepareReference(SamplingRequest request) { }
}

public sealed class ServerOptions
{
    public string Host { get; init; } = "127.0.0.1";
    public int Port { get; init; } = 8088;
    public string ModelName { get; init; } = "irodori-tts";
    public string? ApiKey { get; init; }

    /// <summary>
    /// Host names (the request's Host header) the server answers besides IP addresses, localhost, <see cref="Host"/>
    /// and this PC's name; "*" answers any. Guards against DNS rebinding: a page whose own name was made to point at
    /// this PC would otherwise be the server's "own" origin.
    /// </summary>
    public IReadOnlyList<string> AllowedHosts { get; init; } = [];
    public string? DefaultVoice { get; init; }
    public bool AllowNoRef { get; init; } = true;
    public string VoicesDir { get; init; } = "voices";
    public Action<string> Log { get; init; } = Console.WriteLine;
    /// <summary>State of the downloadable ONNX model, shown as <c>onnx_model</c> in /health (null: not used on this PC).</summary>
    public Func<JsonObject?>? ModelStatus { get; init; }
    /// <summary>Split long input into pieces (IRODORI_DEFAULT_CHUNKING_ENABLED; a request can override it).</summary>
    public bool ChunkingEnabled { get; init; } = true;
    /// <summary>Non-space characters a piece needs before it may end at a punctuation mark (IRODORI_DEFAULT_CHUNK_MIN_CHARS).</summary>
    public int ChunkMinChars { get; init; } = 80;
    /// <summary>The same for the first boundary only (IRODORI_DEFAULT_FIRST_SENTENCE_CHUNK_MIN_CHARS; null: ChunkMinChars).</summary>
    public int? FirstSentenceChunkMinChars { get; init; }
    /// <summary>
    /// Server defaults of sampling options (<c>IRODORI_DEFAULT_*</c>, see <see cref="SpeechOptions.DefaultsFromEnvironment"/>),
    /// used when a request gives neither <c>irodori.X</c> nor <c>X</c>.
    /// </summary>
    public JsonObject? Defaults { get; init; }
    /// <summary>
    /// Further models served next to <see cref="ModelName"/>, by model id (e.g. <c>irodori-tts-v5</c>). A request
    /// picks one with its <c>model</c> field.
    /// </summary>
    public IReadOnlyDictionary<string, ISpeechEngine> ExtraModels { get; init; } = new Dictionary<string, ISpeechEngine>();
    /// <summary>Serve the VOICEVOX ENGINE compatible API as well (<c>--voicevox</c>; null: off).</summary>
    public Voicevox.VoicevoxOptions? Voicevox { get; init; }
}

/// <summary>
/// The main engine while it is still loading: the server answers (e.g. VOICEVOX's start-up check) at once, and a
/// synthesis waits for the load. A load failure is thrown to each synthesis.
/// </summary>
public sealed class PendingEngine(Task<ISpeechEngine> loading, string name) : ISpeechEngine
{
    public Task<ISpeechEngine> Loading => loading;
    public bool IsReady => loading.IsCompletedSuccessfully;

    /// <summary>"loading", "loaded" or "failed".</summary>
    public string Status => loading.IsCompletedSuccessfully ? "loaded" : loading.IsCompleted ? "failed" : "loading";

    public string? Error => loading.IsFaulted ? loading.Exception?.GetBaseException().Message : null;
    public string Description => IsReady ? loading.Result.Description : $"{name} ({Status})";
    public bool IsMeanFlow => IsReady && loading.Result.IsMeanFlow;
    public SamplingResult Synthesize(SamplingRequest request) => loading.GetAwaiter().GetResult().Synthesize(request);

    public void PrepareReference(SamplingRequest request)
    {
        if (IsReady) loading.Result.PrepareReference(request);
    }
}

/// <summary>
/// An engine that is loaded on demand (e.g. a second model, downloaded only when someone asks for it): on the
/// first synthesis, or ahead of it with <see cref="StartLoading"/>. A load failure is reported (to the waiting
/// requests and in <see cref="Status"/>) and retried by the next request or <see cref="StartLoading"/>.
/// </summary>
public sealed class LazyEngine(Func<ISpeechEngine> load, string name) : ISpeechEngine, IDisposable
{
    private readonly object _gate = new();
    private ISpeechEngine? _engine;
    private Task<ISpeechEngine>? _loading;
    private string? _error;

    /// <summary>The engine once loaded (null before).</summary>
    public ISpeechEngine? Loaded => Volatile.Read(ref _engine);

    /// <summary>"not_loaded", "loading", "loaded" or "failed".</summary>
    public string Status
    {
        get
        {
            lock (_gate)
            {
                return _engine is not null ? "loaded" : _loading is not null ? "loading" : _error is not null ? "failed" : "not_loaded";
            }
        }
    }

    /// <summary>Why the last load failed (null otherwise).</summary>
    public string? Error
    {
        get { lock (_gate) return _engine is null && _loading is null ? _error : null; }
    }

    public string Description => Loaded?.Description ?? $"{name} (not loaded yet)";
    public bool IsMeanFlow => Loaded?.IsMeanFlow ?? false;

    /// <summary>Start loading in the background unless it is loaded or loading; the task ends when it is ready.</summary>
    public Task<ISpeechEngine> StartLoading()
    {
        lock (_gate)
        {
            if (_engine is not null) return Task.FromResult(_engine);
            if (_loading is not null) return _loading;
            _error = null;
            var task = Task.Run(load);
            _loading = task;
            task.ContinueWith(t =>
            {
                lock (_gate)
                {
                    if (t.IsCompletedSuccessfully) Volatile.Write(ref _engine, t.Result);
                    else _error = t.Exception?.GetBaseException().Message ?? "load cancelled";
                    _loading = null;
                }
            }, TaskScheduler.Default);
            return task;
        }
    }

    public SamplingResult Synthesize(SamplingRequest request)
    {
        var engine = Loaded ?? StartLoading().GetAwaiter().GetResult();
        return engine.Synthesize(request);
    }

    public void PrepareReference(SamplingRequest request) => Loaded?.PrepareReference(request);

    public void Dispose() => (Loaded as IDisposable)?.Dispose();
}

/// <summary>
/// An engine that can be replaced while the server runs (e.g. TorchSharp CPU → a freshly downloaded ONNX model).
/// A swap waits for syntheses in progress; requests arriving meanwhile wait and then use the new engine.
/// </summary>
public sealed class SwitchableEngine(ISpeechEngine initial) : ISpeechEngine
{
    private readonly ReaderWriterLockSlim _lock = new();
    private ISpeechEngine _current = initial;

    public ISpeechEngine Current => Volatile.Read(ref _current);
    public string Description => Current.Description;
    public bool IsMeanFlow => Current.IsMeanFlow;

    public SamplingResult Synthesize(SamplingRequest request)
    {
        _lock.EnterReadLock();
        try
        {
            return _current.Synthesize(request);
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    public void PrepareReference(SamplingRequest request)
    {
        _lock.EnterReadLock();
        try
        {
            _current.PrepareReference(request);
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    /// <summary>Use <paramref name="next"/> from now on and return the previous engine (no synthesis is using it any more).</summary>
    public ISpeechEngine Swap(ISpeechEngine next)
    {
        _lock.EnterWriteLock();
        try
        {
            var previous = _current;
            Volatile.Write(ref _current, next);
            return previous;
        }
        finally
        {
            _lock.ExitWriteLock();
        }
    }
}

/// <summary>
/// OpenAI-compatible HTTP API, compatible with Irodori-TTS-Server
/// (https://github.com/Aratako/Irodori-TTS-Server): /health, /v1/models, /v1/audio/speech, /v1/audio/voices.
/// </summary>
public static class ServerApp
{
    private static readonly Lazy<string> StudioHtml = new(() =>
    {
        using var stream = typeof(ServerApp).Assembly.GetManifestResourceStream("Studio.html")
            ?? throw new InvalidOperationException("Studio.html is not embedded.");
        using var reader = new StreamReader(stream);
        return reader.ReadToEnd();
    });

    /// <summary>
    /// Encode the reference clips of every voice in <paramref name="voicesDir"/> (one voice at a time, so a request
    /// waits for at most one clip), so no voice pays for it on its first request. With the on-disk reference cache
    /// this is nearly free after the first run.
    /// </summary>
    public static void PrepareVoices(ISpeechEngine engine, string voicesDir, bool allowNoRef, Action<string> log, CancellationToken cancellationToken = default)
    {
        var watch = Stopwatch.StartNew();
        int count = 0;
        foreach (var voice in new VoiceStore(voicesDir, allowNoRef).List(out _))
        {
            if (cancellationToken.IsCancellationRequested) return;
            if (PrepareVoice(engine, voice, log)) count++;
        }
        if (count > 0) log($"[voices] prepared {count} voice(s) in {watch.Elapsed.TotalSeconds:F1} s");
    }

    private static bool PrepareVoice(ISpeechEngine engine, VoiceSpec voice, Action<string> log)
    {
        if (voice.NoRef || voice.RefWavs.Count == 0) return false;
        try
        {
            // The same request fields as /v1/audio/speech uses for this voice, so the cache key matches.
            engine.PrepareReference(new SamplingRequest { Text = "-", RefWavs = voice.RefWavs.ToList() });
            return true;
        }
        catch (Exception ex)
        {
            log($"[voices] could not prepare '{voice.Id}': {ex.Message}");
            return false;
        }
    }

    /// <summary>
    /// The pieces to synthesize (Irodori-TTS-Server's options: <c>chunking_enabled</c> / <c>chunking</c>,
    /// <c>chunk_min_chars</c>, <c>first_sentence_chunk_min_chars</c>, under <c>irodori</c> or at the top level).
    /// A fixed <c>seconds</c> applies to the whole request, so it is never split.
    /// </summary>
    private static List<string> SpeechPieces(ServerOptions o, JsonObject body, JsonObject irodori, SamplingRequest req, string input)
    {
        JsonNode? Opt(params string[] names) => names.Select(n => irodori[n] ?? body[n]).FirstOrDefault(v => v is not null);
        bool enabled = Opt("chunking_enabled", "chunking")?.GetValue<bool>() ?? o.ChunkingEnabled;
        if (!enabled || req.Seconds is not null) return [input];
        int minChars = Opt("chunk_min_chars")?.GetValue<int>() ?? o.ChunkMinChars;
        if (minChars <= 0) throw new ArgumentException("chunk_min_chars must be greater than 0.");
        int? firstMin = Opt("first_sentence_chunk_min_chars")?.GetValue<int>() ?? o.FirstSentenceChunkMinChars;
        if (firstMin is <= 0) throw new ArgumentException("first_sentence_chunk_min_chars must be greater than 0.");
        return SpeechChunker.Split(input, minChars, firstMin);
    }

    /// <summary>Longest accepted <c>input</c> (Irodori-TTS-Server: <c>max_length=4096</c>).</summary>
    public const int MaxInputChars = 4096;

    /// <summary>
    /// Whether the server answers a request addressed to <paramref name="host"/>: an IP address, localhost, the name it
    /// listens on, this PC's name, or one of <see cref="ServerOptions.AllowedHosts"/>. Any other name can only come from
    /// a name that someone made point at this PC (DNS rebinding), so a web page of that name cannot pass as the server's.
    /// </summary>
    internal static bool IsAllowedHost(HostString host, ServerOptions o)
    {
        if (!host.HasValue) return true;   // HTTP/1.0 without Host: not a browser
        string name = host.Host.Trim('[', ']').TrimEnd('.');
        if (System.Net.IPAddress.TryParse(name, out _)) return true;
        bool Is(string other) => string.Equals(name, other, StringComparison.OrdinalIgnoreCase);
        return Is("localhost") || name.EndsWith(".localhost", StringComparison.OrdinalIgnoreCase)
            || Is(o.Host) || Is(Environment.MachineName) || Is(Environment.MachineName + ".local")
            || o.AllowedHosts.Any(h => h == "*" || Is(h));
    }

    /// <summary>
    /// Whether <paramref name="origin"/> is the origin of the server itself as the request addressed it (the Host was
    /// checked by <see cref="IsAllowedHost"/> first).
    /// </summary>
    internal static bool IsSameOrigin(HttpRequest request, string origin) =>
        string.Equals(origin, $"{request.Scheme}://{request.Host.Value}", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// The model under <see cref="GpuResidency"/> behind <paramref name="engine"/> (a loaded on-demand model, the main
    /// model once it has loaded, or the engine itself), or null when there is none (yet).
    /// </summary>
    internal static ResidentModel? ResidentOf(ISpeechEngine engine) => engine switch
    {
        LazyEngine lazy => lazy.Loaded as ResidentModel,
        PendingEngine { IsReady: true } pending => pending.Loading.Result as ResidentModel,
        _ => engine as ResidentModel,
    };

    /// <summary>
    /// Whether <paramref name="engine"/> can synthesize without loading first: loaded, and when under
    /// <see cref="GpuResidency"/> on the GPU now.
    /// </summary>
    internal static bool IsReady(ISpeechEngine engine) => engine switch
    {
        LazyEngine lazy => lazy.Loaded is { } loaded && IsReady(loaded),
        PendingEngine pending => pending.IsReady && IsReady(pending.Loading.Result),
        ResidentModel resident => resident.IsLoaded,
        _ => true,
    };

    /// <summary>
    /// Load <paramref name="engine"/> ready for a synthesis: an on-demand model (downloaded first on its first use), the
    /// main model still loading, or a model taken off the GPU to make room for another.
    /// </summary>
    internal static async Task LoadAsync(ISpeechEngine engine)
    {
        var loaded = engine switch
        {
            LazyEngine lazy => await lazy.StartLoading(),
            PendingEngine pending => await pending.Loading,
            _ => engine,
        };
        if (loaded is ResidentModel { IsLoaded: false } resident) await Task.Run(resident.EnsureLoaded);
    }

    public static WebApplication Build(ServerOptions o, ISpeechEngine engine)
    {
        var voices = new VoiceStore(o.VoicesDir, o.AllowNoRef);
        var builder = WebApplication.CreateSlimBuilder();
        builder.WebHost.UseUrls($"http://{o.Host}:{o.Port}");
        builder.Logging.SetMinimumLevel(LogLevel.Warning);
        var app = builder.Build();

        IResult Error(int status, string message, string type = "invalid_request_error", string? param = null) =>
            Results.Json(new JsonObject
            {
                ["error"] = new JsonObject { ["message"] = message, ["type"] = type, ["param"] = param, ["code"] = null },
            }, statusCode: status);

        // Anything not handled below becomes an OpenAI-style JSON error, as in Irodori-TTS-Server.
        app.Use(async (ctx, next) =>
        {
            try
            {
                await next(ctx);
            }
            catch (Exception ex) when (!ctx.Response.HasStarted && !ctx.RequestAborted.IsCancellationRequested)
            {
                o.Log($"[server] unhandled error: {ex}");
                await Error(500, ex.Message, "server_error").ExecuteAsync(ctx);
            }
        });

        // Only names of this server (see IsAllowedHost): checked before the origin, which is compared with the Host.
        app.Use(async (ctx, next) =>
        {
            if (!IsAllowedHost(ctx.Request.Host, o))
            {
                await Error(403, $"Host '{ctx.Request.Host}' is not allowed (add it with --allowed-hosts).", "permission_error").ExecuteAsync(ctx);
                return;
            }
            await next(ctx);
        });

        // A web page on another site may not use this server through the visitor's browser. Browsers send Origin with
        // every cross-origin request, also with the "simple" ones they send without asking first (a form, or a fetch
        // with text/plain), which would still run a synthesis or a model download even though the page cannot read
        // the answer. Allowed: the server's own pages (the studio), and with --voicevox the editor and pages on this PC.
        // Programs other than browsers send no Origin and are not affected.
        app.Use(async (ctx, next) =>
        {
            string origin = ctx.Request.Headers.Origin.ToString();
            if (origin.Length > 0 && !IsSameOrigin(ctx.Request, origin) && !(o.Voicevox is not null && Voicevox.VoicevoxApi.IsAllowedOrigin(origin)))
            {
                await Error(403, $"Requests from origin '{origin}' are not allowed.", "permission_error").ExecuteAsync(ctx);
                return;
            }
            await next(ctx);
        });

        // Before the API key check: a browser asks first (CORS preflight) without the key.
        if (o.Voicevox is not null) Voicevox.VoicevoxApi.UseCors(app);

        // Bearer auth when an API key is configured: /v1/*, and with --voicevox the VOICEVOX ENGINE API too (everything
        // but the studio page, the settings page and /health; the pages' own calls need the key).
        app.Use(async (ctx, next) =>
        {
            var path = ctx.Request.Path;
            bool needsKey = path.StartsWithSegments("/v1")
                || (o.Voicevox is not null && path != "/" && path != "/setting" && !path.StartsWithSegments("/health"));
            if (o.ApiKey is not null && needsKey)
            {
                var auth = ctx.Request.Headers.Authorization.ToString();
                if (auth != $"Bearer {o.ApiKey}")
                {
                    await Error(401, "Invalid or missing API key.", "authentication_error").ExecuteAsync(ctx);
                    return;
                }
            }
            await next(ctx);
        });

        // Character studio: generate no-reference voices, listen, and save the ones to keep as voices.
        app.MapGet("/", () => Results.Content(StudioHtml.Value, "text/html; charset=utf-8"));

        IEnumerable<(string Id, ISpeechEngine Engine)> AllModels() =>
            new[] { (o.ModelName, engine) }.Concat(o.ExtraModels.Select(kv => (kv.Key, kv.Value)));

        static JsonObject ModelJson(string id, ISpeechEngine e)
        {
            var json = new JsonObject
            {
                ["id"] = id,
                ["backend"] = e.Description,
                ["status"] = e switch { LazyEngine lazy => lazy.Status, PendingEngine pending => pending.Status, _ => "loaded" },
                ["error"] = e switch { LazyEngine lazy => lazy.Error, PendingEngine pending => pending.Error, _ => null },
            };
            // Under GpuResidency: whether the model is on the GPU now (else its next request loads it again) and in
            // its memory-saving form (bf16).
            if (ResidentOf(e) is { } resident)
            {
                json["on_gpu"] = resident.IsLoaded;
                json["memory_saving"] = resident.MemorySaving;
            }
            return json;
        }

        // Load a model ahead of its next request (this server's own): an on-demand model before its first one (the
        // download can take minutes), or one taken off the GPU to make room for another. Answers at once with the
        // model's status; /health tells when it is loaded.
        app.MapPost("/v1/models/{id}/load", (string id) =>
        {
            ISpeechEngine? e = id == o.ModelName ? engine : o.ExtraModels.GetValueOrDefault(id);
            if (e is null) return Error(404, $"Model '{id}' not found.", param: "model");
            if (!IsReady(e))
            {
                _ = LoadAsync(e).ContinueWith(t => o.Log($"[server] loading model '{id}' failed: {t.Exception!.GetBaseException().Message}"),
                    CancellationToken.None, TaskContinuationOptions.OnlyOnFaulted, TaskScheduler.Default);
            }
            return Results.Json(ModelJson(id, e));
        });

        app.MapGet("/health", () => Results.Json(new JsonObject
        {
            ["status"] = "ok",
            ["model"] = o.ModelName,
            ["backend"] = engine.Description,
            ["meanflow"] = engine.IsMeanFlow,
            ["voices_dir"] = Path.GetFullPath(o.VoicesDir),
            ["default_voice"] = o.DefaultVoice,
            ["allow_no_ref_voice"] = o.AllowNoRef,
            ["onnx_model"] = o.ModelStatus?.Invoke(),
            // Every model id a request can name, with its engine (a lazily loaded one says so until first used).
            ["models"] = new JsonArray(AllModels().Select(m => (JsonNode)ModelJson(m.Id, m.Engine)).ToArray()),
            // Irodori-TTS-Server's nested sections (its "model" object is not used: "model" stays the name here).
            ["voices"] = new JsonObject
            {
                ["dir"] = Path.GetFullPath(o.VoicesDir),
                ["dir_exists"] = Directory.Exists(o.VoicesDir),
                ["files"] = Directory.Exists(o.VoicesDir) ? Directory.EnumerateFiles(o.VoicesDir).Count(VoiceStore.IsSupportedFile) : 0,
            },
            ["defaults"] = new JsonObject
            {
                ["response_format"] = o.Defaults?["response_format"]?.DeepClone() ?? "wav",
                ["chunking_enabled"] = o.ChunkingEnabled,
                ["chunk_min_chars"] = o.ChunkMinChars,
                ["first_sentence_chunk_min_chars"] = o.FirstSentenceChunkMinChars,
            },
        }));

        app.MapGet("/v1/models", () => Results.Json(new JsonObject
        {
            ["object"] = "list",
            ["data"] = new JsonArray(AllModels()
                .Select(m => (JsonNode)new JsonObject { ["id"] = m.Id, ["object"] = "model", ["created"] = 0, ["owned_by"] = "irodori-tts" }).ToArray()),
        }));

        JsonObject VoiceJson(VoiceSpec v) => new()
        {
            ["id"] = v.Id,
            ["object"] = "voice",
            ["type"] = v.Type,
            ["files"] = new JsonArray(v.RefWavs.Concat(v.RefLatents).Concat(v.RefEmbed is null ? Array.Empty<string>() : new[] { v.RefEmbed })
                .Select(f => (JsonNode)Path.GetFileName(f)).ToArray()),
            // Irodori-TTS-Server's fields (full paths).
            ["ref_wav"] = v.RefWavs.Count == 1 ? v.RefWavs[0] : null,
            ["ref_wavs"] = v.RefWavs.Count > 1 ? new JsonArray(v.RefWavs.Select(f => (JsonNode)f).ToArray()) : null,
            ["ref_latent"] = v.RefLatents.Count == 1 ? v.RefLatents[0] : null,
            ["ref_latents"] = v.RefLatents.Count > 1 ? new JsonArray(v.RefLatents.Select(f => (JsonNode)f).ToArray()) : null,
            ["ref_embed"] = v.RefEmbed,
            ["no_ref"] = v.NoRef,
        };

        app.MapGet("/v1/audio/voices", () =>
        {
            var list = voices.List(out var warnings);
            foreach (var w in warnings) o.Log($"[voices] {w}");
            return Results.Json(new JsonObject
            {
                ["object"] = "list",
                ["data"] = new JsonArray(list.Select(v => (JsonNode)VoiceJson(v)).ToArray()),
            });
        });

        app.MapGet("/v1/audio/voices/{id}", (string id) =>
            voices.Find(id) is { } v ? Results.Json(VoiceJson(v)) : Error(404, $"Voice '{id}' not found.", param: "voice_id"));

        async Task<IResult> Upload(HttpRequest request, string? fixedId)
        {
            if (!request.HasFormContentType) return Error(400, "Expected multipart/form-data with a 'file' field.");
            var form = await request.ReadFormAsync();
            var file = form.Files["file"];
            if (file is null) return Error(400, "Missing 'file' field.", param: "file");
            string id = fixedId ?? (form["voice_id"].ToString() is { Length: > 0 } v ? v : VoiceStoreStem(file.FileName));
            try
            {
                using var s = file.OpenReadStream();
                voices.Save(id, file.FileName, s);
            }
            catch (ArgumentException ex)
            {
                return Error(400, ex.Message, param: "file");
            }
            if (voices.Find(id) is not { } saved) return Error(500, "Voice was saved but could not be resolved.", "server_error");
            _ = Task.Run(() => PrepareVoice(engine, saved, o.Log));  // ready before its first request
            return Results.Json(VoiceJson(saved));
        }

        static string VoiceStoreStem(string name) =>
            name.EndsWith(".speaker.safetensors", StringComparison.OrdinalIgnoreCase) ? name[..^".speaker.safetensors".Length] : Path.GetFileNameWithoutExtension(name);

        app.MapPost("/v1/audio/voices", (HttpRequest r) => Upload(r, null)).DisableAntiforgery();
        app.MapPut("/v1/audio/voices/{id}", (HttpRequest r, string id) => Upload(r, id)).DisableAntiforgery();
        app.MapDelete("/v1/audio/voices/{id}", (string id) =>
            voices.Delete(id) ? Results.Json(new JsonObject { ["id"] = id, ["object"] = "voice", ["deleted"] = true })
                : Error(404, $"Voice '{id}' not found.", param: "voice_id"));

        app.MapPost("/v1/audio/speech", async (HttpRequest http) =>
        {
            try
            {
                return await Speech(http);
            }
            catch (Exception ex) when (ex is InvalidOperationException or FormatException or System.Text.Json.JsonException)
            {
                // e.g. invalid UTF-8 or a field with the wrong JSON type
                return Error(400, $"Invalid request: {ex.Message}");
            }
        });

        async Task<IResult> Speech(HttpRequest http)
        {
            JsonObject body;
            try
            {
                body = (await JsonNode.ParseAsync(http.Body))?.AsObject() ?? throw new FormatException();
            }
            catch (Exception)
            {
                return Error(400, "Request body must be a JSON object.");
            }

            string? model = body["model"]?.GetValue<string>();
            // Status codes are this server's own (404 for an unknown model / voice; Irodori-TTS-Server answers 400
            // and 422), kept for the clients written against it.
            if (model is null) return Error(400, "'model' is required.", param: "model");
            ISpeechEngine? modelEngine = model.Equals(o.ModelName, StringComparison.Ordinal) ? engine
                : o.ExtraModels.TryGetValue(model, out var extra) ? extra : null;
            if (modelEngine is null)
            {
                return Error(404, $"Model '{model}' not found. Use {string.Join(" or ", AllModels().Select(m => $"'{m.Id}'"))}.", param: "model");
            }
            string? input = body["input"]?.GetValue<string>();
            if (string.IsNullOrWhiteSpace(input)) return Error(400, "'input' is required.", param: "input");
            if (input.Length > MaxInputChars) return Error(400, $"'input' must be at most {MaxInputChars} characters.", param: "input");

            var irodori = body["irodori"] as JsonObject ?? new JsonObject();
            var opts = new SpeechOptions(body, irodori, o.Defaults);
            string format = (body["response_format"] ?? o.Defaults?["response_format"])?.GetValue<string>()?.Trim().ToLowerInvariant() ?? "wav";
            if (!AudioFormats.IsSupported(format))
            {
                return Error(400, $"response_format '{format}' is not supported by the C# server (use {AudioFormats.SupportedList}).", param: "response_format");
            }
            if (AudioFormats.Unavailable(format) is string unavailable) return Error(400, unavailable, param: "response_format");
            string streamFormat = body["stream_format"]?.GetValue<string>()?.ToLowerInvariant() ?? "audio";
            if (streamFormat is not ("audio" or "sse"))
            {
                return Error(400, $"stream_format '{streamFormat}' is not supported (use audio or sse).", param: "stream_format");
            }

            string? voiceId = body["voice"] switch
            {
                JsonValue v => v.GetValue<string>(),
                JsonObject o => o["id"]?.GetValue<string>(),
                _ => null,
            };
            if (string.IsNullOrWhiteSpace(voiceId)) voiceId = o.DefaultVoice;

            double speed = body["speed"]?.GetValue<double>() ?? 1.0;
            if (speed is < 0.25 or > 4.0) return Error(400, "'speed' must be between 0.25 and 4.0.", param: "speed");

            var req = new SamplingRequest { Text = input };
            try
            {
                if (!opts.ApplyRequestReferences(req, o.VoicesDir))
                {
                    if (voiceId is null) return Error(400, "'voice' is required (no default voice is configured).", param: "voice");
                    var voice = voices.Find(voiceId);
                    if (voice is null) return Error(404, $"Voice '{voiceId}' not found.", param: "voice");
                    if (voice.NoRef) req.NoRef = true;
                    else if (voice.RefEmbed is not null) req.RefEmbed = voice.RefEmbed;
                    else if (voice.RefLatents.Count > 0) req.RefLatents = voice.RefLatents.ToList();
                    else req.RefWavs = voice.RefWavs.ToList();
                }
                else
                {
                    voiceId = null;
                }
                opts.ApplySampling(req, speed);
            }
            catch (SpeechOptionException ex)
            {
                return Error(400, ex.Message, param: ex.Param);
            }
            catch (Exception ex) when (ex is FormatException or InvalidOperationException)
            {
                return Error(400, $"Invalid irodori option: {ex.Message}", param: "irodori");
            }

            // Long input is synthesized piece by piece (Irodori-TTS-Server's chunking): the first audio then waits
            // only for the first piece.
            List<string> pieces;
            try
            {
                pieces = SpeechPieces(o, body, irodori, req, input);
            }
            catch (Exception ex) when (ex is FormatException or InvalidOperationException or ArgumentException)
            {
                return Error(400, $"Invalid irodori option: {ex.Message}", param: "irodori");
            }
            // One seed for every piece, so the X-Irodori-Seed header reproduces the whole response.
            if (pieces.Count > 1 && req.Seed is null) req.Seed = Random.Shared.NextInt64(long.MaxValue);
            var response = http.HttpContext.Response;
            var aborted = http.HttpContext.RequestAborted;
            // A client that has gone stops its synthesis (between steps), so the requests behind it do not wait for it.
            req.CancellationToken = aborted;
            var sw = Stopwatch.StartNew();
            SamplingRequest PieceRequest(string text)
            {
                var r = req.Clone();
                r.Text = text;
                return r;
            }

            if (streamFormat == "sse") return await SpeechEvents();

            // The runtime hands out the audio while it decodes (OnAudioChunk): the response starts with the first
            // piece instead of after the whole utterance. Errors before it (bad input, sampling) still become JSON
            // errors; a failure after it can only cut the connection.
            var chunks = Channel.CreateUnbounded<AudioChunk>(new UnboundedChannelOptions { SingleReader = true });
            var work = Task.Run(() =>
            {
                bool progressive = AudioFormats.IsProgressive(format);
                if (pieces.Count == 1)
                {
                    if (progressive) req.OnAudioChunk = c => chunks.Writer.TryWrite(c);
                    return modelEngine.Synthesize(req);
                }
                var results = new List<SamplingResult>();
                long offset = 0;
                foreach (var piece in pieces)
                {
                    var r = PieceRequest(piece);
                    long at = offset;
                    // The length of the whole response is unknown until the last piece (TotalSamples = -1).
                    if (progressive) r.OnAudioChunk = c => chunks.Writer.TryWrite(c with { Offset = at + c.Offset, TotalSamples = -1 });
                    var result = modelEngine.Synthesize(r);
                    results.Add(result);
                    offset += result.Audio.Length;
                }
                var audio = results.SelectMany(x => x.Audio).ToArray();
                return new SamplingResult
                {
                    Audio = audio,
                    Audios = [audio],
                    SampleRate = results[0].SampleRate,
                    StageTimings = results.SelectMany((x, i) => x.StageTimings.Select(t => ($"chunk_{i + 1}:{t.Stage}", t.Seconds))).ToList(),
                    TotalToDecode = results.Sum(x => x.TotalToDecode),
                    UsedSeed = results[0].UsedSeed,
                    Messages = results.SelectMany(x => x.Messages).ToList(),
                };
            });
            _ = work.ContinueWith(t => { _ = t.Exception; chunks.Writer.TryComplete(); }, TaskScheduler.Default);

            if (!await chunks.Reader.WaitToReadAsync(CancellationToken.None))
            {
                // Finished (or failed) without streaming: send it in one piece.
                SamplingResult result;
                try
                {
                    result = await work;
                }
                catch (Exception ex) when (ex is ArgumentException or FileNotFoundException or InvalidDataException or NotSupportedException)
                {
                    return Error(400, ex.Message);
                }
                catch (OperationCanceledException) when (aborted.IsCancellationRequested)
                {
                    o.Log($"[speech] client disconnected after {sw.Elapsed.TotalSeconds:F2}s");
                    return Results.Empty;
                }
                LogSpeech(result.Audio.Length, result.SampleRate, result.UsedSeed, result.Audio);
                SetHeaders(result.UsedSeed, result.SampleRate);
                return Results.Bytes(AudioFormats.Encode(result.Audio, result.SampleRate, format), AudioFormats.ContentType(format));
            }

            chunks.Reader.TryPeek(out var head);
            SetHeaders(head!.Seed, head.SampleRate);
            response.ContentType = format == "pcm" ? "audio/pcm" : "audio/wav";
            if (head.TotalSamples >= 0) response.ContentLength = head.TotalSamples * 2 + (format == "pcm" ? 0 : 44);
            long sent = 0;
            // The start of the audio, kept for the pitch check in the log (SpeechDiagnostics).
            var analysis = new List<float>();
            int analysisLimit = head.SampleRate * SpeechDiagnostics.AnalysisSeconds;
            try
            {
                if (format != "pcm")
                {
                    await response.Body.WriteAsync(head.TotalSamples >= 0
                        ? WavFile.Pcm16Header(head.TotalSamples, 1, head.SampleRate)
                        : WavFile.Pcm16StreamingHeader(1, head.SampleRate), aborted);
                }
                await foreach (var chunk in chunks.Reader.ReadAllAsync(aborted))
                {
                    await response.Body.WriteAsync(WavFile.ToPcm16Bytes(chunk.Samples), aborted);
                    await response.Body.FlushAsync(aborted);
                    sent += chunk.Samples.Length;
                    if (analysis.Count < analysisLimit)
                    {
                        analysis.AddRange(chunk.Samples.AsSpan(0, Math.Min(chunk.Samples.Length, analysisLimit - analysis.Count)));
                    }
                }
                await work;
                LogSpeech(sent, head.SampleRate, head.Seed, analysis.ToArray());
            }
            catch (OperationCanceledException) when (aborted.IsCancellationRequested)
            {
                o.Log($"[speech] client disconnected after {sw.Elapsed.TotalSeconds:F2}s");
            }
            catch (Exception ex)
            {
                o.Log($"[speech] failed while streaming: {ex.Message}");
                http.HttpContext.Abort();
            }
            return Results.Empty;

            // stream_format "sse" (Irodori-TTS-Server): one audio_chunk event per piece carrying a complete audio file,
            // then done; a failure becomes an error event.
            async Task<IResult> SpeechEvents()
            {
                response.ContentType = "text/event-stream";
                response.Headers.CacheControl = "no-cache";
                response.Headers["X-Accel-Buffering"] = "no";
                int completed = 0;
                long samples = 0, seed = 0;
                int sampleRate = 0;
                float[]? firstAudio = null;
                async Task Event(string name, JsonObject data)
                {
                    await response.WriteAsync($"event: {name}\ndata: {data.ToJsonString()}\n\n", aborted);
                    await response.Body.FlushAsync(aborted);
                }
                try
                {
                    for (int i = 0; i < pieces.Count; i++)
                    {
                        var piece = pieces[i];
                        var result = await Task.Run(() => modelEngine.Synthesize(PieceRequest(piece)));
                        (seed, sampleRate) = (result.UsedSeed, result.SampleRate);
                        samples += result.Audio.Length;
                        firstAudio ??= result.Audio;
                        completed++;
                        await Event("audio_chunk", new JsonObject
                        {
                            ["index"] = i,
                            ["text"] = piece,
                            ["format"] = format,
                            ["media_type"] = AudioFormats.ContentType(format),
                            ["audio_base64"] = Convert.ToBase64String(AudioFormats.Encode(result.Audio, result.SampleRate, format)),
                            ["seed"] = result.UsedSeed,
                            ["total_to_decode"] = result.TotalToDecode,
                        });
                    }
                    await Event("done", new JsonObject { ["chunks"] = completed });
                    if (sampleRate > 0) LogSpeech(samples, sampleRate, seed, firstAudio);
                }
                catch (OperationCanceledException) when (aborted.IsCancellationRequested)
                {
                    o.Log($"[speech] client disconnected after {sw.Elapsed.TotalSeconds:F2}s");
                }
                catch (Exception ex)
                {
                    bool bad = ex is ArgumentException or FileNotFoundException or InvalidDataException or NotSupportedException;
                    o.Log($"[speech] failed while streaming events: {ex.Message}");
                    try
                    {
                        await Event("error", new JsonObject
                        {
                            ["error"] = new JsonObject
                            {
                                ["message"] = ex.Message,
                                ["type"] = bad ? "invalid_request_error" : "server_error",
                                ["param"] = null,
                                ["code"] = bad ? "invalid_request" : "stream_error",
                            },
                        });
                    }
                    catch (Exception) when (aborted.IsCancellationRequested)
                    {
                    }
                }
                return Results.Empty;
            }

            void SetHeaders(long seed, int sampleRate)
            {
                response.Headers["X-Irodori-Seed"] = seed.ToString(CultureInfo.InvariantCulture);
                response.Headers["X-Irodori-Sample-Rate"] = sampleRate.ToString(CultureInfo.InvariantCulture);
                response.Headers.ContentDisposition = $"attachment; filename=\"speech.{format}\"";
            }

            void LogSpeech(long samples, int sampleRate, long seed, float[]? audio)
            {
                o.Log($"[speech] voice={voiceId ?? "(ref)"} chars={input.Length} audio={samples / (double)sampleRate:F2}s took={sw.Elapsed.TotalSeconds:F2}s seed={seed}");
                // What was used and what came out, to tell a wrong voice / engine problem from a playback problem
                // (e.g. "the voice is much lower on another PC"). Never fails the request.
                try
                {
                    string refs = req.NoRef ? "none (no reference)"
                        : req.RefEmbed is not null ? $"speaker-embedding {Path.GetFileName(req.RefEmbed)}"
                        : req.RefWavs is { Count: > 0 } ? SpeechDiagnostics.DescribeReferences(req.RefWavs)
                        : "(none)";
                    o.Log($"[diag] model={model} backend={modelEngine.Description} meanflow={modelEngine.IsMeanFlow} ref={refs} " +
                          $"steps={req.NumSteps?.ToString(CultureInfo.InvariantCulture) ?? "default"} speed={speed.ToString(CultureInfo.InvariantCulture)} " +
                          $"cfg={req.CfgScale?.ToString(CultureInfo.InvariantCulture) ?? $"{req.CfgScaleText.ToString(CultureInfo.InvariantCulture)}/{req.CfgScaleSpeaker.ToString(CultureInfo.InvariantCulture)}/{req.CfgScaleCaption.ToString(CultureInfo.InvariantCulture)}"}" +
                          $"{(req.Caption is null ? "" : $" caption=\"{req.Caption}\"")} pieces={pieces.Count}");
                    if (audio is { Length: > 0 })
                    {
                        o.Log($"[diag] {SpeechDiagnostics.DescribeOutput(audio, sampleRate, req.NoRef || req.RefEmbed is not null ? null : req.RefWavs?.ToList())}");
                    }
                }
                catch (Exception ex)
                {
                    o.Log($"[diag] skipped: {ex.Message}");
                }
            }
        }

        if (o.Voicevox is { } vv) Voicevox.VoicevoxApi.Map(app, o, vv, voices, () => AllModels().ToList());

        app.MapFallback(() => Error(404, "Not found."));
        return app;
    }
}
