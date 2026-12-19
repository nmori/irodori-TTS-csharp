using System.Text.Json;
using System.Text.Json.Nodes;

namespace IrodoriTts.Server.Voicevox;

/// <summary>
/// The engine's own settings for the VOICEVOX mode, changed on its settings page (GET /setting) and kept in
/// voicevox-settings.json next to the voices folder (outside the engine's folder, which VOICEVOX replaces on update).
/// The quality applies to the next synthesis; the rest choose how the engine loads (and what the editor is told it
/// can do), so they apply at its next start.
/// Whether the GPU is used at all is VOICEVOX's engine mode (--use_gpu), not a setting of this file.
/// </summary>
public sealed record VoicevoxSettings
{
    /// <summary>fast / standard / quality: the number of sampling steps (see <see cref="Steps"/>).</summary>
    public string Quality { get; init; } = "standard";

    /// <summary>GPU mode: auto / cuda (NVIDIA, TorchSharp) / webgpu (ONNX Runtime + WebGPU).</summary>
    public string GpuBackend { get; init; } = "auto";

    /// <summary>GPU mode, TorchSharp on CUDA: auto (bf16) / bf16 / fp32 (the precisions TorchSharp runs here).</summary>
    public string GpuPrecision { get; init; } = "auto";

    /// <summary>CPU mode: the v4 model, meanflow (v4.1-Small-MF, 4 steps) or standard (v4.1-Small, 40 steps).</summary>
    public string CpuV4Model { get; init; } = "meanflow";

    /// <summary>
    /// off / on: editing each mora's lengths and pitch in the editor (see <see cref="VoicevoxMoraMode"/>). On, the
    /// sentence is synthesized as soon as it is typed (to read its morae), and the phoneme recognizer (about 120 MB)
    /// is fetched once.
    /// </summary>
    public string MoraEditing { get; init; } = "off";

    public bool MoraEditingOn => MoraEditing == "on";

    /// <summary>
    /// off / on: singing in the editor's song mode (see <see cref="VoicevoxSong"/>): the lyrics are said by the model
    /// and fitted to the notes. Uses the phoneme recognizer too.
    /// </summary>
    public string Song { get; init; } = "off";

    public bool SongOn => Song == "on";

    /// <summary>
    /// off / on: with song on, also offer the singing teachers of the VOICEVOX ENGINE at <see cref="SongTeacherUrl"/>
    /// as singing styles (the editor's 歌い方): the score's lengths, pitch and volume come from VOICEVOX, the voice
    /// from this engine (see <see cref="VoicevoxTeachers"/>).
    /// </summary>
    public string SongTeacher { get; init; } = "on";

    public bool SongTeacherOn => SongOn && SongTeacher == "on";

    /// <summary>The VOICEVOX ENGINE asked for the singing teachers (on this PC: see <see cref="IsLocalEngineUrl"/>).</summary>
    public string SongTeacherUrl { get; init; } = DefaultSongTeacherUrl;

    public const string DefaultSongTeacherUrl = "http://127.0.0.1:50021";

    /// <summary>
    /// Whether <paramref name="url"/> is an http URL of this PC (127.0.0.1, localhost or [::1], any port, no path):
    /// the engine sends the scores there, so it may not point elsewhere.
    /// </summary>
    public static bool IsLocalEngineUrl(string url) =>
        Uri.TryCreate(url, UriKind.Absolute, out var u) && u.Scheme == Uri.UriSchemeHttp && u.AbsolutePath == "/"
        && string.IsNullOrEmpty(u.Query) && string.IsNullOrEmpty(u.Fragment) && string.IsNullOrEmpty(u.UserInfo)
        && u.Host.ToLowerInvariant() is "127.0.0.1" or "localhost" or "[::1]";

    public static readonly string[] Qualities = ["fast", "standard", "quality"];
    public static readonly string[] GpuBackends = ["auto", "cuda", "webgpu"];
    public static readonly string[] GpuPrecisions = ["auto", "bf16", "fp32"];
    public static readonly string[] CpuV4Models = ["meanflow", "standard"];
    public static readonly string[] OnOff = ["off", "on"];

    /// <summary>
    /// Sampling steps of the quality, for RF and for MeanFlow checkpoints (null: the checkpoint's default, 40 / 4).
    /// </summary>
    public (int? Rf, int? MeanFlow) Steps() => Quality switch
    {
        "fast" => (20, 2),
        "quality" => (64, 8),
        _ => (null, null),
    };

    /// <summary>Whether the settings that apply at start-up differ (the engine has to be restarted for them).</summary>
    public bool NeedsRestartFrom(VoicevoxSettings running) =>
        GpuBackend != running.GpuBackend || GpuPrecision != running.GpuPrecision || CpuV4Model != running.CpuV4Model
        // The editor reads the manifest (whether morae can be edited) when it starts the engine.
        || MoraEditing != running.MoraEditing || Song != running.Song
        // The editor lists the singing styles when it starts the engine.
        || SongTeacher != running.SongTeacher || SongTeacherUrl != running.SongTeacherUrl;

    public JsonObject ToJson() => new()
    {
        ["quality"] = Quality,
        ["gpu_backend"] = GpuBackend,
        ["gpu_precision"] = GpuPrecision,
        ["cpu_v4_model"] = CpuV4Model,
        ["mora_editing"] = MoraEditing,
        ["song"] = Song,
        ["song_teacher"] = SongTeacher,
        ["song_teacher_url"] = SongTeacherUrl,
    };

    /// <summary>
    /// Read settings from JSON. Keys left out keep the value of <paramref name="baseline"/>; an unknown value is an
    /// error (<see cref="ArgumentException"/>, its message names the key).
    /// </summary>
    public static VoicevoxSettings FromJson(JsonObject json, VoicevoxSettings? baseline = null)
    {
        baseline ??= new VoicevoxSettings();
        static string Pick(JsonObject json, string key, string current, string[] allowed)
        {
            if (!json.TryGetPropertyValue(key, out var node) || node is null) return current;
            string? value = node is JsonValue v && v.TryGetValue<string>(out var s) ? s.Trim().ToLowerInvariant() : null;
            if (value is null || !allowed.Contains(value)) throw new ArgumentException($"{key} は {string.Join(" / ", allowed)} のどれかにしてください。");
            return value;
        }
        return new VoicevoxSettings
        {
            Quality = Pick(json, "quality", baseline.Quality, Qualities),
            GpuBackend = Pick(json, "gpu_backend", baseline.GpuBackend, GpuBackends),
            GpuPrecision = Pick(json, "gpu_precision", baseline.GpuPrecision, GpuPrecisions),
            CpuV4Model = Pick(json, "cpu_v4_model", baseline.CpuV4Model, CpuV4Models),
            MoraEditing = Pick(json, "mora_editing", baseline.MoraEditing, OnOff),
            Song = Pick(json, "song", baseline.Song, OnOff),
            SongTeacher = Pick(json, "song_teacher", baseline.SongTeacher, OnOff),
            SongTeacherUrl = PickUrl(json, "song_teacher_url", baseline.SongTeacherUrl),
        };
        static string PickUrl(JsonObject json, string key, string current)
        {
            if (!json.TryGetPropertyValue(key, out var node) || node is null) return current;
            string? value = node is JsonValue v && v.TryGetValue<string>(out var s) ? s.Trim().TrimEnd('/') : null;
            if (value is "") return DefaultSongTeacherUrl;
            if (value is null || !IsLocalEngineUrl(value)) throw new ArgumentException($"{key} は、この PC の http の URL（http://127.0.0.1:50021 など）にしてください。");
            return value;
        }
    }
}

/// <summary>
/// The settings file: read at start-up (a missing or unreadable file gives the defaults), and written whole when the
/// settings page saves. <see cref="Current"/> is what the next synthesis uses; <see cref="Running"/> what the engine
/// was started with.
/// </summary>
public sealed class VoicevoxSettingsStore
{
    private readonly object _gate = new();
    private VoicevoxSettings _current;

    /// <summary>The settings file (null: kept in memory only, as in tests).</summary>
    public string? FilePath { get; }

    /// <summary>The settings the engine was started with (the start-up settings in effect).</summary>
    public VoicevoxSettings Running { get; }

    /// <summary>A problem reading the file at start-up (null: none), shown on the settings page.</summary>
    public string? LoadError { get; }

    public VoicevoxSettingsStore(string? filePath, VoicevoxSettings? initial = null)
    {
        FilePath = filePath;
        var settings = initial;
        if (settings is null && filePath is not null && File.Exists(filePath))
        {
            try
            {
                settings = JsonNode.Parse(File.ReadAllText(filePath)) is JsonObject json ? VoicevoxSettings.FromJson(json) : null;
                if (settings is null) LoadError = $"{filePath} が JSON のオブジェクトではありません。既定の設定で起動しました。";
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or ArgumentException)
            {
                LoadError = $"{filePath} を読めませんでした（{ex.Message}）。既定の設定で起動しました。";
            }
        }
        _current = settings ?? new VoicevoxSettings();
        Running = _current;
    }

    public VoicevoxSettings Current
    {
        get
        {
            lock (_gate) return _current;
        }
    }

    /// <summary>
    /// Change the settings: <paramref name="change"/> makes the new settings from the current ones, which are saved and
    /// then applied, all under one lock (two pages saving at once each keep the other's change). The file is replaced
    /// whole (written next to it, then moved); when that fails nothing changes. Returns the new settings.
    /// </summary>
    public VoicevoxSettings Update(Func<VoicevoxSettings, VoicevoxSettings> change)
    {
        lock (_gate)
        {
            var settings = change(_current);
            if (FilePath is not null)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(FilePath))!);
                string temp = FilePath + ".tmp";
                File.WriteAllText(temp, settings.ToJson().ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
                File.Move(temp, FilePath, overwrite: true);
            }
            _current = settings;
            return settings;
        }
    }
}

/// <summary>
/// Turns the start-up settings into server options before the model loads. Options given on the command line or
/// through the environment win: a setting only fills in what was left to the automatic choice.
/// </summary>
internal static class VoicevoxStartup
{
    public const string StandardV4 = "Aratako/Irodori-TTS-v4.1-Small";

    /// <summary>
    /// Apply <paramref name="s"/> to <paramref name="opts"/> for VOICEVOX's CPU mode (<paramref name="useGpu"/> false)
    /// or GPU mode. Returns notes on settings that could not be followed (logged, and shown on the settings page).
    /// </summary>
    public static List<string> Apply(Dictionary<string, List<string>> opts, VoicevoxSettings s, bool useGpu,
        bool hasNvidia, bool hasDiscreteWebGpu, Func<string, string?> env)
    {
        var notes = new List<string>();
        bool modelByHand = Args.EngineOption(opts, "checkpoint", env) is not null || Args.EngineOption(opts, "hf-checkpoint", env) is not null
            || Args.Str(opts, "backend") is not null || Args.Str(opts, "onnx-dir") is not null;
        if (!useGpu)
        {
            if (s.CpuV4Model == "standard")
            {
                if (modelByHand) notes.Add("CPU モードの v4 のモデルは、起動オプションで指定されているため、設定を使いませんでした。");
                else opts["hf-checkpoint"] = [StandardV4];
            }
            return notes;
        }

        bool deviceByHand = modelByHand || Args.EngineOption(opts, "model-device", env) is not null || Args.Str(opts, "onnx-device") is not null;
        switch (s.GpuBackend)
        {
            case "cuda" when deviceByHand:
            case "webgpu" when deviceByHand:
                notes.Add("GPU の種類は、起動オプションで指定されているため、設定を使いませんでした。");
                break;
            case "cuda" when hasNvidia:
                opts["model-device"] = ["cuda"];
                break;
            case "cuda":
                notes.Add("NVIDIA の GPU が見つからないため、GPU の種類は自動で選びました。");
                break;
            case "webgpu" when hasDiscreteWebGpu:
                // The downloadable ONNX model on WebGPU, also on an NVIDIA PC (where the automatic choice is CUDA);
                // no CUDA build of LibTorch is fetched for it.
                opts["onnx-auto"] = [];
                opts["onnx-device"] = ["webgpu"];
                opts["no-cuda-download"] = [];
                break;
            case "webgpu":
                notes.Add("WebGPU で使える単体 GPU が見つからないため、GPU の種類は自動で選びました。");
                break;
        }
        // Only for TorchSharp on CUDA: with no NVIDIA GPU, or with WebGPU (ONNX), the model is not on CUDA and keeps
        // its own precision. A WebGPU setting that fell back to the automatic choice (no discrete GPU for it) is on
        // CUDA too.
        bool onCuda = hasNvidia && !deviceByHand && !opts.ContainsKey("onnx-device");
        if (Args.EngineOption(opts, "model-precision", env) is not null)
        {
            if (s.GpuPrecision != "auto") notes.Add("計算の精度は、起動オプションで指定されているため、設定を使いませんでした。");
        }
        // auto too: given nothing, the server runs fp32 on CUDA; "auto" is bf16 there (and the CPU's default if the
        // model ends up on the CPU after all), as the settings page says.
        else if (onCuda) opts["model-precision"] = [s.GpuPrecision];
        return notes;
    }
}
