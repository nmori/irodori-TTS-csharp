using System.Globalization;
using System.IO.Compression;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using IrodoriTts.Audio;

namespace IrodoriTts.Server.Voicevox;

/// <summary>Settings of the VOICEVOX-compatible API (<c>--voicevox</c>).</summary>
public sealed class VoicevoxOptions
{
    /// <summary>GET /version.</summary>
    public string EngineVersion { get; init; } = "0.0.0";

    /// <summary>Folder of the license texts listed in /engine_manifest's dependency_licenses.</summary>
    public string LicenseDir { get; init; } = Path.Combine(AppContext.BaseDirectory, "license");

    /// <summary>GET /supported_devices (<c>cpu</c>, <c>cuda</c>, <c>dml</c>).</summary>
    public Func<JsonObject> SupportedDevices { get; init; } = () => new JsonObject { ["cpu"] = true, ["cuda"] = false, ["dml"] = false };

    /// <summary>The engine's settings (GET /setting; kept in memory only unless a file is given).</summary>
    public VoicevoxSettingsStore Settings { get; init; } = new(null);

    /// <summary>The user dictionary (kept in memory only unless a file is given).</summary>
    public VoicevoxUserDict UserDict { get; init; } = new(null);

    /// <summary>
    /// The English-to-katakana model (manifest: apply_katakana_english), loading in the background at start-up; null
    /// (or a null result: it could not be fetched) leaves English words as they are.
    /// </summary>
    public Task<IrodoriTts.Text.Kanalizer?>? Kanalizer { get; init; }

    /// <summary>
    /// The phoneme recognizer for editing morae (settings: mora_editing on), loading in the background at start-up;
    /// null (or a null result: it could not be loaded) leaves the morae as they are without it.
    /// </summary>
    public Task<IPhonemeRecognizer?>? Phonemes { get; init; }

    /// <summary>
    /// VOICEVOX ENGINE's singing teachers, offered as this engine's (settings song and song_teacher on; see
    /// <see cref="VoicevoxTeachers"/>); null: none.
    /// </summary>
    public VoicevoxTeachers? Teachers { get; init; }

    /// <summary>What the sentences read as (see <see cref="VoicevoxReadings"/>; in memory only unless a file is given).</summary>
    public VoicevoxReadings Readings { get; init; } = new(null);

    /// <summary>Started in VOICEVOX's GPU mode (--use_gpu).</summary>
    public bool UseGpu { get; init; }

    /// <summary>A discrete GPU that WebGPU can use is present (the settings page offers WebGPU then).</summary>
    public Func<bool> HasDiscreteWebGpu { get; init; } = () => false;

    /// <summary>Start-up settings that could not be followed (see <see cref="VoicevoxStartup.Apply"/>).</summary>
    public IReadOnlyList<string> StartupNotes { get; init; } = [];
}

/// <summary>A synthesis of the VOICEVOX API: an AudioQuery's settings checked, and the model's request.</summary>
internal sealed record RenderJob
{
    public required VoicevoxStyle Style { get; init; }
    public required string Text { get; init; }
    public double Volume { get; init; } = 1;
    public double Pre { get; init; }
    public double Post { get; init; }
    public int OutputRate { get; init; } = VoicevoxApi.SampleRate;
    public bool Stereo { get; init; }
    public required VoicevoxProsodySettings Prosody { get; init; }
    public required List<VoicevoxPhrase> Phrases { get; init; }

    /// <summary>The model; null when there is no text (the answer is the silence alone).</summary>
    public ISpeechEngine? Engine { get; init; }
    public SamplingRequest? Request { get; init; }
    /// <summary>The text cut into the pieces synthesized one by one (long text).</summary>
    public IReadOnlyList<string> Pieces { get; init; } = [];
    public string Steps { get; init; } = "default";
    public System.Diagnostics.Stopwatch Clock { get; } = System.Diagnostics.Stopwatch.StartNew();

    /// <summary>The query's morae, when they are edited (see <see cref="VoicevoxMoraMode"/>); null otherwise.</summary>
    public VoicevoxMoraQuery? Moras { get; init; }
    public IPhonemeRecognizer? Recognizer { get; init; }
}

/// <summary>
/// The part of the VOICEVOX ENGINE HTTP API that the VOICEVOX editor uses for talk and, with the setting song on, singing, on top of the same
/// engines and voices folder as /v1/audio/speech:
/// <list type="bullet">
/// <item>each voice of the voices folder is a speaker, and each served model one of its styles;</item>
/// <item>/audio_query carries the sentence in its accent phrases (see <see cref="VoicevoxText"/>), with the user
///   dictionary's readings put in;</item>
/// <item>/synthesis reads it back, synthesizes it and applies pitchScale, intonationScale, the question rise, the
///   pauses and speedScale (see <see cref="VoicevoxProsody"/>), volumeScale, the leading and trailing silence,
///   outputSamplingRate and outputStereo;</item>
/// <item>with the setting mora_editing on, the accent phrases carry the morae read from the speech, and the editor's
///   per-mora pitch and lengths are applied (see <see cref="VoicevoxMoraMode"/>); off, the model having no morae, the
///   manifest says they cannot be adjusted, so the editor greys them out;</item>
/// <item>with the setting song on, every speaker is also a singer: the score's lyrics are said, and the speech is fitted
///   to the notes (see <see cref="VoicevoxSong"/>).</item>
/// </list>
/// </summary>
internal static class VoicevoxApi
{
    /// <summary>The models' output rate, also the manifest's default_sampling_rate.</summary>
    public const int SampleRate = 48000;

    /// <summary>
    /// The editor (an Electron page, origin app://.) and browser tools on this PC call the engine across origins.
    /// Allowed as VOICEVOX ENGINE's default policy does: app://. and http(s)://localhost / 127.0.0.1 on any port.
    /// </summary>
    private static readonly Regex AllowedOrigin = new(@"^(app://\.|https?://(localhost|127\.0\.0\.1)(:\d+)?)$", RegexOptions.IgnoreCase);

    /// <summary>Whether a page of <paramref name="origin"/> may call the engine (the editor, or a page on this PC).</summary>
    public static bool IsAllowedOrigin(string origin) => AllowedOrigin.IsMatch(origin);

    /// <summary>Longest silence before or after the speech (prePhonemeLength / postPhonemeLength), in seconds.</summary>
    public const double MaxSilenceSeconds = 30;

    /// <summary>
    /// outputSamplingRate values accepted: the common rates (the editor offers 24000 / 44100 / 48000 / 88200 / 96000).
    /// Any other rate is refused: resampling between unrelated rates needs a huge kernel (see AudioDsp.MaxKernelElements).
    /// </summary>
    public static readonly int[] OutputSampleRates = [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000];

    /// <summary>Most AudioQuery in one /multi_synthesis request.</summary>
    public const int MaxMultiSynthesis = 100;

    public static void UseCors(WebApplication app) => app.Use(async (ctx, next) =>
    {
        string origin = ctx.Request.Headers.Origin.ToString();
        if (origin.Length > 0 && AllowedOrigin.IsMatch(origin))
        {
            var h = ctx.Response.Headers;
            h.AccessControlAllowOrigin = origin;
            h.AccessControlAllowCredentials = "true";
            h.Vary = "Origin";
            if (HttpMethods.IsOptions(ctx.Request.Method) && ctx.Request.Headers.AccessControlRequestMethod.Count > 0)
            {
                h.AccessControlAllowMethods = "GET, POST, PUT, DELETE, OPTIONS";
                h.AccessControlAllowHeaders = ctx.Request.Headers.AccessControlRequestHeaders.ToString() is { Length: > 0 } asked ? asked : "*";
                h.AccessControlMaxAge = "600";
                ctx.Response.StatusCode = StatusCodes.Status200OK;
                return;
            }
        }
        await next(ctx);
    });

    public static void Map(WebApplication app, ServerOptions o, VoicevoxOptions vv, VoiceStore voices,
        Func<IReadOnlyList<(string Id, ISpeechEngine Engine)>> models)
    {
        static IResult Detail(int status, string message) => Results.Json(new JsonObject { ["detail"] = message }, statusCode: status);

        // The request's JSON, or null when it is not JSON (answered as a body of the wrong shape: 422).
        static async Task<JsonNode?> JsonBody(Stream body)
        {
            try
            {
                return await JsonNode.ParseAsync(body);
            }
            catch (System.Text.Json.JsonException)
            {
                return null;
            }
        }

        List<VoicevoxSpeaker> Speakers() => VoicevoxCatalog.Build(voices.List(out _), models().Select(m => m.Id).ToList());

        VoicevoxStyle? FindStyle(int id) => Speakers().SelectMany(s => s.Styles.Concat(s.SingStyles)).FirstOrDefault(s => s.Id == id);

        VoicevoxStyle? FindSinger(int id) => Speakers().SelectMany(s => s.SingStyles).FirstOrDefault(s => s.Id == id);

        ISpeechEngine? EngineOf(VoicevoxStyle style) => models().FirstOrDefault(m => m.Id == style.ModelId).Engine;

        // "speaker" is the style id (the older name kept by VOICEVOX ENGINE); "style_id" is accepted too.
        static int? StyleIdOf(HttpRequest r) =>
            int.TryParse(r.Query["speaker"].ToString() is { Length: > 0 } s ? s : r.Query["style_id"].ToString(),
                NumberStyles.Integer, CultureInfo.InvariantCulture, out int id) ? id : null;

        // The editor links to the engine's URL (multi-engine dialog) and shows the terms (help menu), and opens their
        // links in the browser: both lead to the settings page, at the port VOICEVOX started the engine on.
        string settingsUrl = SettingsUrl(o.Host, o.Port);
        // Mora editing follows the setting the engine started with: the editor read the manifest then.
        // Singing follows it too. Both keep the speech they synthesize (for the query and then for the synthesis).
        var keeper = (vv.Settings.Running.MoraEditingOn || vv.Settings.Running.SongOn) && vv.Phonemes is { } phonemes
            ? new VoicevoxMoraMode(phonemes, vv.Readings) : null;
        var moraMode = vv.Settings.Running.MoraEditingOn ? keeper : null;
        var songMode = vv.Settings.Running.SongOn ? keeper : null;
        var teachers = songMode is null ? null : vv.Teachers;
        // Not this engine itself (its teachers are its own singers).
        if (teachers is not null && new Uri(teachers.Url).Port == o.Port)
        {
            o.Log($"[voicevox] VOICEVOX singing teachers are off: {teachers.Url} is this engine itself");
            teachers = null;
        }
        var manifest = new Lazy<JsonObject>(() => VoicevoxManifest.Build(vv.LicenseDir, settingsUrl, moraMode is not null, songMode is not null));

        MapSettings(app, o, vv, models);

        app.MapGet("/version", () => Results.Json(vv.EngineVersion));
        app.MapGet("/core_versions", () => Results.Json(new JsonArray(vv.EngineVersion)));
        app.MapGet("/engine_manifest", () => Results.Json(manifest.Value));
        app.MapGet("/supported_devices", () => Results.Json(vv.SupportedDevices()));

        JsonObject SpeakerJson(VoicevoxSpeaker s, bool singer = false) => new()
        {
            ["name"] = s.Name,
            ["speaker_uuid"] = s.Uuid,
            ["styles"] = new JsonArray((singer ? s.SingStyles : s.Styles).Select(st => (JsonNode)new JsonObject
            {
                ["name"] = st.Name,
                ["id"] = st.Id,
                // streaming_talk: the editor plays (and exports) through /streaming_synthesis; otherwise a talk style.
                // sing: the style both makes the singing's query (a singing teacher) and sings it.
                ["type"] = singer ? "sing" : "streaming_talk",
            }).ToArray()),
            ["version"] = vv.EngineVersion,
            // Any two styles of the same model morph (see /morphable_targets).
            ["supported_features"] = new JsonObject { ["permitted_synthesis_morphing"] = "ALL" },
        };

        app.MapGet("/speakers", () => Results.Json(new JsonArray(Speakers().Select(s => (JsonNode)SpeakerJson(s)).ToArray())));

        // resource_format=url (manifest: return_resource_url): the pictures and samples as /_resources/<sha256> URLs,
        // which the editor loads itself, instead of base64 in the answer.
        var resources = new VoicevoxResources();
        app.MapGet("/speaker_info", (HttpRequest r) =>
        {
            string uuid = r.Query["speaker_uuid"].ToString();
            var speaker = Speakers().FirstOrDefault(s => s.Uuid.Equals(uuid, StringComparison.OrdinalIgnoreCase));
            if (speaker is null) return Detail(404, $"該当する話者が見つかりません: {uuid}");
            string format = r.Query["resource_format"].ToString();
            if (format is not ("" or "base64" or "url")) return Detail(422, "resource_format は base64 か url を指定してください。");
            return Results.Json(SpeakerInfoJson(speaker, format == "url" ? ResourceBase(r) : null, speaker.Styles));
        });

        static string ResourceBase(HttpRequest r) => $"{r.Scheme}://{r.Host}/_resources/";

        // The pictures and samples in base64, or with resourceBase as URLs under it.
        JsonObject SpeakerInfoJson(VoicevoxSpeaker speaker, string? resourceBase, IReadOnlyList<VoicevoxStyle> styles)
        {
            string picture = resourceBase is not null ? resourceBase + resources.AddPicture(o.VoicesDir, speaker.Voice) : Convert.ToBase64String(Picture(o.VoicesDir, speaker.Voice));
            var samples = new JsonArray((resourceBase is not null ? resources.AddSamples(speaker.Voice).Select(h => resourceBase + h) : VoiceSamples(speaker.Voice))
                .Select(x => (JsonNode)x).ToArray());
            return new JsonObject
            {
                ["policy"] = Policy(speaker.Voice),
                ["portrait"] = picture,
                ["style_infos"] = new JsonArray(styles.Select(st => (JsonNode)new JsonObject
                {
                    ["id"] = st.Id,
                    ["icon"] = picture,
                    ["portrait"] = null,
                    ["voice_samples"] = samples.DeepClone(),
                }).ToArray()),
            };
        }

        app.MapGet("/_resources/{hash}", (string hash, HttpContext ctx) =>
        {
            if (resources.Get(hash) is not { } res) return Detail(404, "該当するリソースが見つかりません。");
            ctx.Response.Headers.CacheControl = "max-age=2592000";
            return Results.File(res.Bytes, res.ContentType);
        });

        // Singing (setting song; manifest: sing): every speaker is a singer too, with a singing style per model. Off,
        // an empty list keeps clients that ask anyway working. After them, VOICEVOX ENGINE's singing teachers
        // (setting song_teacher): teacher-only styles, which the editor offers as a track's 歌い方.
        app.MapGet("/singers", async (HttpContext ctx) =>
        {
            if (songMode is null) return Results.Json(new JsonArray());
            var list = Speakers().Select(s => (JsonNode)SpeakerJson(s, singer: true)).ToList();
            // Asked by an engine that looks for teachers (one whose URL leads here): no teachers, so it does not loop.
            if (teachers is not null && !ctx.Request.Headers.ContainsKey(VoicevoxTeachers.LookupHeader))
                foreach (var group in (await teachers.RefreshAsync(ctx.RequestAborted)).GroupBy(t => t.SpeakerUuid))
                    list.Add(new JsonObject
                    {
                        ["name"] = $"{group.First().RemoteName}（VOICEVOX）",
                        ["speaker_uuid"] = group.Key,
                        ["styles"] = new JsonArray(group.Select(t => (JsonNode)new JsonObject
                        {
                            ["name"] = t.StyleName,
                            ["id"] = t.Id,
                            ["type"] = "singing_teacher",
                        }).ToArray()),
                        ["version"] = vv.EngineVersion,
                        ["supported_features"] = new JsonObject { ["permitted_synthesis_morphing"] = "NOTHING" },
                    });
            return Results.Json(new JsonArray(list.ToArray()));
        });
        app.MapGet("/singer_info", (HttpRequest r) =>
        {
            string uuid = r.Query["speaker_uuid"].ToString();
            string format = r.Query["resource_format"].ToString();
            if (format is not ("" or "base64" or "url")) return Detail(422, "resource_format は base64 か url を指定してください。");
            var speaker = songMode is null ? null : Speakers().FirstOrDefault(s => s.Uuid.Equals(uuid, StringComparison.OrdinalIgnoreCase));
            if (speaker is not null) return Results.Json(SpeakerInfoJson(speaker, format == "url" ? ResourceBase(r) : null, speaker.SingStyles));
            if (teachers?.FindSpeaker(uuid) is { } teacher)
            {
                // A generated icon: the character's own pictures are VOICEVOX's, not this engine's to hand out.
                var icon = PngImage.VoiceIcon((uint)VoicevoxCatalog.StableId(teacher.SpeakerUuid) * 2654435761u);
                string picture = format == "url" ? ResourceBase(r) + resources.Add(icon, "image/png") : Convert.ToBase64String(icon);
                return Results.Json(new JsonObject
                {
                    ["policy"] = teachers.Policy(teacher),
                    ["portrait"] = picture,
                    ["style_infos"] = new JsonArray(teachers.Known.Where(t => t.SpeakerUuid == teacher.SpeakerUuid).Select(t => (JsonNode)new JsonObject
                    {
                        ["id"] = t.Id,
                        ["icon"] = picture,
                        ["portrait"] = null,
                        ["voice_samples"] = new JsonArray(),
                    }).ToArray()),
                });
            }
            return Detail(404, $"該当する歌手が見つかりません: {uuid}");
        });
        MapSong();

        // A model loads (and on first use downloads) when a style of it is initialized or first synthesized.
        app.MapPost("/initialize_speaker", async (HttpRequest r) =>
        {
            if (StyleIdOf(r) is not int id || FindStyle(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
            try
            {
                if (EngineOf(style) is { } engine) await ServerApp.LoadAsync(engine);
            }
            catch (Exception ex)
            {
                return Detail(500, $"モデル '{style.ModelId}' を読み込めませんでした: {ex.GetBaseException().Message}");
            }
            return Results.NoContent();
        });

        app.MapGet("/is_initialized_speaker", (HttpRequest r) =>
        {
            if (StyleIdOf(r) is not int id || FindStyle(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
            return Results.Json(EngineOf(style) is not { } engine || ServerApp.IsReady(engine));
        });

        // The text as the model should read it: the user dictionary's readings, then (enable_katakana_english,
        // VOICEVOX ENGINE's default: on) English words in katakana, which the model reads far more reliably than
        // the letters. The model loads at start-up; a query that comes before it is ready waits a little for it.
        // The readings may not lengthen the text past what synthesis takes: that is refused (422) here, before any
        // accent phrase is built from it.
        async Task<(string Text, IResult? Error)> Reading(HttpRequest r, string text)
        {
            if (vv.UserDict.Apply(text, ServerApp.MaxInputChars) is not { } read)
                return ("", Detail(422, $"ユーザー辞書の読みに置き換えると、文章が {ServerApp.MaxInputChars} 文字を超えます。"));
            text = read;
            bool english = !r.Query["enable_katakana_english"].ToString().Equals("false", StringComparison.OrdinalIgnoreCase);
            if (!english || vv.Kanalizer is not { } loading || !text.Any(c => c is >= 'A' and <= 'Z' or >= 'a' and <= 'z' or >= 'Ａ' and <= 'Ｚ' or >= 'ａ' and <= 'ｚ'))
                return (text, null);
            await Task.WhenAny(loading, Task.Delay(TimeSpan.FromSeconds(10)));
            return (loading.IsCompletedSuccessfully && loading.Result is { } kanalizer ? IrodoriTts.Text.KatakanaEnglish.Apply(text, kanalizer) : text, null);
        }

        app.MapPost("/audio_query", async (HttpContext ctx) =>
        {
            var r = ctx.Request;
            if (StyleIdOf(r) is not int id || FindStyle(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
            var (reading, tooLong) = await Reading(r, r.Query["text"].ToString());
            if (tooLong is not null) return tooLong;
            var (read, error) = await MoraPhrases(ctx, style, reading);
            if (error is not null) return error;
            var phrases = read ?? VoicevoxText.ToAccentPhrases(reading);
            return Results.Json(new JsonObject
            {
                ["accent_phrases"] = phrases,
                ["speedScale"] = 1.0,
                ["pitchScale"] = 0.0,
                ["intonationScale"] = 1.0,
                ["volumeScale"] = 1.0,
                ["prePhonemeLength"] = 0.1,
                ["postPhonemeLength"] = 0.1,
                ["pauseLength"] = null,
                ["pauseLengthScale"] = 1.0,
                ["outputSamplingRate"] = SampleRate,
                ["outputStereo"] = false,
                ["kana"] = read is not null ? VoicevoxMoraQuery.Kana(phrases) : VoicevoxText.Kana(phrases),
            });
        });

        app.MapPost("/accent_phrases", async (HttpContext ctx) =>
        {
            var r = ctx.Request;
            if (StyleIdOf(r) is not int id || FindStyle(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
            bool isKana = r.Query["is_kana"].ToString().Equals("true", StringComparison.OrdinalIgnoreCase);
            string text = r.Query["text"].ToString();
            if (isKana && moraMode is not null)
            {
                // The editor sends a phrase's retyped reading so; it measures the sentence with /mora_data next.
                return VoicevoxMoraQuery.FromKana(text) is { } fromKana ? Results.Json(fromKana)
                    : Detail(400, $"読みを解釈できませんでした（カタカナと ' / 、 _ ？ で書いてください）: {text}");
            }
            if (isKana) return Results.Json(VoicevoxText.ToAccentPhrases(text, true));
            var (reading, tooLong) = await Reading(r, text);
            if (tooLong is not null) return tooLong;
            var (read, error) = await MoraPhrases(ctx, style, reading);
            return error ?? Results.Json(read ?? VoicevoxText.ToAccentPhrases(reading));
        });

        // The morae's lengths and pitch as the speech of their sentence measures them (mora editing; otherwise the
        // model's own, and the phrases go back unchanged).
        async Task<IResult> MoraData(HttpContext ctx, bool lengths, bool pitch)
        {
            if (StyleIdOf(ctx.Request) is not int id || FindStyle(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
            JsonArray? phrases;
            try
            {
                phrases = await JsonNode.ParseAsync(ctx.Request.Body) as JsonArray;
            }
            catch (System.Text.Json.JsonException)
            {
                phrases = null;
            }
            if (phrases is null) return Detail(422, "アクセント句のリストを送ってください。");
            if (moraMode is null) return Results.Json(phrases);
            var (job, error) = await Plan(ctx, style, new JsonObject { ["accent_phrases"] = phrases.DeepClone() });
            if (job is null) return error!;
            if (job.Moras is not { } moras || job.Recognizer is not { } recognizer || job.Engine is null) return Results.Json(phrases);
            var (speech, failed) = await Kept(ctx, job);
            if (speech is null) return failed!;
            var (_, measured) = await Task.Run(() => VoicevoxMoraMode.Measure(speech, moras, recognizer));
            var valued = moras.WithValues(phrases, measured, lengths, pitch, i => moraMode.Readings.AccentOf(moras, i, SpeechKey(job)));
            // These values name the sentence too (say, of another style), among those of the same reading.
            moraMode.Readings.Heard(VoicevoxMoraQuery.Parse(valued), job.Text);
            return Results.Json(valued);
        }
        app.MapPost("/mora_data", (Delegate)((HttpContext ctx) => MoraData(ctx, true, true)));
        app.MapPost("/mora_length", (Delegate)((HttpContext ctx) => MoraData(ctx, true, false)));
        app.MapPost("/mora_pitch", (Delegate)((HttpContext ctx) => MoraData(ctx, false, true)));

        // Mora editing: the accent phrases of a sentence as the model says it (synthesized now and kept for
        // /synthesis), with the lengths and pitch it measures. Null phrases (and no error): not editing morae.
        async Task<(JsonArray? Phrases, IResult? Error)> MoraPhrases(HttpContext ctx, VoicevoxStyle style, string reading)
        {
            if (moraMode is null || string.IsNullOrWhiteSpace(reading)) return (null, null);
            var (job, error) = await Plan(ctx, style, new JsonObject(), reading);
            if (job is null) return (null, error);
            if (job.Recognizer is not { } recognizer || job.Engine is null) return (null, null);
            var (speech, failed) = await Kept(ctx, job);
            if (speech is null) return (null, failed);
            return (await Task.Run(() =>
            {
                var (phrases, segments) = VoicevoxMoraMode.Read(speech, reading, recognizer);
                var read = VoicevoxMoraQuery.Parse(phrases);
                var (_, measured) = VoicevoxMoraMode.Measure(speech, read, recognizer);
                var valued = read.WithValues(phrases, measured, true, true);
                // Each phrase's accent where its pitch falls.
                var final = VoicevoxMoraQuery.Parse(valued);
                for (int i = 0; i < final.Phrases.Count; i++)
                    valued[i]!["accent"] = VoicevoxMoraQuery.EstimateAccent(final.Phrases[i].Moras.Select(m => m.Pitch).ToList());
                moraMode.Readings.Remember(VoicevoxMoraQuery.Parse(valued), job.Text, segments, SpeechKey(job));
                return valued;
            }), null);
        }

        app.MapPost("/validate_kana", () => Results.Json(true));

        app.MapPost("/synthesis", (Delegate)Synthesis);
        app.MapPost("/cancellable_synthesis", (Delegate)Synthesis);

        app.MapPost("/multi_synthesis", async (HttpContext ctx) =>
        {
            if (StyleIdOf(ctx.Request) is not int id || FindStyle(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
            if (await JsonBody(ctx.Request.Body) is not JsonArray queries) return Detail(422, "AudioQuery のリストを送ってください。");
            if (queries.Count > MaxMultiSynthesis) return Detail(422, $"一度に合成できる AudioQuery は {MaxMultiSynthesis} 個までです。");
            using var zip = new MemoryStream();
            using (var archive = new ZipArchive(zip, ZipArchiveMode.Create, leaveOpen: true))
            {
                for (int i = 0; i < queries.Count; i++)
                {
                    if (queries[i] is not JsonObject query) return Detail(422, "AudioQuery のリストを送ってください。");
                    var (wav, error) = await Render(ctx, style, query);
                    if (error is not null) return error;
                    var entry = archive.CreateEntry($"{i + 1:D3}.wav", CompressionLevel.Fastest);
                    await using var s = entry.Open();
                    await s.WriteAsync(wav);
                }
            }
            return Results.File(zip.ToArray(), "application/zip");
        });

        app.MapPost("/connect_waves", async (HttpRequest r) =>
        {
            if (await JsonBody(r.Body) is not JsonArray waves || waves.Count == 0) return Detail(422, "WAV (base64) のリストを送ってください。");
            AudioData? first = null;
            var channels = new List<List<float>>();
            foreach (var node in waves)
            {
                AudioData audio;
                if (node is not JsonValue value || !value.TryGetValue<string>(out var base64)) return Detail(422, "WAV (base64) のリストを送ってください。");
                try
                {
                    audio = WavFile.Read(new MemoryStream(Convert.FromBase64String(base64)));
                }
                catch (Exception ex) when (ex is FormatException or InvalidDataException or NotSupportedException or InvalidOperationException or EndOfStreamException)
                {
                    return Detail(422, $"WAV を読めませんでした: {ex.Message}");
                }
                first ??= audio;
                if (channels.Count == 0) channels.AddRange(Enumerable.Range(0, first.Channels).Select(_ => new List<float>()));
                for (int c = 0; c < first.Channels; c++)
                {
                    var samples = audio.Samples[Math.Min(c, audio.Channels - 1)];
                    try
                    {
                        channels[c].AddRange(audio.SampleRate == first.SampleRate ? samples : AudioDsp.Resample(samples, audio.SampleRate, first.SampleRate));
                    }
                    catch (ArgumentException ex)
                    {
                        return Detail(422, ex.Message);   // e.g. two unrelated sample rates (AudioDsp.MaxKernelElements)
                    }
                }
            }
            return Results.File(Wav(channels.Select(c => c.ToArray()).ToArray(), first!.SampleRate), "audio/wav");
        });

        // Features VOICEVOX ENGINE has and this engine does not (manifest: off): answers that keep clients going.
        app.MapGet("/presets", () => Results.Json(new JsonArray()));
        MapUserDict(app, vv.UserDict, o);

        // Voice libraries (manifest: manage_library), as voice packs for the voices folder (see VoicevoxLibraries).
        var packaged = VoicevoxManifest.Packaged();
        var libraries = new VoicevoxLibraries(o.VoicesDir, (string)packaged["uuid"]!, (string)packaged["name"]!);
        static IResult LibraryError(VoicevoxLibraryException e) => Detail(e.Status, e.Message);

        // No download list: a library is sent to /install_library by whoever has it.
        app.MapGet("/downloadable_libraries", () => Results.Json(new JsonArray()));

        app.MapGet("/installed_libraries", (HttpRequest r) =>
        {
            var speakers = Speakers();
            var answer = new JsonObject();
            foreach (var library in libraries.List())
            {
                var ids = library.VoiceIds.ToHashSet(StringComparer.OrdinalIgnoreCase);
                answer[library.Uuid] = new JsonObject
                {
                    ["name"] = library.Name,
                    ["uuid"] = library.Uuid,
                    ["version"] = library.Version,
                    ["download_url"] = "",
                    ["bytes"] = library.Bytes,
                    ["speakers"] = new JsonArray(speakers.Where(s => ids.Contains(s.Voice.Id)).Select(s => (JsonNode)new JsonObject
                    {
                        ["speaker"] = SpeakerJson(s),
                        ["speaker_info"] = SpeakerInfoJson(s, ResourceBase(r), s.Styles),
                    }).ToArray()),
                    ["uninstallable"] = true,
                };
            }
            return Results.Json(answer);
        });

        app.MapPost("/install_library/{uuid}", async (string uuid, HttpContext ctx) =>
        {
            if (ctx.Features.Get<Microsoft.AspNetCore.Http.Features.IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
                limit.MaxRequestBodySize = VoicevoxLibraries.MaxBytes;
            // The ZIP is read from a file: it needs seeking, and may be large.
            string temp = Path.Combine(Path.GetTempPath(), $"irodori-vvlib-{Guid.NewGuid():N}.zip");
            try
            {
                await using var file = new FileStream(temp, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 81920, FileOptions.DeleteOnClose);
                await ctx.Request.Body.CopyToAsync(file, ctx.RequestAborted);
                file.Position = 0;
                var library = await Task.Run(() => libraries.Install(uuid, file));
                o.Log($"[voicevox] installed the voice library '{library.Name}' {library.Version} ({string.Join(", ", library.VoiceIds)})");
                return Results.NoContent();
            }
            catch (VoicevoxLibraryException e)
            {
                return LibraryError(e);
            }
            catch (Microsoft.AspNetCore.Http.BadHttpRequestException e)
            {
                return Detail(e.StatusCode, $"音声ライブラリ {uuid} を受け取れませんでした: {e.Message}");
            }
            catch (IOException e)
            {
                return Detail(500, $"音声ライブラリ {uuid} をインストールできませんでした: {e.Message}");
            }
        });

        app.MapPost("/uninstall_library/{uuid}", (string uuid) =>
        {
            try
            {
                libraries.Uninstall(uuid);
                return Results.NoContent();
            }
            catch (VoicevoxLibraryException e)
            {
                return LibraryError(e);
            }
        });

        // Morphing (manifest: synthesis_morphing): two styles morph when the same model speaks them; the speakers'
        // conditions are blended inside the model (see SpeakerMorph), so styles of different models cannot.
        app.MapPost("/morphable_targets", async (HttpRequest r) =>
        {
            if (await JsonBody(r.Body) is not JsonArray ids) return Detail(422, "スタイル ID のリストを送ってください。");
            var all = Speakers().SelectMany(s => s.Styles).ToList();
            var answer = new JsonArray();
            foreach (var node in ids)
            {
                if (node is not JsonValue v || !v.TryGetValue<int>(out int baseId) || all.FirstOrDefault(s => s.Id == baseId) is not { } baseStyle)
                    return Detail(404, $"該当するスタイルが見つかりません: {node?.ToJsonString()}");
                var targets = new JsonObject();
                foreach (var target in all)
                    targets[target.Id.ToString(CultureInfo.InvariantCulture)] = new JsonObject { ["is_morphable"] = target.ModelId == baseStyle.ModelId };
                answer.Add(targets);
            }
            return Results.Json(answer);
        });

        app.MapPost("/synthesis_morphing", async (HttpContext ctx) =>
        {
            var q = ctx.Request.Query;
            static int? Id(string value) => int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int id) ? id : null;
            if (Id(q["base_speaker"].ToString()) is not int baseId || FindStyle(baseId) is not { } baseStyle
                || Id(q["target_speaker"].ToString()) is not int targetId || FindStyle(targetId) is not { } targetStyle)
                return Detail(404, "該当するスタイルが見つかりません。");
            if (!double.TryParse(q["morph_rate"].ToString(), NumberStyles.Float, CultureInfo.InvariantCulture, out double rate) || !(rate is >= 0 and <= 1))
                return Detail(422, "morph_rate には 0.0〜1.0 を指定してください。");
            if (baseStyle.ModelId != targetStyle.ModelId) return Detail(400, "指定されたスタイルペアでのモーフィングはできません");
            JsonObject? query;
            try
            {
                query = await JsonNode.ParseAsync(ctx.Request.Body) as JsonObject;
            }
            catch (System.Text.Json.JsonException)
            {
                query = null;
            }
            if (query is null) return Detail(422, "AudioQuery を JSON で送ってください。");
            var (job, error) = await Plan(ctx, baseStyle, query);
            if (job is null) return error!;
            if (job.Request is { } req)
            {
                var morphed = req.Clone();
                var voice = targetStyle.Voice;
                morphed.Morph = voice.RefEmbed is not null ? new SpeakerMorph(rate, RefEmbed: voice.RefEmbed)
                    : voice.RefLatents.Count > 0 ? new SpeakerMorph(rate, RefLatents: voice.RefLatents.ToList())
                    : new SpeakerMorph(rate, RefWavs: voice.RefWavs.ToList());
                job = job with { Request = morphed };
            }
            var (speech, speechRate, failed) = await Speech(ctx, job);
            if (failed is not null) return failed;
            var (mono, finishError) = Finish(job, speech, speechRate);
            return finishError ?? Results.File(Wav(job.Stereo ? [mono, mono] : [mono], job.OutputRate), "audio/wav");
        });

        async Task<IResult> Synthesis(HttpContext ctx)
        {
            if (StyleIdOf(ctx.Request) is not int id || FindStyle(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
            JsonObject? query;
            try
            {
                query = await JsonNode.ParseAsync(ctx.Request.Body) as JsonObject;
            }
            catch (System.Text.Json.JsonException)
            {
                query = null;
            }
            if (query is null) return Detail(422, "AudioQuery を JSON で送ってください。");
            var (wav, error) = await Render(ctx, style, query);
            return error ?? Results.File(wav, "audio/wav");
        }

        // Synthesize the sentence of an AudioQuery in a style and apply the query's output settings.
        async Task<(byte[] Wav, IResult? Error)> Render(HttpContext ctx, VoicevoxStyle style, JsonObject query)
        {
            var (job, error) = await Plan(ctx, style, query);
            if (job is null) return ([], error);
            var (speech, rate, failed) = await Speech(ctx, job);
            if (failed is not null) return ([], failed);
            var (mono, finishError) = Finish(job, speech, rate);
            if (finishError is not null) return ([], finishError);
            return (Wav(job.Stereo ? [mono, mono] : [mono], job.OutputRate), null);
        }

        // Check the query's settings and prepare the model's request (null when there is no text to say). The text is
        // the accent phrases' (with mora editing: the sentence their morae were read from), or textOverride.
        async Task<(RenderJob? Job, IResult? Error)> Plan(HttpContext ctx, VoicevoxStyle style, JsonObject query, string? textOverride = null)
        {
            static double Num(JsonNode? node, double fallback) =>
                node is JsonValue v && v.TryGetValue<double>(out var d) ? d : fallback;

            VoicevoxMoraQuery? moras = null;
            IPhonemeRecognizer? recognizer = moraMode is null ? null : await moraMode.RecognizerAsync();
            string text;
            if (textOverride is not null)
            {
                text = VoicevoxText.Normalize(textOverride);
            }
            else if (recognizer is not null)
            {
                moras = VoicevoxMoraQuery.Parse(query["accent_phrases"]);
                text = VoicevoxText.Normalize(moraMode!.Readings.TextOf(moras));
            }
            else
            {
                text = VoicevoxText.FromAccentPhrases(query["accent_phrases"]);
            }
            if (text.Length > ServerApp.MaxInputChars) return (null, Detail(422, $"文章は {ServerApp.MaxInputChars} 文字までです（{text.Length} 文字）。"));
            double speed = Num(query["speedScale"], 1.0);
            double volume = Num(query["volumeScale"], 1.0);
            double pre = Num(query["prePhonemeLength"], 0.1);
            double post = Num(query["postPhonemeLength"], 0.1);
            double rateValue = Num(query["outputSamplingRate"], SampleRate);
            if (!double.IsFinite(speed) || !double.IsFinite(volume) || volume < 0) return (null, Detail(422, "speedScale と volumeScale には 0 以上の数を指定してください。"));
            speed = Math.Clamp(speed, 0.25, 4.0);
            // Checked before anything is allocated: the silence is part of the answer, so an unbounded length would let
            // one request take all of the memory.
            if (!double.IsFinite(pre) || !double.IsFinite(post) || pre is < 0 or > MaxSilenceSeconds || post is < 0 or > MaxSilenceSeconds)
                return (null, Detail(422, $"prePhonemeLength と postPhonemeLength は 0〜{MaxSilenceSeconds} 秒で指定してください。"));
            if (!double.IsFinite(rateValue) || rateValue != Math.Floor(rateValue) || !OutputSampleRates.Contains((int)Math.Clamp(rateValue, 0, int.MaxValue)))
                return (null, Detail(422, $"outputSamplingRate {rateValue.ToString(CultureInfo.InvariantCulture)} には対応していません（{string.Join(" / ", OutputSampleRates)} Hz）。"));
            bool stereo = query["outputStereo"] is JsonValue sv && sv.TryGetValue<bool>(out var b) && b;
            if (Prosody(ctx.Request, query, speed) is not { } prosody)
                return (null, Detail(422, $"pitchScale は -1〜1、intonationScale と pauseLengthScale は 0〜{MaxScale}、pauseLength は null か 0〜{MaxSilenceSeconds} 秒で指定してください。"));
            var job = new RenderJob
            {
                Style = style,
                Text = text,
                Volume = volume,
                // VOICEVOX divides the leading and trailing silence by the speed too.
                Pre = pre / speed,
                Post = post / speed,
                OutputRate = (int)rateValue,
                Stereo = stereo,
                Prosody = prosody,
                Phrases = VoicevoxProsody.Phrases(query["accent_phrases"]),
                Moras = moras,
                Recognizer = recognizer,
            };
            if (text.Length == 0) return (job, null);

            var engine = EngineOf(style);
            if (engine is null) return (null, Detail(404, $"モデル '{style.ModelId}' がありません。"));
            var req = new SamplingRequest { Text = text };
            var voice = style.Voice;
            if (voice.RefEmbed is not null) req.RefEmbed = voice.RefEmbed;
            else if (voice.RefLatents.Count > 0) req.RefLatents = voice.RefLatents.ToList();
            else req.RefWavs = voice.RefWavs.ToList();
            string steps = "default";
            try
            {
                // The model speaks at its own pace: asked for a shorter or longer duration it garbles the speech
                // (ASR errors at speed 0.5 / 2: 0.92 / 0.80 on v4, 0.61 / 0.56 on v5-MF, against 0.13 / 0.15 at 1), so
                // the speed is applied to the finished speech (0.24 / 0.15 and 0.24 / 0.14 so).
                new SpeechOptions(new JsonObject(), new JsonObject(), o.Defaults).ApplySampling(req, 1.0);
                // The quality of the settings page: steps for either kind of checkpoint, since a model loaded on
                // its first request cannot tell yet which it is.
                var (rfSteps, meanFlowSteps) = vv.Settings.Current.Steps();
                if (rfSteps is not null) req.NumSteps = rfSteps;
                if (meanFlowSteps is not null) req.MeanFlowNumSteps = meanFlowSteps;
                if (req.NumSteps is not null || req.MeanFlowNumSteps is not null)
                    steps = $"{req.NumSteps?.ToString(CultureInfo.InvariantCulture) ?? "default"}/{req.MeanFlowNumSteps?.ToString(CultureInfo.InvariantCulture) ?? "default"} (RF/MeanFlow)";
            }
            catch (Exception ex) when (ex is SpeechOptionException or FormatException or InvalidOperationException)
            {
                return (null, Detail(500, $"サーバーの既定値が正しくありません: {ex.Message}"));
            }
            req.Seed = VoicevoxCatalog.StableSeed(text, style.Id);
            req.CancellationToken = ctx.RequestAborted;
            return (job with
            {
                Engine = engine,
                Request = req,
                Steps = steps,
                Pieces = o.ChunkingEnabled && text.Length > o.ChunkMinChars ? SpeechChunker.Split(text, o.ChunkMinChars, o.FirstSentenceChunkMinChars) : [text],
            }, null);
        }

        // The speech at the model's rate: each piece synthesized, joined, and the prosody settings (and with mora
        // editing, the morae's edits) applied.
        async Task<(float[] Speech, int Rate, IResult? Error)> Speech(HttpContext ctx, RenderJob job)
        {
            if (job.Moras is not null && job.Engine is not null) return await MoraSpeech(ctx, job);
            var (raw, error) = await Raw(ctx, job);
            if (raw is null) return ([], SampleRate, error);
            return await PostProcess(job, raw.Audio, raw.Rate, raw.Joins.ToList());
        }

        // The model's speech for the job's text, as it said it.
        async Task<(MoraSpeech? Speech, IResult? Error)> Raw(HttpContext ctx, RenderJob job)
        {
            var audio = new List<float>();
            var joins = new List<int>();
            int rate = SampleRate;
            if (job.Engine is { } engine && job.Request is { } req)
            {
                try
                {
                    foreach (var piece in job.Pieces)
                    {
                        var r = req.Clone();
                        r.Text = piece;
                        var result = await Task.Run(() => engine.Synthesize(r));
                        if (audio.Count > 0) joins.Add(audio.Count);
                        audio.AddRange(result.Audio);
                        rate = result.SampleRate;
                    }
                }
                catch (Exception ex)
                {
                    return (null, SynthesisError(ctx, ex));
                }
            }
            return (new MoraSpeech([.. audio], rate, joins), null);
        }

        // What the speech of a job is: its text, said by which voice. The voice is its reference files as they are now
        // (path, size and time written): a voice replaced under the same id (an upload, a library's new version) keeps
        // its style id but says the text anew.
        static string SpeechKey(RenderJob job)
        {
            static string Files(IEnumerable<string?>? paths) => string.Join(",", (paths ?? []).OfType<string>().Select(p =>
            {
                var f = new FileInfo(p);
                return f.Exists ? $"{f.FullName}:{f.Length}:{f.LastWriteTimeUtc.Ticks}" : p;
            }));
            static string Refs(IList<string>? wavs, IList<string>? latents, string? embed) => $"{Files(wavs)}|{Files(latents)}|{Files([embed])}";
            var req = job.Request;
            var morph = req?.Morph;
            return string.Join("\n", job.Style.Id, job.Style.ModelId, job.Steps,
                req is null ? "" : Refs(req.RefWavs, req.RefLatents, req.RefEmbed),
                morph is null ? "" : $"{morph.Rate.ToString(CultureInfo.InvariantCulture)}|{Refs(morph.RefWavs, morph.RefLatents, morph.RefEmbed)}",
                job.Text);
        }

        // Mora editing: the speech of the job's text, kept from /audio_query or /mora_data (or made and kept now).
        async Task<(MoraSpeech? Speech, IResult? Error)> Kept(HttpContext ctx, RenderJob job)
        {
            string key = SpeechKey(job);
            for (int attempt = 0; ; attempt++)
            {
                try
                {
                    return (await keeper!.SpeechAsync(key, async () =>
                    {
                        var (speech, error) = await Raw(ctx, job);
                        return speech ?? throw new RenderFailed(error!);
                    }), null);
                }
                catch (RenderFailed failed)
                {
                    // Another request's synthesis, which stopped when it went away: make it again for this one.
                    if (attempt == 0 && !ctx.RequestAborted.IsCancellationRequested && failed.Result == Results.Empty) continue;
                    return (null, failed.Result);
                }
            }
        }

        async Task<(float[] Speech, int Rate, IResult? Error)> MoraSpeech(HttpContext ctx, RenderJob job)
        {
            var moras = job.Moras!;
            var recognizer = job.Recognizer!;
            var (speech, error) = await Kept(ctx, job);
            if (speech is null) return ([], SampleRate, error);
            var (spans, measured) = await Task.Run(() => VoicevoxMoraMode.Measure(speech, moras, recognizer));
            // The values were taken from the base style's speech: morphed speech is measured against it.
            var baseline = measured;
            if (job.Request?.Morph is not null)
            {
                var plain = job.Request.Clone();
                plain.Morph = null;
                var (own, ownError) = await Kept(ctx, job with { Request = plain });
                if (own is null) return ([], SampleRate, ownError);
                baseline = (await Task.Run(() => VoicevoxMoraMode.Measure(own, moras, recognizer))).Measured;
            }
            var edits = moras.Edits(baseline, spans);
            if (!edits.Any) return await PostProcess(job, speech.Audio, speech.Rate, speech.Joins.ToList());
            try
            {
                return (await Task.Run(() => VoicevoxProsody.ApplyMoras(speech.Audio, speech.Rate, edits, job.Prosody)), speech.Rate, null);
            }
            catch (ArgumentException ex)
            {
                return ([], speech.Rate, Detail(422, ex.Message));
            }
        }

        async Task<(float[] Speech, int Rate, IResult? Error)> PostProcess(RenderJob job, float[] speech, int rate, List<int> joins)
        {
            if (!VoicevoxProsody.Changes(job.Prosody, job.Phrases)) return (speech, rate, null);
            try
            {
                return (await Task.Run(() => VoicevoxProsody.Apply(speech, rate, job.Phrases, joins, job.Prosody)), rate, null);
            }
            catch (ArgumentException ex)
            {
                return ([], rate, Detail(422, ex.Message));
            }
        }

        IResult SynthesisError(HttpContext ctx, Exception ex)
        {
            switch (ex)
            {
                case OperationCanceledException when ctx.RequestAborted.IsCancellationRequested:
                    return Results.Empty;
                case ArgumentException or FileNotFoundException or InvalidDataException or NotSupportedException:
                    return Detail(422, ex.Message);
                default:
                    o.Log($"[voicevox] synthesis failed: {ex}");
                    return Detail(500, ex.GetBaseException().Message);
            }
        }

        // Leading and trailing silence, volume and output rate: the mono samples of the answer.
        (float[] Mono, IResult? Error) Finish(RenderJob job, float[] speech, int rate)
        {
            var mono = new float[(int)Math.Round(job.Pre * rate) + speech.Length + (int)Math.Round(job.Post * rate)];
            int at = (int)Math.Round(job.Pre * rate);
            for (int i = 0; i < speech.Length; i++) mono[at + i] = (float)(speech[i] * job.Volume);
            if (job.OutputRate != rate)
            {
                try
                {
                    mono = AudioDsp.Resample(mono, rate, job.OutputRate);
                }
                catch (ArgumentException ex)
                {
                    return ([], Detail(422, ex.Message));
                }
            }
            o.Log($"[voicevox] style={job.Style.Id} ({job.Style.Voice.Id} / {job.Style.ModelId}) chars={job.Text.Length} " +
                  $"steps={job.Steps} audio={speech.Length / (double)rate:F2}s took={job.Clock.Elapsed.TotalSeconds:F2}s");
            return (mono, null);
        }

        // Singing (see VoicevoxSong): the query from the score, its pitch and volume again after the editor moved the
        // phonemes, and the synthesis of a query.
        void MapSong()
        {
            async Task<JsonNode?> Body(HttpRequest r)
            {
                try
                {
                    return await JsonNode.ParseAsync(r.Body);
                }
                catch (System.Text.Json.JsonException)
                {
                    return null;
                }
            }

            // The lyrics said in the singer's voice (kept), and where their morae are in it.
            async Task<(MoraSpeech? Speech, SegmentSpan[] Spans, IResult? Error)> Said(HttpContext ctx, VoicevoxStyle style, string text, List<SegmentTarget> segments)
            {
                if (await keeper!.RecognizerAsync() is not { } recognizer) return (null, [], Detail(503, "音素認識のモデルを読み込めていません。"));
                var (job, error) = await Plan(ctx, style, new JsonObject(), text);
                if (job is null) return (null, [], error);
                var (speech, failed) = await Kept(ctx, job);
                if (speech is null) return (null, [], failed);
                var spans = await Task.Run(() => MoraAlignment.Align(speech.Lattice(recognizer), speech.Audio, speech.Rate, segments));
                return (speech, spans, null);
            }

            // A VOICEVOX teacher's request, passed on: its volume on this engine's scale (1: as said), and its query at
            // this engine's rate.
            async Task<IResult> Taught(HttpContext ctx, VoicevoxTeacher teacher, string path)
            {
                var (status, json) = await teachers!.PostAsync(path, teacher, await Body(ctx.Request), ctx.RequestAborted);
                if (status == 200)
                {
                    if (path == "/sing_frame_volume" && json is JsonArray volume) json = VoicevoxTeachers.Volume(volume);
                    if (path == "/sing_frame_audio_query" && json is JsonObject query)
                    {
                        if (query["volume"] is JsonArray v) query["volume"] = VoicevoxTeachers.Volume(v);
                        query["outputSamplingRate"] = SampleRate;
                    }
                }
                return Results.Json(json, statusCode: status);
            }

            app.MapPost("/sing_frame_audio_query", async (HttpContext ctx) =>
            {
                if (StyleIdOf(ctx.Request) is int tid && teachers?.Find(tid) is { } teacher) return await Taught(ctx, teacher, "/sing_frame_audio_query");
                if (songMode is null || StyleIdOf(ctx.Request) is not int id || FindSinger(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
                List<SongNote> notes;
                List<SongPhoneme> phonemes;
                try
                {
                    notes = VoicevoxSong.ParseScore(await Body(ctx.Request));
                    phonemes = VoicevoxSong.Phonemes(notes, new int[notes.Count]);
                }
                catch (ArgumentException ex)
                {
                    return Detail(422, ex.Message);
                }
                // Each consonant as long as the singer says it.
                var lyrics = VoicevoxSong.Lyrics(phonemes);
                if (lyrics.Text.Length > 0)
                {
                    var (speech, spans, error) = await Said(ctx, style, lyrics.Text, lyrics.Segments);
                    if (speech is null) return error!;
                    var flat = VoicevoxSong.Spans(spans, lyrics, speech.Rate);
                    var moras = lyrics.Moras;
                    var consonants = new int[notes.Count];
                    for (int m = 0; m < moras.Count && m < flat.Count; m++)
                    {
                        if (moras[m].Consonant < 0) continue;
                        consonants[phonemes[moras[m].Consonant].Note] = (int)Math.Round((flat[m].VowelStart - flat[m].Start) / (double)speech.Rate * VoicevoxSong.FrameRate);
                    }
                    phonemes = VoicevoxSong.Phonemes(notes, consonants);
                }
                return Results.Json(new JsonObject
                {
                    ["f0"] = new JsonArray(VoicevoxSong.F0(notes, phonemes).Select(v => (JsonNode)v).ToArray()),
                    ["volume"] = new JsonArray(VoicevoxSong.Volume(phonemes).Select(v => (JsonNode)v).ToArray()),
                    ["phonemes"] = PhonemesJson(phonemes, notes),
                    ["volumeScale"] = 1.0,
                    ["outputSamplingRate"] = SampleRate,
                    ["outputStereo"] = false,
                });
            });

            static JsonArray PhonemesJson(IReadOnlyList<SongPhoneme> phonemes, IReadOnlyList<SongNote> notes) =>
                new(phonemes.Select(p => (JsonNode)new JsonObject
                {
                    ["phoneme"] = p.Phoneme,
                    ["frame_length"] = p.Frames,
                    ["note_id"] = notes[p.Note].Id?.DeepClone(),
                }).ToArray());

            // The pitch or the volume for the query's phonemes as they are now (the editor moved them).
            async Task<IResult> Again(HttpContext ctx, bool pitch)
            {
                if (StyleIdOf(ctx.Request) is int tid && teachers?.Find(tid) is { } teacher) return await Taught(ctx, teacher, pitch ? "/sing_frame_f0" : "/sing_frame_volume");
                if (songMode is null || StyleIdOf(ctx.Request) is not int id || FindSinger(id) is null) return Detail(404, "該当するスタイルが見つかりません。");
                try
                {
                    var body = await Body(ctx.Request) as JsonObject;
                    var notes = VoicevoxSong.ParseScore(body?["score"]);
                    var phonemes = VoicevoxSong.PhonemesOf((body?["frame_audio_query"] as JsonObject)?["phonemes"], notes);
                    var values = pitch ? VoicevoxSong.F0(notes, phonemes) : VoicevoxSong.Volume(phonemes);
                    return Results.Json(new JsonArray(values.Select(v => (JsonNode)v).ToArray()));
                }
                catch (ArgumentException ex)
                {
                    return Detail(422, ex.Message);
                }
            }
            app.MapPost("/sing_frame_f0", (Delegate)((HttpContext ctx) => Again(ctx, true)));
            app.MapPost("/sing_frame_volume", (Delegate)((HttpContext ctx) => Again(ctx, false)));

            app.MapPost("/frame_synthesis", async (HttpContext ctx) =>
            {
                if (songMode is null || StyleIdOf(ctx.Request) is not int id || FindSinger(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
                var clock = System.Diagnostics.Stopwatch.StartNew();
                var query = await Body(ctx.Request) as JsonObject;
                if (query is null) return Detail(422, "FrameAudioQuery を JSON で送ってください。");
                List<SongPhoneme> phonemes;
                double[] f0, volume;
                try
                {
                    phonemes = VoicevoxSong.ParsePhonemes(query["phonemes"]);
                    int frames = phonemes.Sum(p => p.Frames);
                    f0 = Numbers(query["f0"], "f0");
                    volume = Numbers(query["volume"], "volume");
                    if (f0.Length != frames || volume.Length != frames) throw new ArgumentException($"f0 と volume は音素の長さの合計（{frames} フレーム）と同じ数にしてください。");
                }
                catch (ArgumentException ex)
                {
                    return Detail(422, ex.Message);
                }
                double scale = query["volumeScale"] is JsonValue sv && sv.TryGetValue<double>(out var s) ? s : 1;
                double rateValue = query["outputSamplingRate"] is JsonValue rv && rv.TryGetValue<double>(out var rd) ? rd : SampleRate;
                bool stereo = query["outputStereo"] is JsonValue ov && ov.TryGetValue<bool>(out var st) && st;
                if (!double.IsFinite(scale) || scale < 0) return Detail(422, "volumeScale には 0 以上の数を指定してください。");
                if (rateValue != Math.Floor(rateValue) || !OutputSampleRates.Contains((int)Math.Clamp(rateValue, 0, int.MaxValue)))
                    return Detail(422, $"outputSamplingRate {rateValue.ToString(CultureInfo.InvariantCulture)} には対応していません（{string.Join(" / ", OutputSampleRates)} Hz）。");
                int outRate = (int)rateValue;

                var lyrics = VoicevoxSong.Lyrics(phonemes);
                string text = lyrics.Text;
                float[] mono;
                int rate = SampleRate;
                if (text.Length == 0)
                {
                    mono = new float[(int)Math.Round((double)phonemes.Sum(p => p.Frames) * rate / VoicevoxSong.FrameRate)];
                }
                else
                {
                    var (speech, segmentSpans, error) = await Said(ctx, style, text, lyrics.Segments);
                    if (speech is null) return error!;
                    rate = speech.Rate;
                    var spans = VoicevoxSong.Spans(segmentSpans, lyrics, rate);
                    mono = await Task.Run(() => VoicevoxSong.Render(speech.Audio, speech.Rate, speech.F0, spans, phonemes, lyrics.Moras, f0, volume));
                }
                for (int i = 0; i < mono.Length; i++) mono[i] = (float)(mono[i] * scale);
                if (outRate != rate)
                {
                    int length = (int)Math.Round((double)phonemes.Sum(p => p.Frames) * outRate / VoicevoxSong.FrameRate);
                    mono = AudioDsp.Resample(mono, rate, outRate);
                    if (mono.Length != length) Array.Resize(ref mono, length);
                }
                o.Log($"[voicevox] sing style={style.Id} ({style.Voice.Id} / {style.ModelId}) lyrics={text} audio={mono.Length / (double)outRate:F2}s took={clock.Elapsed.TotalSeconds:F2}s");
                return Results.File(Wav(stereo ? [mono, mono] : [mono], outRate), "audio/wav");
            });

            static double[] Numbers(JsonNode? node, string name)
            {
                if (node is not JsonArray array) throw new ArgumentException($"{name} を数の配列で送ってください。");
                var values = new double[array.Count];
                for (int i = 0; i < values.Length; i++)
                {
                    if (array[i] is not JsonValue v || !v.TryGetValue<double>(out values[i]) && !TryNumber(v, out values[i]) || !double.IsFinite(values[i]))
                        throw new ArgumentException($"{name} を数の配列で送ってください。");
                }
                return values;
            }

            static bool TryNumber(JsonValue v, out double value)
            {
                if (v.TryGetValue<int>(out int i)) { value = i; return true; }
                if (v.TryGetValue<long>(out long l)) { value = l; return true; }
                if (v.TryGetValue<float>(out float f)) { value = f; return true; }
                value = 0;
                return false;
            }
        }

        // POST /streaming_synthesis (manifest: streaming_synthesis; the styles are streaming_talk): the WAV of
        // /synthesis from start_offset seconds on, its exact length in the header and Content-Length, sent while the
        // model's decoder makes it. That needs the length before the first sample: it is known once the model has
        // sampled (before decoding), when the text is one piece and nothing is applied to the whole speech afterwards
        // (pitch, intonation, question rise, pauses) at the model's rate. Otherwise the speech is made whole first and
        // then sent. segment_length (the editor's latency setting) is not needed: each decoded piece goes out at once.
        app.MapPost("/streaming_synthesis", async (HttpContext ctx) =>
        {
            if (StyleIdOf(ctx.Request) is not int id || FindStyle(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
            JsonObject? query;
            try
            {
                query = await JsonNode.ParseAsync(ctx.Request.Body) as JsonObject;
            }
            catch (System.Text.Json.JsonException)
            {
                query = null;
            }
            if (query is null) return Detail(422, "AudioQuery を JSON で送ってください。");
            double offset = 0;
            if (ctx.Request.Query["start_offset"].ToString() is { Length: > 0 } so
                && (!double.TryParse(so, NumberStyles.Float, CultureInfo.InvariantCulture, out offset) || !double.IsFinite(offset) || offset < 0))
                return Detail(422, "start_offset には 0 以上の秒数を指定してください。");
            var (job, error) = await Plan(ctx, style, query);
            if (job is null) return error!;
            int channels = job.Stereo ? 2 : 1;

            // With mora editing the speech is kept (and edited as a whole): made, or taken, first.
            bool live = job.Engine is not null && job.Request is not null && job.Pieces.Count == 1 && job.OutputRate == SampleRate
                && job.Moras is null && !VoicevoxProsody.Changes(job.Prosody, job.Phrases);
            if (live)
            {
                using var stop = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted);
                var chunks = System.Threading.Channels.Channel.CreateUnbounded<AudioChunk>(new() { SingleReader = true });
                var req = job.Request!.Clone();
                req.CancellationToken = stop.Token;
                req.OnAudioChunk = c => chunks.Writer.TryWrite(c);
                var work = Task.Run(() => job.Engine!.Synthesize(req));
                _ = work.ContinueWith(t => { _ = t.Exception; chunks.Writer.TryComplete(); }, TaskScheduler.Default);
                if (await chunks.Reader.WaitToReadAsync(CancellationToken.None)
                    && chunks.Reader.TryPeek(out var head) && head.TotalSamples >= 0 && head.SampleRate == job.OutputRate)
                {
                    int rate = head.SampleRate;
                    long pre = (long)Math.Round(job.Pre * rate), post = (long)Math.Round(job.Post * rate);
                    long total = pre + head.TotalSamples + post;
                    long skip = (long)Math.Round(offset * rate);
                    if (skip >= total)
                    {
                        stop.Cancel();
                        return Detail(400, $"start_offset が音声の長さ（{total / (double)rate:F2} 秒）を超えています。");
                    }
                    var response = ctx.Response;
                    response.ContentType = "audio/wav";
                    response.ContentLength = 44 + (total - skip) * 2 * channels;
                    long position = 0;   // samples of the whole (silence included) passed so far
                    async Task Send(float[] samples, double gain)
                    {
                        long from = Math.Max(0, skip - position);
                        position += samples.Length;
                        if (from >= samples.Length) return;
                        var part = samples.AsSpan((int)from).ToArray();
                        if (gain != 1) for (int i = 0; i < part.Length; i++) part[i] = (float)(part[i] * gain);
                        await response.Body.WriteAsync(Pcm16(part, channels), ctx.RequestAborted);
                        await response.Body.FlushAsync(ctx.RequestAborted);
                    }
                    try
                    {
                        await response.Body.WriteAsync(WavFile.Pcm16Header(total - skip, channels, rate), ctx.RequestAborted);
                        await Send(new float[pre], 1);
                        long speech = 0;
                        await foreach (var chunk in chunks.Reader.ReadAllAsync(ctx.RequestAborted))
                        {
                            // Never more than promised, even if the runtime were to hand out more.
                            int n = (int)Math.Min(chunk.Samples.Length, head.TotalSamples - speech);
                            if (n <= 0) continue;
                            await Send(n == chunk.Samples.Length ? chunk.Samples : chunk.Samples[..n], job.Volume);
                            speech += n;
                        }
                        await work;
                        if (speech < head.TotalSamples) await Send(new float[head.TotalSamples - speech], 1);
                        await Send(new float[post], 1);
                        o.Log($"[voicevox] style={style.Id} ({style.Voice.Id} / {style.ModelId}) chars={job.Text.Length} " +
                              $"steps={job.Steps} audio={head.TotalSamples / (double)rate:F2}s took={job.Clock.Elapsed.TotalSeconds:F2}s (streamed from {offset:F2}s)");
                    }
                    catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
                    {
                    }
                    catch (Exception ex)
                    {
                        o.Log($"[voicevox] failed while streaming: {ex.Message}");
                        ctx.Abort();
                    }
                    return Results.Empty;
                }

                // The runtime did not stream (or not at the output rate): its result is the speech.
                SamplingResult whole;
                try
                {
                    whole = await work;
                }
                catch (Exception ex)
                {
                    return SynthesisError(ctx, ex);
                }
                var (finished, finishError) = Finish(job, whole.Audio, whole.SampleRate);
                return finishError ?? Partial(finished);
            }

            var (spoken, spokenRate, failed) = await Speech(ctx, job);
            if (failed is not null) return failed;
            var (mono, monoError) = Finish(job, spoken, spokenRate);
            return monoError ?? Partial(mono);

            IResult Partial(float[] mono)
            {
                long skip = (long)Math.Round(offset * job.OutputRate);
                if (skip >= mono.Length) return Detail(400, $"start_offset が音声の長さ（{mono.Length / (double)job.OutputRate:F2} 秒）を超えています。");
                var rest = mono[(int)skip..];
                return Results.File(Wav(job.Stereo ? [rest, rest] : [rest], job.OutputRate), "audio/wav");
            }
        });
    }

    /// <summary>Largest intonationScale / pauseLengthScale accepted (the editor's sliders end at 2).</summary>
    public const double MaxScale = 10;

    /// <summary>
    /// The pitch, intonation, question-rise and pause settings of a query; null when one is out of range.
    /// enable_interrogative_upspeak is a query parameter of the synthesis (VOICEVOX ENGINE's default: on).
    /// </summary>
    internal static VoicevoxProsodySettings? Prosody(HttpRequest r, JsonObject query, double speed)
    {
        static double Num(JsonNode? node, double fallback) =>
            node is JsonValue v && v.TryGetValue<double>(out var d) ? d : fallback;
        double pitch = Num(query["pitchScale"], 0), intonation = Num(query["intonationScale"], 1), pauseScale = Num(query["pauseLengthScale"], 1);
        double? pause = query["pauseLength"] is JsonValue pv && pv.TryGetValue<double>(out var p) ? p : null;
        if (!double.IsFinite(pitch) || pitch is < -1 or > 1) return null;
        if (!double.IsFinite(intonation) || intonation is < 0 or > MaxScale) return null;
        if (!double.IsFinite(pauseScale) || pauseScale is < 0 or > MaxScale) return null;
        if (pause is double pl && (!double.IsFinite(pl) || pl is < 0 or > MaxSilenceSeconds)) return null;
        bool upspeak = !r.Query["enable_interrogative_upspeak"].ToString().Equals("false", StringComparison.OrdinalIgnoreCase);
        return new VoicevoxProsodySettings
        {
            PitchScale = pitch,
            IntonationScale = intonation,
            InterrogativeUpspeak = upspeak,
            PauseLength = pause,
            PauseLengthScale = pauseScale,
            SpeedScale = speed,
        };
    }

    /// <summary>The settings page's address as the editor's browser reaches it (a wildcard host is this PC).</summary>
    internal static string SettingsUrl(string host, int port)
    {
        string h = host is "0.0.0.0" or "::" or "*" or "+" or "" ? "127.0.0.1" : host.Contains(':') ? $"[{host}]" : host;
        return $"http://{h}:{port.ToString(CultureInfo.InvariantCulture)}/setting";
    }

    private static readonly Lazy<string> SettingsHtml = new(() =>
    {
        using var stream = typeof(VoicevoxApi).Assembly.GetManifestResourceStream("voicevox/setting.html")
            ?? throw new InvalidOperationException("voicevox/setting.html is not embedded.");
        using var reader = new StreamReader(stream);
        return reader.ReadToEnd();
    });

    /// <summary>
    /// GET /setting: the settings page. GET /setting/values: the settings and the engine's state. POST
    /// /setting/values (JSON only, so a page of another site cannot send it as a form): change and save them.
    /// </summary>
    private static void MapSettings(WebApplication app, ServerOptions o, VoicevoxOptions vv,
        Func<IReadOnlyList<(string Id, ISpeechEngine Engine)>> models)
    {
        JsonObject State()
        {
            var store = vv.Settings;
            var current = store.Current;
            var main = models().FirstOrDefault();
            var notes = new JsonArray();
            foreach (var note in vv.StartupNotes) notes.Add(note);
            return new JsonObject
            {
                ["settings"] = current.ToJson(),
                ["running"] = store.Running.ToJson(),
                ["needs_restart"] = current.NeedsRestartFrom(store.Running),
                ["use_gpu"] = vv.UseGpu,
                ["devices"] = vv.SupportedDevices(),
                ["webgpu"] = vv.HasDiscreteWebGpu(),
                ["backend"] = main.Engine switch
                {
                    null => null,
                    PendingEngine { IsReady: false } pending => pending.Error is string error ? $"読み込みに失敗しました: {error}" : "読み込み中",
                    var e => e.Description,
                },
                ["settings_file"] = store.FilePath,
                ["load_error"] = store.LoadError,
                ["notes"] = notes,
                ["version"] = vv.EngineVersion,
            };
        }

        app.MapGet("/setting", () => Results.Content(SettingsHtml.Value, "text/html; charset=utf-8"));
        app.MapGet("/setting/values", () => Results.Json(State()));
        app.MapPost("/setting/values", async (HttpRequest r) =>
        {
            static IResult Fail(int status, string message) => Results.Json(new JsonObject { ["detail"] = message }, statusCode: status);
            if (!r.HasJsonContentType()) return Fail(415, "設定は JSON（Content-Type: application/json）で送ってください。");
            JsonObject? body;
            try
            {
                body = await JsonNode.ParseAsync(r.Body) as JsonObject;
            }
            catch (System.Text.Json.JsonException)
            {
                body = null;
            }
            if (body is null) return Fail(422, "設定を JSON のオブジェクトで送ってください。");
            VoicevoxSettings next;
            try
            {
                // The keys sent are merged into the settings as they are when this save gets the store's lock.
                next = vv.Settings.Update(current => VoicevoxSettings.FromJson(body, current));
            }
            catch (ArgumentException ex)
            {
                return Fail(422, ex.Message);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return Fail(500, $"設定を保存できませんでした: {ex.Message}");
            }
            o.Log($"[voicevox] settings saved: {next.ToJson().ToJsonString()}");
            return Results.Json(State());
        });
    }

    /// <summary>
    /// The user dictionary API. The editor calls it on every engine whatever the manifest says: it imports the merged
    /// dictionary at start-up and sends each change of a word to all of them.
    /// </summary>
    private static void MapUserDict(WebApplication app, VoicevoxUserDict dict, ServerOptions o)
    {
        static IResult Fail(int status, string message) => Results.Json(new JsonObject { ["detail"] = message }, statusCode: status);

        // surface, pronunciation, accent_type, word_type, priority (query); the error to answer, or null.
        static IResult? Word(HttpRequest r, out (string Surface, string Pronunciation, int Accent, string? Type, int? Priority) word)
        {
            word = default;
            string surface = r.Query["surface"].ToString(), pronunciation = r.Query["pronunciation"].ToString();
            if (surface.Length == 0 || pronunciation.Length == 0) return Fail(422, "surface と pronunciation を指定してください。");
            if (!int.TryParse(r.Query["accent_type"], NumberStyles.Integer, CultureInfo.InvariantCulture, out int accent))
                return Fail(422, "accent_type を整数で指定してください。");
            int? priority = null;
            if (r.Query["priority"].ToString() is { Length: > 0 } p)
            {
                if (!int.TryParse(p, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value)) return Fail(422, "priority を整数で指定してください。");
                priority = value;
            }
            string? type = r.Query["word_type"].ToString() is { Length: > 0 } t ? t : null;
            word = (surface, pronunciation, accent, type, priority);
            return null;
        }

        IResult Run(Func<IResult> action)
        {
            try
            {
                return action();
            }
            catch (ArgumentException ex)
            {
                return Fail(422, ex.Message);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                o.Log($"[voicevox] user dictionary could not be saved: {ex.Message}");
                return Fail(500, $"ユーザー辞書を保存できませんでした: {ex.Message}");
            }
        }

        app.MapGet("/user_dict", () => Results.Json(dict.Read()));
        app.MapPost("/user_dict_word", (HttpRequest r) =>
        {
            if (Word(r, out var w) is { } error) return error;
            return Run(() => Results.Json(dict.Add(w.Surface, w.Pronunciation, w.Accent, w.Type, w.Priority)));
        });
        app.MapPut("/user_dict_word/{id}", (string id, HttpRequest r) =>
        {
            if (Word(r, out var w) is { } error) return error;
            return Run(() => dict.Rewrite(id, w.Surface, w.Pronunciation, w.Accent, w.Type, w.Priority)
                ? Results.NoContent() : Fail(422, "UUIDに該当するワードが見つかりませんでした"));
        });
        app.MapDelete("/user_dict_word/{id}", (string id) =>
            Run(() => dict.Delete(id) ? Results.NoContent() : Fail(422, "IDに該当するワードが見つかりませんでした")));
        app.MapPost("/import_user_dict", async (HttpRequest r) =>
        {
            JsonObject? words;
            try
            {
                words = await JsonNode.ParseAsync(r.Body) as JsonObject;
            }
            catch (System.Text.Json.JsonException)
            {
                words = null;
            }
            if (words is null) return Fail(422, "辞書（UUID → 単語）を JSON のオブジェクトで送ってください。");
            bool overwrite = r.Query["override"].ToString().Equals("true", StringComparison.OrdinalIgnoreCase);
            return Run(() =>
            {
                dict.Import(words, overwrite);
                return Results.NoContent();
            });
        });
    }

    /// <summary>Mono samples as 16-bit PCM of <paramref name="channels"/> equal channels (no header).</summary>
    private static byte[] Pcm16(float[] mono, int channels)
    {
        if (channels == 1) return WavFile.ToPcm16Bytes(mono);
        var buf = new byte[mono.Length * 2 * channels];
        for (int i = 0; i < mono.Length; i++)
        {
            short v = WavFile.ToPcm16(mono[i]);
            for (int c = 0; c < channels; c++) System.Buffers.Binary.BinaryPrimitives.WriteInt16LittleEndian(buf.AsSpan((i * channels + c) * 2), v);
        }
        return buf;
    }

    private static byte[] Wav(float[][] channels, int sampleRate)
    {
        using var m = new MemoryStream();
        WavFile.WritePcm16(m, channels, sampleRate);
        return m.ToArray();
    }

    /// <summary>The voice's picture: voices/&lt;id&gt;.png when there is one, else a generated icon.</summary>
    internal static byte[] Picture(string voicesDir, VoiceSpec voice)
    {
        var custom = Path.Combine(voicesDir, voice.Id + ".png");
        if (File.Exists(custom))
        {
            try
            {
                return File.ReadAllBytes(custom);
            }
            catch (IOException)
            {
            }
        }
        return PngImage.VoiceIcon((uint)VoicevoxCatalog.StableId(voice.Id) * 2654435761u);
    }

    /// <summary>The voice's first reference clip as the sample to listen to (when it is a WAV of at most 3 MB).</summary>
    internal static byte[]? VoiceSample(VoiceSpec voice)
    {
        var wav = voice.RefWavs.FirstOrDefault();
        if (wav is null || !File.Exists(wav) || new FileInfo(wav).Length > 3 * 1024 * 1024) return null;
        try
        {
            return File.ReadAllBytes(wav);
        }
        catch (IOException)
        {
            return null;
        }
    }

    private static IEnumerable<string> VoiceSamples(VoiceSpec voice) =>
        VoiceSample(voice) is { } bytes ? [Convert.ToBase64String(bytes)] : [];

    private static string Policy(VoiceSpec voice)
    {
        string source = voice.RefWavs.Count > 0 ? string.Join("、", voice.RefWavs.Select(Path.GetFileName))
            : voice.RefEmbed is not null ? Path.GetFileName(voice.RefEmbed)
            : string.Join("、", voice.RefLatents.Select(Path.GetFileName));
        return $"""
            # {voice.Id}

            Irodori-TTS（Aratako 氏、MIT License）が、声フォルダの参照音声（{source}）の声を真似て読み上げます。
            この話者は、Irodori-TTS-csharp の VOICEVOX 互換エンジンが声フォルダのファイルから作ったもので、
            VOICEVOX の公式キャラクターではありません。

            ## 利用上の注意

            - 参照音声の声の権利は、その声の持ち主にあります。本人の許可なく他人の声を参照音声に使わないでください。
            - 生成した音声を、本人へのなりすまし、詐欺、誤解を招く目的に使わないでください。
            - 合成音声であることを、必要に応じて明示してください。
            - 配布物に入っている「女声1〜6」「男声1〜4」は、参照音声なしで生成した声を参照音声にしたもので、実在の人物の声ではありません。

            モデルの利用条件は、各モデル（Aratako/Irodori-TTS-* と Aratako/Semantic-DACVAE-Japanese-32dim）のモデルカードに従います。
            """;
    }
}

/// <summary>A synthesis that failed, with the answer to give for it.</summary>
internal sealed class RenderFailed(IResult result) : Exception("The synthesis failed.")
{
    public IResult Result { get; } = result;
}
