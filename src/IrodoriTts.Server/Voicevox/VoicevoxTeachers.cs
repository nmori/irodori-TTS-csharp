using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace IrodoriTts.Server.Voicevox;

/// <summary>
/// A singing teacher of the VOICEVOX ENGINE beside this engine, offered here as a teacher-only style
/// (<c>singing_teacher</c>): <see cref="Id"/> here, <see cref="RemoteId"/> there.
/// </summary>
public sealed record VoicevoxTeacher(int Id, int RemoteId, string StyleName, string SpeakerUuid, string RemoteSpeakerUuid,
    string RemoteName, string? RemotePolicy);

/// <summary>
/// The singing teachers of the VOICEVOX ENGINE that runs beside this engine (settings song_teacher, by default
/// http://127.0.0.1:50021, the editor's own engine). The editor asks a track's singer's engine for the singing's query,
/// with a teacher style of that same engine, so VOICEVOX's teachers cannot teach this engine's singers directly. This
/// engine lists them as its own teacher-only styles and passes their requests on: the lengths, pitch and volume come
/// from VOICEVOX's model, trained on singing; the voice from this engine's singer (/frame_synthesis takes any query).
/// The teachers last seen are kept in a file, so they are listed even when VOICEVOX ENGINE is not up yet.
/// </summary>
public sealed class VoicevoxTeachers
{
    /// <summary>
    /// VOICEVOX's volume (the singing's RMS) that is 1 here (the speech as said): a teacher sings about 0.03 (low) to
    /// 0.08 (high) for its own voice, so a fixed scale keeps its dynamics.
    /// </summary>
    public const double VolumeReference = 0.07;

    /// <summary>How long /singers waits for VOICEVOX ENGINE before listing the teachers last seen.</summary>
    public static readonly TimeSpan ListTimeout = TimeSpan.FromSeconds(3);

    /// <summary>How long a teacher's query may take.</summary>
    public static readonly TimeSpan QueryTimeout = TimeSpan.FromSeconds(60);

    /// <summary>
    /// Sent with every request to VOICEVOX ENGINE. An engine that receives it (this one, when the URL leads back to
    /// it) lists no teachers, so a URL that loops does not ask itself again and again.
    /// </summary>
    public const string LookupHeader = "X-Irodori-Teacher-Lookup";

    private readonly HttpClient _http;
    private readonly string? _file;
    private readonly object _gate = new();
    private IReadOnlyList<VoicevoxTeacher> _known;

    /// <summary>The VOICEVOX ENGINE (no trailing slash).</summary>
    public string Url { get; }

    public VoicevoxTeachers(string url, string? file, HttpMessageHandler? handler = null)
    {
        Url = url.TrimEnd('/');
        _file = file;
        // No redirects: the scores go to the URL of this PC only, not wherever it points them to.
        _http = new HttpClient(handler ?? new SocketsHttpHandler { AllowAutoRedirect = false, UseProxy = false });
        _http.Timeout = Timeout.InfiniteTimeSpan;
        _http.DefaultRequestHeaders.Add(LookupHeader, "1");
        _known = Load(file);
    }

    /// <summary>The teachers last seen (from the file until VOICEVOX ENGINE answers).</summary>
    public IReadOnlyList<VoicevoxTeacher> Known
    {
        get
        {
            lock (_gate) return _known;
        }
    }

    public VoicevoxTeacher? Find(int id) => Known.FirstOrDefault(t => t.Id == id);

    public VoicevoxTeacher? FindSpeaker(string uuid) => Known.FirstOrDefault(t => t.SpeakerUuid.Equals(uuid, StringComparison.OrdinalIgnoreCase));

    /// <summary>Ask VOICEVOX ENGINE for its teachers; when it does not answer, the ones last seen.</summary>
    public async Task<IReadOnlyList<VoicevoxTeacher>> RefreshAsync(CancellationToken ct = default)
    {
        try
        {
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(ListTimeout);
            if (JsonNode.Parse(await _http.GetStringAsync(Url + "/singers", cts.Token)) is not JsonArray singers) return Known;
            var list = new List<VoicevoxTeacher>();
            foreach (var singer in singers.OfType<JsonObject>())
            {
                if (singer["speaker_uuid"]?.GetValue<string>() is not { Length: > 0 } uuid || singer["styles"] is not JsonArray styles) continue;
                string name = singer["name"]?.GetValue<string>() ?? uuid;
                var teaching = styles.OfType<JsonObject>()
                    .Where(st => st["type"]?.GetValue<string>() is "sing" or "singing_teacher" && st["id"] is JsonValue v && v.TryGetValue<int>(out _))
                    .ToList();
                if (teaching.Count == 0) continue;
                // When the terms cannot be fetched now, the ones last seen.
                string? policy = await PolicyAsync(uuid, cts.Token)
                    ?? Known.FirstOrDefault(t => t.RemoteSpeakerUuid == uuid && t.RemotePolicy is not null)?.RemotePolicy;
                foreach (var st in teaching)
                {
                    int remote = st["id"]!.GetValue<int>();
                    list.Add(new VoicevoxTeacher(VoicevoxCatalog.StableId("voicevox-teacher\0" + remote), remote,
                        st["name"]?.GetValue<string>() ?? remote.ToString(System.Globalization.CultureInfo.InvariantCulture),
                        VoicevoxCatalog.NameUuid("teacher/" + uuid), uuid, name, policy));
                }
            }
            // Kept and written together, so two lookups at once leave the file as the list in memory.
            lock (_gate)
            {
                _known = list;
                Save(list);
            }
            return list;
        }
        catch (Exception ex) when (ex is HttpRequestException or OperationCanceledException or JsonException or InvalidOperationException or FormatException)
        {
            return Known;
        }
    }

    private async Task<string?> PolicyAsync(string uuid, CancellationToken ct)
    {
        try
        {
            var info = JsonNode.Parse(await _http.GetStringAsync($"{Url}/singer_info?speaker_uuid={Uri.EscapeDataString(uuid)}&resource_format=url", ct));
            return info?["policy"]?.GetValue<string>();
        }
        catch (Exception ex) when (ex is HttpRequestException or JsonException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>
    /// Pass a request on to the teacher (<paramref name="path"/> is /sing_frame_audio_query, /sing_frame_f0 or
    /// /sing_frame_volume): VOICEVOX ENGINE's answer and its status, or 503 when it cannot be reached.
    /// </summary>
    public async Task<(int Status, JsonNode? Body)> PostAsync(string path, VoicevoxTeacher teacher, JsonNode? body, CancellationToken ct)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(QueryTimeout);
        try
        {
            using var content = new StringContent(body?.ToJsonString() ?? "null", Encoding.UTF8, "application/json");
            using var response = await _http.PostAsync($"{Url}{path}?speaker={teacher.RemoteId}", content, cts.Token);
            string text = await response.Content.ReadAsStringAsync(cts.Token);
            JsonNode? json;
            try
            {
                json = JsonNode.Parse(text);
            }
            catch (JsonException)
            {
                json = new JsonObject { ["detail"] = $"VOICEVOX ENGINE の答えを読めませんでした（HTTP {(int)response.StatusCode}）。" };
            }
            return ((int)response.StatusCode, json);
        }
        catch (Exception ex) when (ex is HttpRequestException || (ex is OperationCanceledException && !ct.IsCancellationRequested))
        {
            return ((int)HttpStatusCode.ServiceUnavailable, new JsonObject
            {
                ["detail"] = $"VOICEVOX ENGINE（{Url}）に接続できません。VOICEVOX を起動してから、もう一度試してください（歌い方「{teacher.RemoteName}（{teacher.StyleName}）」は VOICEVOX ENGINE で作ります）。",
            });
        }
    }

    /// <summary>The teacher's volume on this engine's scale (1: the speech as said).</summary>
    public static JsonArray Volume(JsonArray volume) =>
        new(volume.Select(v => (JsonNode)(v is JsonValue n && n.TryGetValue<double>(out var x) ? x / VolumeReference : 0)).ToArray());

    /// <summary>The terms shown for the teacher: what it is, then VOICEVOX's terms of the character.</summary>
    public string Policy(VoicevoxTeacher teacher) => $"""
        # {teacher.RemoteName}（VOICEVOX の歌い方）

        この歌い方は、VOICEVOX ENGINE（{Url}）の「{teacher.RemoteName}（{teacher.StyleName}）」のモデルで、楽譜から音素の長さ・音の高さ・音量を作ります。
        歌声は、トラックの歌手（Irodori-TTS の声）のものです。VOICEVOX を起動していないときは使えません。

        ## {teacher.RemoteName} の利用規約（VOICEVOX ENGINE から）

        {teacher.RemotePolicy ?? "VOICEVOX のエディタの「ヘルプ」から、キャラクターの利用規約を確かめてください。"}
        """;

    private static IReadOnlyList<VoicevoxTeacher> Load(string? file)
    {
        if (file is null || !File.Exists(file)) return [];
        try
        {
            return JsonSerializer.Deserialize<List<VoicevoxTeacher>>(File.ReadAllText(file)) ?? [];
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or NotSupportedException)
        {
            return [];
        }
    }

    private void Save(IReadOnlyList<VoicevoxTeacher> list)
    {
        if (_file is null) return;
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(_file))!);
            string temp = _file + ".tmp";
            File.WriteAllText(temp, JsonSerializer.Serialize(list));
            File.Move(temp, _file, overwrite: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
        }
    }
}
