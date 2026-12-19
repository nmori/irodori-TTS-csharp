using System.IO.Compression;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using IrodoriTts.Audio;

namespace IrodoriTts.Server.Voicevox;

/// <summary>An installed voice library: its vvlib manifest's name and version, and the files it put in the voices folder.</summary>
internal sealed record VoicevoxLibrary(string Uuid, string Name, string Version, long Bytes, IReadOnlyList<string> Files)
{
    /// <summary>The voices the library brought (its .wav / .speaker.safetensors files, named after them).</summary>
    public IEnumerable<string> VoiceIds => Files.Where(VoicevoxLibraries.IsVoiceFile).Select(VoicevoxLibraries.VoiceIdOf);
}

/// <summary>A library could not be installed or removed: the HTTP status and the message for the editor.</summary>
internal sealed class VoicevoxLibraryException(int status, string message) : Exception(message)
{
    public int Status { get; } = status;
}

/// <summary>
/// VOICEVOX's voice libraries (manifest: manage_library), as voice packs: a library is a ZIP (.vvlib) with a
/// <c>vvlib_manifest.json</c> naming this engine and, at its top, voice files (<c>*.wav</c>,
/// <c>*.speaker.safetensors</c>) and their pictures (<c>*.png</c>). Installing puts them in the voices folder,
/// where they are voices like any other; removing takes them out again. What each library installed is kept in
/// <c>.libraries/&lt;uuid&gt;.json</c> in the voices folder. Files of the folder that a library did not bring are
/// never replaced or removed.
/// </summary>
/// <remarks>
/// VOICEVOX ENGINE installs only the libraries of its download list; there is no such list here (the editor has no
/// screen for libraries either), so any library made for this engine installs, sent to POST /install_library.
/// </remarks>
internal sealed partial class VoicevoxLibraries(string voicesDir, string engineUuid, string engineName)
{
    /// <summary>The newest vvlib manifest_version understood (that of VOICEVOX ENGINE's example library).</summary>
    public const string SupportedManifestVersion = "0.15.0";

    /// <summary>The most a library may hold, unpacked.</summary>
    public const long MaxBytes = 1L << 30;

    /// <summary>The most its vvlib_manifest.json may hold, unpacked (it is a few short fields).</summary>
    public const int MaxManifestBytes = 1 << 20;

    private const string SpeakerSuffix = ".speaker.safetensors";
    private readonly Lock _lock = new();
    private string RecordDir => Path.Combine(voicesDir, ".libraries");

    public static bool IsVoiceFile(string name) =>
        name.EndsWith(".wav", StringComparison.OrdinalIgnoreCase) || name.EndsWith(SpeakerSuffix, StringComparison.OrdinalIgnoreCase);

    public static string VoiceIdOf(string name) =>
        name.EndsWith(SpeakerSuffix, StringComparison.OrdinalIgnoreCase) ? name[..^SpeakerSuffix.Length] : Path.GetFileNameWithoutExtension(name);

    private static bool IsPicture(string name) => name.EndsWith(".png", StringComparison.OrdinalIgnoreCase);

    /// <summary>The installed libraries, by UUID.</summary>
    public IReadOnlyList<VoicevoxLibrary> List()
    {
        lock (_lock)
        {
            return Records().Values.OrderBy(l => l.Name, StringComparer.Ordinal).ToList();
        }
    }

    /// <summary>
    /// Install the library <paramref name="uuid"/> from its ZIP (a newer version replaces the files of the older).
    /// </summary>
    /// <exception cref="VoicevoxLibraryException">
    /// 422 for a file that is not such a library, or not for this engine; 500 when its files could not be put in (the
    /// voices folder is then left as it was).
    /// </exception>
    public VoicevoxLibrary Install(string uuid, Stream zip)
    {
        if (!Guid.TryParse(uuid, out var id)) throw new VoicevoxLibraryException(422, $"音声ライブラリの ID が不正です: {uuid}");
        uuid = id.ToString();
        ZipArchive archive;
        try
        {
            archive = new ZipArchive(zip, ZipArchiveMode.Read);
        }
        catch (InvalidDataException)
        {
            throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} は不正なファイル形式です。");
        }
        using (archive)
        {
            var manifest = ReadManifest(archive, uuid);
            var entries = archive.Entries.Where(e => !e.FullName.EndsWith('/') && e.FullName != "vvlib_manifest.json").ToList();
            foreach (var e in entries)
            {
                if (e.FullName.Contains('/') || e.FullName.Contains('\\') || e.Name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || e.Name.StartsWith('.'))
                    throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} のファイルはフォルダーに入れず、ZIP の一番上に置いてください: {e.FullName}");
                if (!IsVoiceFile(e.Name) && !IsPicture(e.Name))
                    throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} に使えないファイルがあります（.wav、.speaker.safetensors、.png のみ）: {e.Name}");
            }
            if (!entries.Any(e => IsVoiceFile(e.Name))) throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} に声のファイルがありません。");
            if (entries.GroupBy(e => e.Name, StringComparer.OrdinalIgnoreCase).FirstOrDefault(g => g.Count() > 1) is { } twice)
                throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} に同じ名前のファイルが 2 つあります: {twice.Key}");
            if (entries.GroupBy(e => IsVoiceFile(e.Name) ? VoiceIdOf(e.Name) : e.Name, StringComparer.OrdinalIgnoreCase).FirstOrDefault(g => g.Count() > 1) is { } sameVoice)
                throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} に同じ名前の声が 2 つあります: {sameVoice.Key}");
            if (entries.Sum(e => e.Length) > MaxBytes) throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} が大きすぎます。");

            lock (_lock)
            {
                var records = Records();
                records.TryGetValue(uuid, out var previous);
                var own = previous?.Files.ToHashSet(StringComparer.OrdinalIgnoreCase) ?? [];
                var ownVoices = previous?.VoiceIds.ToHashSet(StringComparer.OrdinalIgnoreCase) ?? [];
                var others = records.Values.Where(l => l.Uuid != uuid).SelectMany(l => l.Files).ToHashSet(StringComparer.OrdinalIgnoreCase);
                var existing = Directory.EnumerateFiles(voicesDir).Select(Path.GetFileName).OfType<string>().ToList();
                var configured = ConfiguredVoiceIds();
                foreach (var e in entries)
                {
                    // A voice is its file's stem, whatever its kind (as VoiceStore lists them): alice.wav, alice.pt and
                    // alice.speaker.safetensors are one voice.
                    bool taken = IsVoiceFile(e.Name)
                        ? existing.Any(f => VoiceStore.IsSupportedFile(f) && VoiceIdOf(f).Equals(VoiceIdOf(e.Name), StringComparison.OrdinalIgnoreCase) && !own.Contains(f))
                        : existing.Contains(e.Name, StringComparer.OrdinalIgnoreCase) && !own.Contains(e.Name);
                    if (taken || others.Contains(e.Name))
                        throw new VoicevoxLibraryException(422, $"声フォルダーに同じ名前のファイルがすでにあります: {e.Name}");
                    // voices.json overrides the folder's files: a voice it defines would hide the library's.
                    if (IsVoiceFile(e.Name) && configured.Contains(VoiceIdOf(e.Name)) && !ownVoices.Contains(VoiceIdOf(e.Name)))
                        throw new VoicevoxLibraryException(422, $"voices.json に同じ名前の声がすでにあります: {VoiceIdOf(e.Name)}");
                }

                // Unpacked beside the voices first (and the WAVs checked), then moved in.
                string staging = Path.Combine(RecordDir, uuid + ".tmp");
                // The previous version's files, kept until the new one is in (entries never start with '.').
                string setAside = Path.Combine(staging, ".previous");
                if (Directory.Exists(staging)) Directory.Delete(staging, recursive: true);
                Directory.CreateDirectory(setAside);
                bool committed = false;
                try
                {
                    long bytes = 0;
                    foreach (var e in entries)
                    {
                        string path = Path.Combine(staging, e.Name);
                        try
                        {
                            using var input = e.Open();
                            using var output = File.Create(path);
                            bytes += CopyAtMost(input, output, MaxBytes - bytes, $"音声ライブラリ {uuid} が大きすぎます。");
                        }
                        catch (InvalidDataException)
                        {
                            throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} のファイルを展開できません: {e.Name}");
                        }
                        if (e.Name.EndsWith(".wav", StringComparison.OrdinalIgnoreCase)) CheckWav(path, uuid, e.Name);
                    }
                    var library = new VoicevoxLibrary(uuid, manifest.Name, manifest.Version, bytes, entries.Select(e => e.Name).ToList());
                    Commit(library, previous?.Files ?? [], staging, setAside);
                    committed = true;
                    return library;
                }
                finally
                {
                    // Kept after a failure that could not put a previous file back. Once committed, the request has
                    // succeeded whether or not this goes.
                    try
                    {
                        if (committed || !Directory.EnumerateFileSystemEntries(setAside).Any()) Directory.Delete(staging, recursive: true);
                    }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                    {
                    }
                }
            }
        }
    }

    /// <summary>
    /// Put the library in: the previous version's files (by their exact names) are moved aside, the new ones moved
    /// in, and the record written. If any step fails, what was done is undone, the previous record left as it was.
    /// </summary>
    private void Commit(VoicevoxLibrary library, IReadOnlyList<string> previousFiles, string staging, string setAside)
    {
        var movedAside = new List<string>();
        var placed = new List<string>();
        try
        {
            foreach (var old in previousFiles)
            {
                string path = Path.Combine(voicesDir, old);
                if (!File.Exists(path)) continue;
                File.Move(path, Path.Combine(setAside, old));
                movedAside.Add(old);
            }
            // Never over a file: one that appeared since the check is not the library's.
            foreach (var name in library.Files)
            {
                File.Move(Path.Combine(staging, name), Path.Combine(voicesDir, name));
                placed.Add(name);
            }
            WriteRecord(library);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            foreach (var name in placed) Try(() => File.Delete(Path.Combine(voicesDir, name)));
            foreach (var old in movedAside) Try(() => File.Move(Path.Combine(setAside, old), Path.Combine(voicesDir, old)));
            throw new VoicevoxLibraryException(500, $"音声ライブラリ {library.Uuid} のインストールに失敗しました: {ex.Message}");
        }

        static void Try(Action undo)
        {
            try
            {
                undo();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
            }
        }
    }

    /// <summary>The voice IDs voices.json defines (none when it is missing or cannot be read).</summary>
    private HashSet<string> ConfiguredVoiceIds()
    {
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            if (JsonNode.Parse(File.ReadAllText(Path.Combine(voicesDir, "voices.json"))) is JsonObject map)
                foreach (var (id, _) in map) ids.Add(id);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Text.Json.JsonException or InvalidOperationException or ArgumentException)
        {
            // As VoiceStore: a map that cannot be read defines no voices.
        }
        return ids;
    }

    /// <summary>Remove the library's files from the voices folder.</summary>
    /// <exception cref="VoicevoxLibraryException">404 when it is not installed.</exception>
    public void Uninstall(string uuid)
    {
        uuid = Guid.TryParse(uuid, out var id) ? id.ToString() : uuid;
        lock (_lock)
        {
            if (!Records().TryGetValue(uuid, out var library))
                throw new VoicevoxLibraryException(404, $"音声ライブラリ {uuid} はインストールされていません。");
            try
            {
                foreach (var file in library.Files) File.Delete(Path.Combine(voicesDir, file));
                File.Delete(Path.Combine(RecordDir, uuid + ".json"));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                throw new VoicevoxLibraryException(500, $"音声ライブラリ {uuid} の削除に失敗しました: {ex.Message}");
            }
        }
    }

    private (string Name, string Version) ReadManifest(ZipArchive archive, string uuid)
    {
        var entry = archive.GetEntry("vvlib_manifest.json")
            ?? throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} にvvlib_manifest.jsonが存在しません。");
        // Bounded before it is unpacked, by its declared size and by what is read: the size in the ZIP may lie.
        string tooLarge = $"音声ライブラリ {uuid} のvvlib_manifest.jsonが大きすぎます。";
        if (entry.Length > MaxManifestBytes) throw new VoicevoxLibraryException(422, tooLarge);
        JsonObject manifest;
        try
        {
            using var buffer = new MemoryStream();
            using (var s = entry.Open()) CopyAtMost(s, buffer, MaxManifestBytes, tooLarge);
            buffer.Position = 0;
            manifest = JsonNode.Parse(buffer) as JsonObject ?? throw new FormatException();
        }
        catch (Exception ex) when (ex is System.Text.Json.JsonException or FormatException or InvalidDataException)
        {
            throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} のvvlib_manifest.jsonは不正です。");
        }
        string Field(string key) => manifest[key] is JsonValue v && v.TryGetValue<string>(out var text) ? text
            : throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} のvvlib_manifest.jsonが不正な形式です（{key}）。");
        string manifestVersion = Field("manifest_version"), name = Field("name"), version = Field("version"), libraryUuid = Field("uuid");
        Field("brand_name");
        Field("engine_name");
        string libraryEngine = Field("engine_uuid");
        if (!SemVer().IsMatch(version)) throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} のversion形式が不正です。");
        if (!SemVer().IsMatch(manifestVersion)) throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} のmanifest_version形式が不正です。");
        if (Compare(manifestVersion, SupportedManifestVersion) > 0) throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} は未対応です。");
        if (!libraryEngine.Equals(engineUuid, StringComparison.OrdinalIgnoreCase))
            throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} は{engineName}向けではありません。");
        if (!Guid.TryParse(libraryUuid, out var id) || id.ToString() != uuid)
            throw new VoicevoxLibraryException(422, $"音声ライブラリの ID {uuid} が vvlib_manifest.json の uuid（{libraryUuid}）と違います。");
        return (name, version);
    }

    private static long CopyAtMost(Stream input, Stream output, long limit, string tooLarge)
    {
        var buffer = new byte[81920];
        long total = 0;
        int n;
        while ((n = input.Read(buffer)) > 0)
        {
            total += n;
            if (total > limit) throw new VoicevoxLibraryException(422, tooLarge);
            output.Write(buffer, 0, n);
        }
        return total;
    }

    private static void CheckWav(string path, string uuid, string name)
    {
        try
        {
            using var s = File.OpenRead(path);
            if (WavFile.Read(s).Length == 0) throw new InvalidDataException("empty");
        }
        catch (Exception ex) when (ex is InvalidDataException or NotSupportedException or EndOfStreamException or ArgumentException)
        {
            throw new VoicevoxLibraryException(422, $"音声ライブラリ {uuid} の WAV を読めません: {name}");
        }
    }

    private Dictionary<string, VoicevoxLibrary> Records()
    {
        var result = new Dictionary<string, VoicevoxLibrary>(StringComparer.OrdinalIgnoreCase);
        if (!Directory.Exists(RecordDir)) return result;
        foreach (var file in Directory.EnumerateFiles(RecordDir, "*.json"))
        {
            try
            {
                var o = JsonNode.Parse(File.ReadAllText(file))!.AsObject();
                var library = new VoicevoxLibrary((string)o["uuid"]!, (string)o["name"]!, (string)o["version"]!, (long)o["bytes"]!,
                    o["files"]!.AsArray().Select(x => (string)x!).ToList());
                result[library.Uuid] = library;
            }
            catch (Exception ex) when (ex is IOException or System.Text.Json.JsonException or InvalidOperationException or NullReferenceException or FormatException)
            {
                // A record that cannot be read is left alone (its files stay ordinary voices).
            }
        }
        return result;
    }

    private void WriteRecord(VoicevoxLibrary library)
    {
        Directory.CreateDirectory(RecordDir);
        var json = new JsonObject
        {
            ["uuid"] = library.Uuid,
            ["name"] = library.Name,
            ["version"] = library.Version,
            ["bytes"] = library.Bytes,
            ["files"] = new JsonArray(library.Files.Select(f => (JsonNode)f).ToArray()),
        };
        string path = Path.Combine(RecordDir, library.Uuid + ".json");
        File.WriteAllText(path + ".tmp", json.ToJsonString());
        File.Move(path + ".tmp", path, overwrite: true);
    }

    /// <summary>Semantic versions by major, minor and patch (pre-release and build parts are not ordered).</summary>
    private static int Compare(string a, string b)
    {
        static int[] Parts(string v) => SemVer().Match(v) is var m ? [int.Parse(m.Groups[1].Value), int.Parse(m.Groups[2].Value), int.Parse(m.Groups[3].Value)] : [];
        var (x, y) = (Parts(a), Parts(b));
        for (int i = 0; i < 3; i++) if (x[i] != y[i]) return x[i].CompareTo(y[i]);
        return 0;
    }

    [GeneratedRegex(@"^(0|[1-9]\d{0,8})\.(0|[1-9]\d{0,8})\.(0|[1-9]\d{0,8})(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")]
    private static partial Regex SemVer();
}
