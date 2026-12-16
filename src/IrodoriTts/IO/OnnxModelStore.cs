using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace IrodoriTts.IO;

/// <summary>Where an ONNX model install stands (shown by the server's /health).</summary>
public sealed record OnnxModelStatus(
    string State, string? Version = null, long Downloaded = 0, long Total = 0, string? Directory = null, string? Error = null)
{
    public JsonObject ToJson() => new()
    {
        ["state"] = State,
        ["version"] = Version,
        ["downloaded_bytes"] = Downloaded,
        ["total_bytes"] = Total,
        ["directory"] = Directory,
        ["error"] = Error,
    };
}

/// <summary>
/// Downloads and keeps an ONNX model folder (<c>tools/onnx_export/export_onnx.py</c> output) published as a Hugging
/// Face model repository (<c>tools/onnx_export/publish_onnx_hf.py</c>).
/// <para>
/// A version is a commit of the repository: the branch (or tag) is resolved to its commit, and every file is
/// fetched from that commit and checked against the hash the Hub lists for it (SHA-256 of large files, the git
/// blob id of the others). A file that an installed version already has with the same hash is copied from it
/// rather than downloaded, so an update fetches only the files that changed. A <see cref="FileSelector"/> limits
/// an install to the files the engine opens on this device; files a later selection needs are added to it.
/// </para>
/// <para>
/// Layout under the store root: <c>&lt;owner&gt;--&lt;name&gt;\&lt;commit&gt;\&lt;name&gt;\…</c> plus
/// <c>&lt;commit&gt;\.complete</c> (written last), <c>&lt;commit&gt;\.files.json</c> (the hashes) and
/// <c>&lt;commit&gt;\.revisions</c> (the branch / tag names it was installed for, one a line). While
/// installing, files arrive in <c>&lt;commit&gt;.download</c> (an interrupted run resumes them) and are moved into
/// <c>&lt;commit&gt;.staging</c> once checked, which is renamed at the end. Installing and removing versions
/// happen under the store's <c>.lock</c>, so only one process changes the store at a time.
/// </para>
/// </summary>
public static partial class OnnxModelStore
{
    public const string DefaultRepo = "mikasa0231/Irodori-TTS-v4.1-Small-MF-ONNX";
    public const string DefaultRevision = "main";
    private const string CompleteMarker = ".complete";
    private const string FileList = ".files.json";
    private const string RevisionList = ".revisions";

    /// <summary>The store folder of the ZIP-based installs (GitHub release, before 2026-12-15): reused, then removed.</summary>
    private const string LegacyStoreId = "irodori-v4.1-small-mf";

    /// <summary>The Hub's address (<c>HF_ENDPOINT</c>, as huggingface_hub). Tests point it at a local server.</summary>
    internal static string Endpoint { get; set; } =
        (Environment.GetEnvironmentVariable("HF_ENDPOINT") is { Length: > 0 } e ? e : "https://huggingface.co").TrimEnd('/');

    /// <summary>Wait before retrying a download (attempt 1, 2, ...). Tests set it to zero.</summary>
    internal static Func<int, TimeSpan>? RetryDelay { get; set; }

    private static readonly HttpClient Http = CreateHttpClient();

    private static HttpClient CreateHttpClient()
    {
        var http = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        var version = typeof(OnnxModelStore).Assembly.GetName().Version ?? new Version(0, 0);
        http.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("irodori-tts-csharp", version.ToString()));
        return http;
    }

    /// <summary>
    /// <c>%IRODORI_TTS_CACHE%\onnx</c>, else <c>%LOCALAPPDATA%\IrodoriTts\onnx</c> (next to the CUDA build of LibTorch).
    /// Null when there is no per-user folder.
    /// </summary>
    public static string? DefaultRoot
    {
        get
        {
            var env = Environment.GetEnvironmentVariable("IRODORI_TTS_CACHE");
            if (!string.IsNullOrWhiteSpace(env) && Path.IsPathFullyQualified(env.Trim()))
            {
                return Path.Combine(env.Trim(), "onnx");
            }
            var local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            return Path.IsPathFullyQualified(local) ? Path.Combine(local, "IrodoriTts", "onnx") : null;
        }
    }

    [GeneratedRegex(@"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]
    private static partial Regex SafeName();

    [GeneratedRegex(@"^[0-9a-f]{40}$")]
    private static partial Regex CommitId();

    /// <summary>One file of a version: its path in the repository (with '/'), size and the hash to check.</summary>
    public sealed record ModelFile(string Path, long Bytes, string Hash, bool Sha256);

    /// <summary>A version of a model repository: its commit and files.</summary>
    public sealed record ModelVersion(string Repo, string Commit, IReadOnlyList<ModelFile> Files)
    {
        /// <summary>The model folder's name: the repository's name.</summary>
        public string Folder => Repo[(Repo.IndexOf('/') + 1)..];

        public long Bytes => Files.Sum(f => f.Bytes);

        public string ShortCommit => Commit[..12];
    }

    /// <summary>The store folder of <paramref name="repo"/> (<c>owner--name</c>), checked to be a plain name.</summary>
    public static string StoreId(string repo)
    {
        var parts = repo.Split('/');
        if (parts.Length != 2 || !parts.All(p => SafeName().IsMatch(p)))
        {
            throw new ArgumentException($"Expected a Hugging Face repository as owner/name, got '{repo}'.");
        }
        return parts[0] + "--" + parts[1];
    }

    /// <summary>
    /// Parse the Hub's answer to <c>/api/models/&lt;repo&gt;/revision/&lt;rev&gt;?blobs=true</c>. The repository's own
    /// <c>.gitattributes</c> is left out. Paths are checked to stay inside the model folder.
    /// </summary>
    internal static ModelVersion ParseRevision(string repo, string json)
    {
        StoreId(repo);
        var root = JsonNode.Parse(json)?.AsObject() ?? throw new InvalidDataException("The Hub's answer is empty.");
        string commit = root["sha"]?.GetValue<string>() ?? throw new InvalidDataException("The Hub's answer has no commit.");
        if (!CommitId().IsMatch(commit)) throw new InvalidDataException($"The Hub's answer has an odd commit id '{commit}'.");
        var files = new List<ModelFile>();
        foreach (var s in root["siblings"]?.AsArray().OfType<JsonObject>() ?? [])
        {
            string path = s["rfilename"]?.GetValue<string>() ?? throw new InvalidDataException("A file of the model has no name.");
            if (path == ".gitattributes") continue;
            if (!path.Split('/').All(p => SafeName().IsMatch(p)))
            {
                throw new InvalidDataException($"The model has a file with an unsafe path: '{path}'.");
            }
            long size = s["size"]?.GetValue<long>() ?? throw new InvalidDataException($"The Hub lists no size for {path}.");
            var file = s["lfs"]?["sha256"]?.GetValue<string>() is string sha256
                ? new ModelFile(path, size, sha256.ToLowerInvariant(), Sha256: true)
                : new ModelFile(path, size, (s["blobId"]?.GetValue<string>()
                    ?? throw new InvalidDataException($"The Hub lists no hash for {path}.")).ToLowerInvariant(), Sha256: false);
            files.Add(file);
        }
        if (!files.Any(f => f.Path == "irodori_onnx.json"))
        {
            throw new InvalidDataException($"{repo} at {commit[..12]} is not an ONNX model folder (no irodori_onnx.json).");
        }
        return new ModelVersion(repo, commit, files);
    }

    /// <summary>Resolve <paramref name="revision"/> (a branch, tag or commit) of <paramref name="repo"/> and list its files.</summary>
    public static async Task<ModelVersion> FetchVersionAsync(string repo, string revision, CancellationToken cancellationToken)
    {
        StoreId(repo);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(30));
        using var request = new HttpRequestMessage(HttpMethod.Get,
            $"{Endpoint}/api/models/{repo}/revision/{Uri.EscapeDataString(revision)}?blobs=true");
        if (Environment.GetEnvironmentVariable("HF_TOKEN") is { Length: > 0 } token)
        {
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        }
        using var response = await Http.SendAsync(request, timeout.Token).ConfigureAwait(false);
        if (!response.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"The Hub did not list {repo} at {revision}: {(int)response.StatusCode} {response.ReasonPhrase}", null, response.StatusCode);
        }
        return ParseRevision(repo, await response.Content.ReadAsStringAsync(timeout.Token).ConfigureAwait(false));
    }

    /// <summary>
    /// The model folder of an installed version of <paramref name="repo"/> at <paramref name="revision"/>, or null:
    /// the version of that commit, or for a branch or tag the most recently installed version that was installed
    /// for it (what it pointed to then; <see cref="InstallAsync(string, string, string, Action{OnnxModelStatus}?, Action{string}, CancellationToken, FileSelector?)"/>
    /// moves to its current commit). With <paramref name="select"/>, only a version that has the files it picks.
    /// </summary>
    public static string? FindInstalled(string root, string repo, string revision, FileSelector? select = null)
    {
        string dir = Path.Combine(root, StoreId(repo));
        if (!System.IO.Directory.Exists(dir)) return null;
        string? Usable(string versionDir) =>
            ModelFolder(versionDir) is string folder && MissingFiles(versionDir, folder, select) is [] ? folder : null;
        if (CommitId().IsMatch(revision)) return Usable(Path.Combine(dir, revision));
        return CompleteVersions(dir).Where(d => Revisions(d).Contains(revision)).Select(Usable).FirstOrDefault(f => f is not null);
    }

    /// <summary>
    /// Picks the files of a version to install from all of its files (paths relative to the model folder, with '/'):
    /// for example only the graphs the runtime opens on this device (<c>OnnxInferenceRuntime.FilesToOpen</c>).
    /// <c>irodori_onnx.json</c> is always installed.
    /// </summary>
    public delegate IEnumerable<string> FileSelector(IReadOnlyList<string> files);

    private static IReadOnlyList<ModelFile> Selected(IReadOnlyList<ModelFile> files, FileSelector? select)
    {
        if (select is null) return files;
        var picked = select(files.Select(f => f.Path).ToList()).ToHashSet(StringComparer.Ordinal);
        return files.Where(f => picked.Contains(f.Path) || f.Path == "irodori_onnx.json").ToList();
    }

    /// <summary>
    /// The files <paramref name="select"/> picks from an installed version's list (<c>.files.json</c>) that its
    /// model folder does not have. Files only arrive in the folder once checked, so the ones there are complete.
    /// A version without the list (installed before it was kept) counts as whole; one whose list cannot be read
    /// does not (null), so that an install looks at it again.
    /// </summary>
    private static List<string>? MissingFiles(string versionDir, string folder, FileSelector? select)
    {
        if (select is null) return [];
        string list = Path.Combine(versionDir, FileList);
        if (!File.Exists(list)) return [];
        Dictionary<string, string>? hashes = null;
        try { hashes = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(list)); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException) { }
        if (hashes is null) return null;
        var picked = select(hashes.Keys.Order(StringComparer.Ordinal).ToList());
        return picked.Where(p => !File.Exists(Path.Combine(folder, p.Replace('/', Path.DirectorySeparatorChar)))).ToList();
    }

    /// <summary>The branch / tag names a version directory was installed for.</summary>
    private static HashSet<string> Revisions(string versionDir)
    {
        try
        {
            return File.ReadAllLines(Path.Combine(versionDir, RevisionList)).Select(l => l.Trim()).Where(l => l.Length > 0).ToHashSet(StringComparer.Ordinal);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return new(StringComparer.Ordinal);
        }
    }

    /// <summary>
    /// Add <paramref name="revision"/> to the names <paramref name="versionDir"/> was installed for. Also done
    /// without the store's lock (an installed version while another process installs), so the list has a lock of
    /// its own, held only for the read and the write, and is replaced whole (readers never see half of it).
    /// </summary>
    private static async Task RecordRevisionAsync(string versionDir, string? revision, CancellationToken cancellationToken)
    {
        if (revision is null || CommitId().IsMatch(revision) || Revisions(versionDir).Contains(revision)) return;
        await using var held = await FileLock.AcquireAsync(
            Path.Combine(Path.GetDirectoryName(versionDir)!, ".revisions.lock"), null, cancellationToken).ConfigureAwait(false);
        var names = Revisions(versionDir);
        if (!names.Add(revision)) return;
        string list = Path.Combine(versionDir, RevisionList);
        File.WriteAllLines(list + ".tmp", names.Order(StringComparer.Ordinal));
        await ReplaceAsync(list + ".tmp", list, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Put <paramref name="tmp"/> in place of <paramref name="path"/> in one step, so that a reader sees the old
    /// file or the new one. Windows refuses while a reader has the old one open: tried again a few times.
    /// </summary>
    private static async Task ReplaceAsync(string tmp, string path, CancellationToken cancellationToken)
    {
        for (int attempt = 1; ; attempt++)
        {
            try { File.Move(tmp, path, overwrite: true); return; }
            catch (Exception ex) when (attempt < 20 && ex is IOException or UnauthorizedAccessException)
            {
                await Task.Delay(50, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    /// <summary>Version folders with the .complete marker, the most recently completed first.</summary>
    private static IEnumerable<string> CompleteVersions(string storeDir) =>
        System.IO.Directory.GetDirectories(storeDir)
            .Where(d => !Path.GetFileName(d).Contains('.'))  // .download / .staging
            .Select(d => (Dir: d, Marker: new FileInfo(Path.Combine(d, CompleteMarker))))
            .Where(x => x.Marker.Exists)
            .OrderByDescending(x => x.Marker.LastWriteTimeUtc)
            .Select(x => x.Dir);

    /// <summary>The model folder of a version directory that has the .complete marker, or null.</summary>
    private static string? ModelFolder(string versionDir)
    {
        string marker = Path.Combine(versionDir, CompleteMarker);
        if (!File.Exists(marker)) return null;
        string folder = File.ReadAllText(marker).Trim();
        if (!SafeName().IsMatch(folder)) return null;
        string path = Path.Combine(versionDir, folder);
        return File.Exists(Path.Combine(path, "irodori_onnx.json")) ? path : null;
    }

    /// <summary>
    /// Make sure the current commit of <paramref name="revision"/> of <paramref name="repo"/> is installed under
    /// <paramref name="root"/> and return its model folder. Already installed: returns at once. Other versions are
    /// removed afterwards (best effort: a folder another process still has open stays until a later run).
    /// With <paramref name="select"/>, only the files it picks are installed; when a later call picks files the
    /// installed version does not have (another device, other options), they are added to it.
    /// </summary>
    public static async Task<string> InstallAsync(string root, string repo, string revision,
        Action<OnnxModelStatus>? report, Action<string> log, CancellationToken cancellationToken, FileSelector? select = null)
    {
        report?.Invoke(new OnnxModelStatus("checking"));
        var version = await FetchVersionAsync(repo, revision, cancellationToken).ConfigureAwait(false);
        return await InstallAsync(root, version, report, log, cancellationToken, revision, select).ConfigureAwait(false);
    }

    /// <param name="revision">The branch or tag <paramref name="version"/> was resolved from, recorded for <see cref="FindInstalled"/>.</param>
    /// <param name="select">The files to install (default: all).</param>
    public static async Task<string> InstallAsync(string root, ModelVersion version, Action<OnnxModelStatus>? report,
        Action<string> log, CancellationToken cancellationToken, string? revision = null, FileSelector? select = null)
    {
        root = Path.GetFullPath(root);
        string storeDir = Path.Combine(root, StoreId(version.Repo));
        string versionDir = Path.Combine(storeDir, version.Commit);
        string lockPath = Path.Combine(storeDir, ".lock");
        System.IO.Directory.CreateDirectory(storeDir);
        var files = Selected(version.Files, select);
        // Whole: the files are there, and so is a readable list of them, or FindInstalled would not take the version.
        bool Whole(string folder) => files.All(f => File.Exists(Path.Combine(folder, f.Path.Replace('/', Path.DirectorySeparatorChar))))
            && MissingFiles(versionDir, folder, _ => []) is not null;
        if (ModelFolder(versionDir) is string ready && Whole(ready))
        {
            // Installed: tidy up only if no other process is changing the store (it tidies up itself when done),
            // rather than waiting for it.
            var held = FileLock.TryAcquire(lockPath);
            if (held is null)
            {
                // Still record the branch or tag, for FindInstalled when the Hub cannot be reached later. Best
                // effort: the other process may be removing this version (it installs another one).
                try { await RecordRevisionAsync(versionDir, revision, cancellationToken).ConfigureAwait(false); }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    log($"[onnx] could not record {revision} for {version.ShortCommit}: {ex.Message}");
                }
                return ready;
            }
            await using (held)
            {
                if (ModelFolder(versionDir) is string still && Whole(still))
                {
                    await RecordRevisionAsync(versionDir, revision, cancellationToken).ConfigureAwait(false);
                    RemoveOtherVersions(root, storeDir, version.Commit);
                    return still;
                }
            }
            // Removed by a process that installed another version in the meantime: install this one again.
        }

        await using (await FileLock.AcquireAsync(lockPath,
            () => log("[onnx] another process is installing the ONNX model; waiting ..."), cancellationToken).ConfigureAwait(false))
        {
            var installed = ModelFolder(versionDir);
            if (installed is null || !Whole(installed))
            {
                // A version installed with fewer files gets the missing ones added in place: the files there
                // stay as they are (an engine may have them open).
                await InstallFilesAsync(root, storeDir, version, files, intoInstalled: installed is not null, report, log,
                    cancellationToken).ConfigureAwait(false);
                TryDelete(versionDir + ".download");
            }
            await RecordRevisionAsync(versionDir, revision, cancellationToken).ConfigureAwait(false);
            RemoveOtherVersions(root, storeDir, version.Commit);
        }
        return ModelFolder(versionDir) is string done && Whole(done) ? done
            : throw new InvalidDataException($"ONNX model {version.Repo} {version.ShortCommit} did not install.");
    }

    /// <param name="files">The files to have (a subset of the version's).</param>
    /// <param name="intoInstalled">Add them to the installed version folder instead of building a new one.</param>
    private static async Task InstallFilesAsync(string root, string storeDir, ModelVersion version, IReadOnlyList<ModelFile> files,
        bool intoInstalled, Action<OnnxModelStatus>? report, Action<string> log, CancellationToken cancellationToken)
    {
        string versionDir = Path.Combine(storeDir, version.Commit);
        string downloads = versionDir + ".download";
        string staging = intoInstalled ? versionDir : versionDir + ".staging";
        string folder = Path.Combine(staging, version.Folder);
        System.IO.Directory.CreateDirectory(folder);
        // Copies an interrupted run left half done: they would hold their space against the check below.
        foreach (var copy in System.IO.Directory.EnumerateFiles(staging, "*.copy", SearchOption.AllDirectories))
        {
            try { File.Delete(copy); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
        string Local(string baseDir, ModelFile f) => Path.Combine(baseDir, f.Path.Replace('/', Path.DirectorySeparatorChar));

        // What is still missing, and which of it an installed version (or the old ZIP install) already has. The
        // old ZIP install is shared by the stores of every repo, each under its own lock: its lock is held from
        // looking into it until the copies are done, so that another store's install cannot remove it meanwhile.
        var missing = new List<ModelFile>();
        var copies = new List<(ModelFile File, string From)>();
        long fetch;
        FileStream? legacyHeld = null;
        if (System.IO.Directory.Exists(Path.Combine(root, LegacyStoreId)))
        {
            legacyHeld = await FileLock.AcquireAsync(LegacyLockPath(root),
                () => log("[onnx] another process is using the old ONNX model install; waiting ..."), cancellationToken).ConfigureAwait(false);
        }
        await using (legacyHeld)
        {
            var reuse = ReuseSources(root, storeDir, version.Commit);
            foreach (var f in files)
            {
                // Moved in by an earlier run once checked; checked again, since it may have been damaged since.
                // Adding to an installed version: its files were checked when installed and may be open, so they stay.
                string staged = Local(folder, f);
                if (File.Exists(staged) && intoInstalled) continue;
                if (File.Exists(staged))
                {
                    if (new FileInfo(staged).Length == f.Bytes
                        && await HashAsync(staged, f.Sha256, cancellationToken).ConfigureAwait(false) == f.Hash) continue;
                    log($"[onnx] {f.Path} from the interrupted install does not match; fetching it again");
                    File.Delete(staged);
                }
                string? from = null;
                foreach (var source in reuse)
                {
                    if (await source.MatchAsync(f, cancellationToken).ConfigureAwait(false) is string path) { from = path; break; }
                }
                if (from is null) missing.Add(f);
                else copies.Add((f, from));
            }
            fetch = missing.Sum(f => f.Bytes);
            // Bytes an interrupted run left: partial downloads, and finished ones that were not checked and moved yet.
            long Left(string path) => File.Exists(path) ? new FileInfo(path).Length : 0;
            long have = missing.Sum(f => Math.Min(f.Bytes, Left(Local(downloads, f)) + Left(Local(downloads, f) + ".partial")));
            EnsureFreeSpace(storeDir, fetch - have + copies.Sum(c => c.File.Bytes));
            long left = version.Bytes - files.Sum(f => f.Bytes);
            log($"[onnx] {(intoInstalled ? "adding to" : "installing")} ONNX model {version.Repo} {version.ShortCommit}: {fetch / 1048576.0:F0} MB to download" +
                (copies.Count > 0 ? $", {copies.Sum(c => c.File.Bytes) / 1048576.0:F0} MB already here" : "") +
                (left > 0 ? $" ({left / 1048576.0:F0} MB of files this device does not use left out)" : ""));

            foreach (var (f, from) in copies)
            {
                string dst = Local(folder, f);
                System.IO.Directory.CreateDirectory(Path.GetDirectoryName(dst)!);
                await Task.Run(() => File.Copy(from, dst + ".copy", overwrite: true), cancellationToken).ConfigureAwait(false);
                File.Move(dst + ".copy", dst, overwrite: true);
            }
        }

        long done = 0, lastLogged = -1;
        void Progress(long bytes)
        {
            report?.Invoke(new OnnxModelStatus("downloading", version.ShortCommit, bytes, fetch));
            long step = fetch == 0 ? 10 : bytes * 10 / fetch;
            if (step != lastLogged)
            {
                lastLogged = step;
                log($"[onnx] {(fetch == 0 ? 100 : bytes * 100 / fetch)}% ({bytes / 1048576} / {fetch / 1048576} MB)");
            }
        }
        foreach (var f in missing)
        {
            string tmp = Local(downloads, f);
            System.IO.Directory.CreateDirectory(Path.GetDirectoryName(tmp)!);
            string url = $"{Endpoint}/{version.Repo}/resolve/{version.Commit}/{f.Path}";
            for (int attempt = 1; ; attempt++)
            {
                long before = done;
                await HuggingFaceHub.DownloadToAsync(url, tmp, new SyncProgress(p => Progress(before + p.Downloaded)), cancellationToken,
                    retryDelay: RetryDelay).ConfigureAwait(false);
                report?.Invoke(new OnnxModelStatus("verifying", version.ShortCommit, before + f.Bytes, fetch));
                if (new FileInfo(tmp).Length == f.Bytes && await HashAsync(tmp, f.Sha256, cancellationToken).ConfigureAwait(false) == f.Hash)
                {
                    break;
                }
                File.Delete(tmp);
                if (attempt >= 2) throw new InvalidDataException($"{f.Path} of {version.Repo} {version.ShortCommit} does not match the hash the Hub lists.");
                log($"[onnx] {f.Path} did not match its hash; fetching it again");
            }
            done += f.Bytes;
            Progress(done);
            string dst = Local(folder, f);
            System.IO.Directory.CreateDirectory(Path.GetDirectoryName(dst)!);
            File.Move(tmp, dst, overwrite: true);
        }

        // The list holds every file of the version, also the ones left out: what a later selection can add.
        // Replaced in one step: another process may be reading it (FindInstalled takes no lock).
        string fileList = Path.Combine(staging, FileList);
        File.WriteAllText(fileList + ".tmp", JsonSerializer.Serialize(
            version.Files.ToDictionary(f => f.Path, f => (f.Sha256 ? "sha256:" : "git:") + f.Hash)));
        await ReplaceAsync(fileList + ".tmp", fileList, cancellationToken).ConfigureAwait(false);
        if (intoInstalled)
        {
            log($"[onnx] added to ONNX model {version.Repo} {version.ShortCommit}");
            return;
        }
        File.WriteAllText(Path.Combine(staging, CompleteMarker), version.Folder + "\n");
        if (System.IO.Directory.Exists(versionDir)) System.IO.Directory.Delete(versionDir, true);
        System.IO.Directory.Move(staging, versionDir);
        log($"[onnx] installed ONNX model {version.Repo} {version.ShortCommit}");
    }

    /// <summary>Reports on the calling thread (Progress&lt;T&gt; would post to the thread pool, out of order).</summary>
    private sealed class SyncProgress(Action<(long Downloaded, long? Total)> report) : IProgress<(long Downloaded, long? Total)>
    {
        public void Report((long Downloaded, long? Total) value) => report(value);
    }

    /// <summary>An installed model folder whose files can be copied into a new version.</summary>
    private sealed class ReuseSource(string folder, Dictionary<string, string>? hashes)
    {
        /// <summary>The path of <paramref name="file"/> here when it has the same size and hash, else null.</summary>
        public async Task<string?> MatchAsync(ModelFile file, CancellationToken cancellationToken)
        {
            string path = Path.Combine(folder, file.Path.Replace('/', Path.DirectorySeparatorChar));
            var info = new FileInfo(path);
            if (!info.Exists || info.Length != file.Bytes) return null;
            string want = (file.Sha256 ? "sha256:" : "git:") + file.Hash;
            // The hashes recorded at install rule out the files that differ without reading them; the ones left
            // are hashed (about 1 GB a second), so that a file damaged since is downloaded rather than copied on.
            // The old ZIP installs kept no hashes.
            if (hashes is not null && !(hashes.TryGetValue(file.Path, out var h) && h == want)) return null;
            return await HashAsync(path, file.Sha256, cancellationToken).ConfigureAwait(false) == file.Hash ? path : null;
        }
    }

    private static List<ReuseSource> ReuseSources(string root, string storeDir, string commit)
    {
        var sources = new List<ReuseSource>();
        foreach (var dir in CompleteVersions(storeDir).Where(d => Path.GetFileName(d) != commit))
        {
            if (ModelFolder(dir) is not string folder) continue;
            Dictionary<string, string>? hashes = null;
            try { hashes = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(Path.Combine(dir, FileList))); }
            catch (Exception ex) when (ex is IOException or JsonException) { }
            if (hashes is not null) sources.Add(new ReuseSource(folder, hashes));
        }
        string legacy = Path.Combine(root, LegacyStoreId);
        if (System.IO.Directory.Exists(legacy))
        {
            foreach (var dir in CompleteVersions(legacy))
            {
                if (ModelFolder(dir) is string folder) sources.Add(new ReuseSource(folder, null));
            }
        }
        return sources;
    }

    /// <summary>SHA-256 of the file, or its git blob id (SHA-1 of <c>"blob &lt;size&gt;\0"</c> and the bytes), in lower-case hex.</summary>
    internal static async Task<string> HashAsync(string path, bool sha256, CancellationToken cancellationToken)
    {
        await using var s = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, useAsync: true);
        using var hash = IncrementalHash.CreateHash(sha256 ? HashAlgorithmName.SHA256 : HashAlgorithmName.SHA1);
        if (!sha256) hash.AppendData(Encoding.ASCII.GetBytes($"blob {s.Length}\0"));
        var buffer = new byte[1 << 20];
        int read;
        while ((read = await s.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0) hash.AppendData(buffer, 0, read);
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    /// <summary>Fail early when the drive cannot hold what is still to be written (plus 64 MB).</summary>
    internal static void EnsureFreeSpace(string directory, long bytes, long? available = null)
    {
        System.IO.Directory.CreateDirectory(directory);
        long need = Math.Max(0, bytes) + 64L * 1048576;
        long free = available ?? new DriveInfo(Path.GetPathRoot(Path.GetFullPath(directory))!).AvailableFreeSpace;
        if (free < need)
        {
            throw new IOException($"Not enough free space for the ONNX model in {directory}: " +
                $"{need / 1073741824.0:F1} GB needed, {free / 1073741824.0:F1} GB free.");
        }
    }

    /// <summary>Remove the other versions of this store and the old ZIP-based store (best effort).</summary>
    private static void RemoveOtherVersions(string root, string storeDir, string keep)
    {
        foreach (var dir in System.IO.Directory.GetDirectories(storeDir))
        {
            string name = Path.GetFileName(dir);
            if (name == keep || name.StartsWith(keep + ".", StringComparison.Ordinal)) continue;
            TryDelete(dir);
        }
        string legacy = Path.Combine(root, LegacyStoreId);
        if (System.IO.Directory.Exists(legacy))
        {
            // Not while another store's install is copying from it (it removes it itself afterwards).
            using var held = FileLock.TryAcquire(LegacyLockPath(root));
            // Its installer held .lock in a version's .download folder while installing.
            if (held is not null && !System.IO.Directory.EnumerateFiles(legacy, ".lock", SearchOption.AllDirectories).Any()) TryDelete(legacy);
        }
    }

    /// <summary>The lock on the old ZIP install, next to it (its own folder is removed when it is done with).</summary>
    private static string LegacyLockPath(string root) => Path.Combine(root, LegacyStoreId + ".lock");

    private static void TryDelete(string dir)
    {
        try { System.IO.Directory.Delete(dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }
}
