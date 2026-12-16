using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using IrodoriTts.IO;

namespace IrodoriTts.Tests;

/// <summary>
/// Installing the downloadable ONNX model from a Hugging Face repository: the commit's file list, downloads with
/// resume and hash checks, reuse of files an installed version already has, the .complete marker and replacing
/// older versions. Runs against a small fake Hub served locally; the real download is checked by hand.
/// </summary>
public sealed class OnnxModelStoreTests : IDisposable
{
    private const string Repo = "owner/Test-Model-ONNX";
    private const string Folder = "Test-Model-ONNX";
    private const string StoreId = "owner--Test-Model-ONNX";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "onnx-store-test-" + Guid.NewGuid().ToString("N"));
    private readonly FakeHub _hub = new();

    public OnnxModelStoreTests()
    {
        Directory.CreateDirectory(_root);
        OnnxModelStore.RetryDelay = _ => TimeSpan.Zero;
        OnnxModelStore.Endpoint = _hub.BaseUrl.TrimEnd('/');
    }

    public void Dispose()
    {
        _hub.Dispose();
        try { Directory.Delete(_root, true); } catch (IOException) { }
    }

    private static byte[] Bytes(int n, int seed)
    {
        var b = new byte[n];
        new Random(seed).NextBytes(b);
        return b;
    }

    private static readonly byte[] Weights = Bytes(50_000, 1);
    private static readonly byte[] Config = Encoding.UTF8.GetBytes("{\"model\":{}}");

    /// <summary>A model folder: a config, large weights (listed with an LFS SHA-256) and a small file in a subfolder.</summary>
    private static Dictionary<string, byte[]> Model(byte[]? weights = null) => new()
    {
        ["irodori_onnx.json"] = Config,
        ["dit_step.onnx.data"] = weights ?? Weights,
        ["tokenizer/tokenizer.json"] = Encoding.UTF8.GetBytes("{\"tok\":1}"),
    };

    private static string GitBlobId(byte[] data) =>
        Convert.ToHexStringLower(SHA1.HashData([.. Encoding.ASCII.GetBytes($"blob {data.Length}\0"), .. data]));

    /// <summary>
    /// The Hub's API (<c>/api/models/&lt;repo&gt;/revision/&lt;rev&gt;</c>) and file downloads
    /// (<c>/&lt;repo&gt;/resolve/&lt;commit&gt;/&lt;path&gt;</c>, with Range and a strong ETag), recording requests;
    /// it can cut or corrupt responses.
    /// </summary>
    private sealed class FakeHub : IDisposable
    {
        private readonly HttpListener _listener = new();
        private readonly Dictionary<string, Dictionary<string, byte[]>> _commits = new();
        private string? _head;
        public readonly List<(string Path, string? Range)> Requests = new();
        public readonly Dictionary<string, int> DropOnce = new();
        public readonly Dictionary<string, int> Corrupt = new();
        public string BaseUrl { get; }

        public FakeHub()
        {
            var l = new TcpListener(IPAddress.Loopback, 0);
            l.Start();
            int port = ((IPEndPoint)l.LocalEndpoint).Port;
            l.Stop();
            BaseUrl = $"http://localhost:{port}/";
            _listener.Prefixes.Add(BaseUrl);
            _listener.Start();
            _ = Task.Run(Loop);
        }

        /// <summary>Commit <paramref name="files"/> (with a .gitattributes, as the Hub has) as main; returns the commit id.</summary>
        public string Push(Dictionary<string, byte[]> files)
        {
            string commit = Convert.ToHexStringLower(SHA1.HashData(Encoding.UTF8.GetBytes(Guid.NewGuid().ToString())));
            var all = new Dictionary<string, byte[]>(files) { [".gitattributes"] = Encoding.UTF8.GetBytes("*.data filter=lfs\n") };
            lock (Requests) { _commits[commit] = all; _head = commit; }
            return commit;
        }

        private string RevisionJson(string commit, Dictionary<string, byte[]> files) => new JsonObject
        {
            ["id"] = Repo,
            ["sha"] = commit,
            ["siblings"] = new JsonArray(files.Select(kv =>
            {
                var o = new JsonObject { ["rfilename"] = kv.Key, ["blobId"] = GitBlobId(kv.Value), ["size"] = kv.Value.Length };
                if (kv.Value.Length > 10_000)
                {
                    o["lfs"] = new JsonObject { ["sha256"] = Convert.ToHexStringLower(SHA256.HashData(kv.Value)), ["size"] = kv.Value.Length };
                }
                return (JsonNode)o;
            }).ToArray()),
        }.ToJsonString();

        private async Task Loop()
        {
            while (_listener.IsListening)
            {
                HttpListenerContext ctx;
                try { ctx = await _listener.GetContextAsync(); } catch { return; }
                string path = Uri.UnescapeDataString(ctx.Request.Url!.AbsolutePath.Trim('/'));
                string? range = ctx.Request.Headers["Range"];
                byte[]? data = null;
                string? etag = null;
                int drop = -1;
                bool corrupt = false;
                lock (Requests)
                {
                    Requests.Add((path, range));
                    // main, and the tag v1 on the same commit.
                    if ((path == $"api/models/{Repo}/revision/main" || path == $"api/models/{Repo}/revision/v1") && _head is not null)
                    {
                        data = Encoding.UTF8.GetBytes(RevisionJson(_head, _commits[_head]));
                    }
                    else if (path.StartsWith($"{Repo}/resolve/", StringComparison.Ordinal))
                    {
                        var rest = path[($"{Repo}/resolve/".Length)..].Split('/', 2);
                        if (_commits.TryGetValue(rest[0], out var files) && files.TryGetValue(rest[1], out data))
                        {
                            etag = $"\"{GitBlobId(data)}\"";
                        }
                    }
                    if (DropOnce.Remove(path, out int d)) drop = d;
                    if (Corrupt.TryGetValue(path, out int c) && c > 0) { Corrupt[path] = c - 1; corrupt = true; }
                }
                if (data is null) { ctx.Response.StatusCode = 404; ctx.Response.Close(); continue; }
                long from = 0;
                if (range is not null && range.StartsWith("bytes=")) from = long.Parse(range[6..].TrimEnd('-'));
                var body = data.AsSpan((int)from).ToArray();
                if (corrupt && body.Length > 0) body[body.Length / 2] ^= 0xFF;
                ctx.Response.StatusCode = from > 0 ? 206 : 200;
                if (from > 0) ctx.Response.Headers["Content-Range"] = $"bytes {from}-{data.Length - 1}/{data.Length}";
                if (etag is not null) ctx.Response.Headers["ETag"] = etag;
                ctx.Response.ContentLength64 = body.Length;
                try
                {
                    if (drop >= 0)
                    {
                        await ctx.Response.OutputStream.WriteAsync(body.AsMemory(0, drop));
                        ctx.Response.Abort();
                        continue;
                    }
                    await ctx.Response.OutputStream.WriteAsync(body);
                    ctx.Response.Close();
                }
                catch (HttpListenerException) { }
            }
        }

        public int FileRequests(string file) { lock (Requests) return Requests.Count(r => r.Path.EndsWith("/" + file, StringComparison.Ordinal) && r.Path.Contains("/resolve/")); }

        public void Dispose() => _listener.Close();
    }

    private Task<string> Install(List<string>? log = null, List<OnnxModelStatus>? states = null) =>
        OnnxModelStore.InstallAsync(_root, Repo, "main", s => { lock (_root) states?.Add(s); }, s => { lock (_root) log?.Add(s); }, CancellationToken.None);

    [Fact]
    public async Task InstallsTheCommitsFilesAndMarksItComplete()
    {
        string commit = _hub.Push(Model());
        var states = new List<OnnxModelStatus>();

        string dir = await Install(states: states);

        Assert.Equal(Path.Combine(_root, StoreId, commit, Folder), dir);
        Assert.Equal(Weights, File.ReadAllBytes(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.True(File.Exists(Path.Combine(dir, "tokenizer", "tokenizer.json")));
        Assert.False(File.Exists(Path.Combine(dir, ".gitattributes")));
        Assert.Equal(dir, OnnxModelStore.FindInstalled(_root, Repo, "main"));
        Assert.False(Directory.Exists(Path.Combine(_root, StoreId, commit + ".download")));
        Assert.False(Directory.Exists(Path.Combine(_root, StoreId, commit + ".staging")));
        // Every file comes from the resolved commit, not from the branch.
        Assert.All(_hub.Requests.Where(r => r.Path.Contains("/resolve/")), r => Assert.Contains("/resolve/" + commit + "/", r.Path));
        Assert.Contains(states, s => s.State == "downloading" && s.Total == Model().Values.Sum(v => (long)v.Length));
    }

    /// <summary>The model with a second version of the weights, which <see cref="WithoutOther"/> leaves out.</summary>
    private static readonly byte[] OtherWeights = Bytes(40_000, 5);

    private static Dictionary<string, byte[]> ModelWithOther() => new(Model()) { ["dit_step_other.onnx.data"] = OtherWeights };

    private static IEnumerable<string> WithoutOther(IReadOnlyList<string> files) => files.Where(f => f != "dit_step_other.onnx.data");

    private Task<string> Install(OnnxModelStore.FileSelector select, List<string>? log = null) =>
        OnnxModelStore.InstallAsync(_root, Repo, "main", null, s => { lock (_root) log?.Add(s); }, CancellationToken.None, select);

    [Fact]
    public async Task OnlyTheSelectedFilesAreDownloaded()
    {
        _hub.Push(ModelWithOther());
        var log = new List<string>();

        string dir = await Install(WithoutOther, log);

        Assert.Equal(Weights, File.ReadAllBytes(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.False(File.Exists(Path.Combine(dir, "dit_step_other.onnx.data")));
        Assert.Equal(0, _hub.FileRequests("dit_step_other.onnx.data"));
        Assert.Contains(log, l => l.Contains("left out"));
        // Found for the same selection (and without one), not for one that needs the file left out.
        Assert.Equal(dir, OnnxModelStore.FindInstalled(_root, Repo, "main", WithoutOther));
        Assert.Equal(dir, OnnxModelStore.FindInstalled(_root, Repo, "main"));
        Assert.Null(OnnxModelStore.FindInstalled(_root, Repo, "main", files => files));
    }

    [Fact]
    public async Task TheConfigurationIsInstalledWhateverTheSelection()
    {
        _hub.Push(Model());

        string dir = await Install(files => files.Where(f => f.EndsWith(".data", StringComparison.Ordinal)));

        Assert.True(File.Exists(Path.Combine(dir, "irodori_onnx.json")));
        Assert.False(File.Exists(Path.Combine(dir, "tokenizer", "tokenizer.json")));
    }

    [Fact]
    public async Task ASelectionThatNeedsMoreAddsTheMissingFilesInPlace()
    {
        _hub.Push(ModelWithOther());
        string first = await Install(WithoutOther);
        var before = File.GetLastWriteTimeUtc(Path.Combine(first, "dit_step.onnx.data"));
        lock (_hub.Requests) _hub.Requests.Clear();

        string dir = await Install(files => files);

        Assert.Equal(first, dir);
        Assert.Equal(OtherWeights, File.ReadAllBytes(Path.Combine(dir, "dit_step_other.onnx.data")));
        Assert.Equal(1, _hub.FileRequests("dit_step_other.onnx.data"));
        Assert.Equal(0, _hub.FileRequests("dit_step.onnx.data"));
        Assert.Equal(before, File.GetLastWriteTimeUtc(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.Equal(dir, OnnxModelStore.FindInstalled(_root, Repo, "main", files => files));
        Assert.False(Directory.Exists(dir[..dir.LastIndexOf(Path.DirectorySeparatorChar)] + ".download"));
    }

    [Fact]
    public async Task AVersionWhoseFileListCannotBeReadDoesNotPassForWholeAndIsRepaired()
    {
        _hub.Push(ModelWithOther());
        string first = await Install(WithoutOther);
        string list = Path.Combine(Path.GetDirectoryName(first)!, ".files.json");
        File.WriteAllText(list, "{\"irodori_onnx.json\":");  // as half written

        Assert.Null(OnnxModelStore.FindInstalled(_root, Repo, "main", WithoutOther));
        Assert.Equal(first, OnnxModelStore.FindInstalled(_root, Repo, "main"));

        string dir = await Install(files => files);

        Assert.Equal(first, dir);
        Assert.Equal(dir, OnnxModelStore.FindInstalled(_root, Repo, "main", files => files));
        Assert.False(File.Exists(list + ".tmp"));
    }

    [Fact]
    public async Task AnInstallWithTheSameSelectionRepairsAFileListThatCannotBeRead()
    {
        _hub.Push(ModelWithOther());
        string first = await Install(WithoutOther);
        string list = Path.Combine(Path.GetDirectoryName(first)!, ".files.json");
        File.WriteAllText(list, "{\"irodori_onnx.json\":");  // as half written
        lock (_hub.Requests) _hub.Requests.Clear();

        string dir = await Install(WithoutOther);

        Assert.Equal(first, dir);
        Assert.Equal(dir, OnnxModelStore.FindInstalled(_root, Repo, "main", WithoutOther));
        Assert.Equal(0, _hub.FileRequests("dit_step.onnx.data"));
        Assert.Equal(0, _hub.FileRequests("dit_step_other.onnx.data"));
    }

    [Fact]
    public async Task ANewCommitReusesTheSelectedFilesOfTheInstalledOne()
    {
        _hub.Push(ModelWithOther());
        await Install(WithoutOther);
        var files = ModelWithOther();
        files["tokenizer/tokenizer.json"] = Encoding.UTF8.GetBytes("{\"tok\":3}");
        string second = _hub.Push(files);
        lock (_hub.Requests) _hub.Requests.Clear();

        string dir = await Install(WithoutOther);

        Assert.Equal(Path.Combine(_root, StoreId, second, Folder), dir);
        Assert.Equal(0, _hub.FileRequests("dit_step.onnx.data"));
        Assert.Equal(0, _hub.FileRequests("dit_step_other.onnx.data"));
        Assert.Equal(1, _hub.FileRequests("tokenizer.json"));
    }

    [Fact]
    public async Task AlreadyInstalledCommitIsNotDownloadedAgain()
    {
        _hub.Push(Model());
        await Install();
        lock (_hub.Requests) _hub.Requests.Clear();

        await Install();

        Assert.DoesNotContain(_hub.Requests, r => r.Path.Contains("/resolve/"));
    }

    [Fact]
    public async Task NewCommitFetchesOnlyTheFilesThatChanged()
    {
        string first = _hub.Push(Model());
        await Install();
        var newWeights = Bytes(30_000, 9);
        var files = Model();
        files["dit_step_int8.onnx.data"] = newWeights;
        string second = _hub.Push(files);
        lock (_hub.Requests) _hub.Requests.Clear();

        string dir = await Install();

        Assert.Equal(Path.Combine(_root, StoreId, second, Folder), dir);
        Assert.Equal(newWeights, File.ReadAllBytes(Path.Combine(dir, "dit_step_int8.onnx.data")));
        Assert.Equal(Weights, File.ReadAllBytes(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.Equal(1, _hub.FileRequests("dit_step_int8.onnx.data"));
        Assert.Equal(0, _hub.FileRequests("dit_step.onnx.data"));
        Assert.Equal(0, _hub.FileRequests("tokenizer.json"));
        Assert.False(Directory.Exists(Path.Combine(_root, StoreId, first)));
    }

    [Fact]
    public async Task AnInstalledFileDamagedSinceIsDownloadedRatherThanCopied()
    {
        _hub.Push(Model());
        string firstDir = await Install();
        // Same size, other bytes: the hash recorded at install still matches, the file does not.
        var damaged = (byte[])Weights.Clone();
        damaged[123] ^= 0xFF;
        File.WriteAllBytes(Path.Combine(firstDir, "dit_step.onnx.data"), damaged);
        var files = Model();
        files["tokenizer/tokenizer.json"] = Encoding.UTF8.GetBytes("{\"tok\":2}");
        _hub.Push(files);
        lock (_hub.Requests) _hub.Requests.Clear();

        string dir = await Install();

        Assert.Equal(Weights, File.ReadAllBytes(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.Equal(1, _hub.FileRequests("dit_step.onnx.data"));
        Assert.Equal(0, _hub.FileRequests("irodori_onnx.json"));
    }

    [Theory]
    [InlineData(true)]   // truncated
    [InlineData(false)]  // same size, other bytes
    public async Task AStagedFileDamagedSinceAnInterruptedRunIsFetchedAgain(bool truncated)
    {
        string commit = _hub.Push(Model());
        // An interrupted run had checked and moved this file in; it was damaged afterwards.
        string staged = Path.Combine(_root, StoreId, commit + ".staging", Folder, "dit_step.onnx.data");
        Directory.CreateDirectory(Path.GetDirectoryName(staged)!);
        var damaged = truncated ? Weights[..(Weights.Length / 2)] : (byte[])Weights.Clone();
        if (!truncated) damaged[7] ^= 0xFF;
        File.WriteAllBytes(staged, damaged);
        var log = new List<string>();

        string dir = await Install(log);

        Assert.Equal(Weights, File.ReadAllBytes(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.Equal(1, _hub.FileRequests("dit_step.onnx.data"));
        Assert.Contains(log, l => l.Contains("does not match"));
    }

    [Fact]
    public async Task ACopyLeftByAnInterruptedRunIsRemoved()
    {
        string first = _hub.Push(Model());
        await Install();
        var files = Model();
        files["tokenizer/tokenizer.json"] = Encoding.UTF8.GetBytes("{\"tok\":2}");
        string second = _hub.Push(files);
        // A run stopped while copying a file over (the file has changed since, so nothing overwrites it).
        string stale = Path.Combine(_root, StoreId, second + ".staging", Folder, "tokenizer", "tokenizer.json.copy");
        Directory.CreateDirectory(Path.GetDirectoryName(stale)!);
        File.WriteAllBytes(stale, Bytes(40_000, 3));

        string dir = await Install();

        Assert.Equal(Weights, File.ReadAllBytes(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.Empty(Directory.EnumerateFiles(_root, "*.copy", SearchOption.AllDirectories));
        Assert.False(Directory.Exists(Path.Combine(_root, StoreId, first)));
    }

    [Fact]
    public async Task TheOldZipInstallIsReusedThenRemoved()
    {
        // As the GitHub-release installer left it: <root>\irodori-v4.1-small-mf\<version>\<folder>\ and .complete.
        string legacy = Path.Combine(_root, "irodori-v4.1-small-mf", "20261014");
        string legacyFolder = Path.Combine(legacy, "irodori-v4.1-small-mf-onnx");
        Directory.CreateDirectory(legacyFolder);
        File.WriteAllBytes(Path.Combine(legacyFolder, "irodori_onnx.json"), Config);
        File.WriteAllBytes(Path.Combine(legacyFolder, "dit_step.onnx.data"), Weights);
        File.WriteAllText(Path.Combine(legacy, ".complete"), "irodori-v4.1-small-mf-onnx\n");
        _hub.Push(Model());

        string dir = await Install();

        Assert.Equal(Weights, File.ReadAllBytes(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.Equal(0, _hub.FileRequests("dit_step.onnx.data"));
        Assert.Equal(1, _hub.FileRequests("tokenizer.json"));
        Assert.False(Directory.Exists(Path.Combine(_root, "irodori-v4.1-small-mf")));
    }

    [Fact]
    public async Task TheOldZipInstallStaysWhileAnotherStoreIsCopyingFromIt()
    {
        _hub.Push(Model());
        await Install();
        // Another repo's install (under its own store lock) is copying from the old ZIP install.
        string legacy = Path.Combine(_root, "irodori-v4.1-small-mf");
        Directory.CreateDirectory(Path.Combine(legacy, "20261014"));
        await using (FileLock.TryAcquire(Path.Combine(_root, "irodori-v4.1-small-mf.lock")))
        {
            await Install();
            Assert.True(Directory.Exists(legacy));
        }
        await Install();
        Assert.False(Directory.Exists(legacy));
    }

    [Fact]
    public async Task ADifferentFileWithTheSameNameIsNotReused()
    {
        _hub.Push(Model());
        await Install();
        var changed = Bytes(Weights.Length, 7);  // same size, other bytes
        _hub.Push(Model(changed));

        string dir = await Install();

        Assert.Equal(changed, File.ReadAllBytes(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.Equal(2, _hub.FileRequests("dit_step.onnx.data"));
    }

    [Fact]
    public async Task DroppedConnectionResumesWithARangeRequest()
    {
        string commit = _hub.Push(Model());
        _hub.DropOnce[$"{Repo}/resolve/{commit}/dit_step.onnx.data"] = 20_000;

        string dir = await Install();

        Assert.Equal(Weights, File.ReadAllBytes(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.Contains(_hub.Requests, r => r.Path.EndsWith("dit_step.onnx.data", StringComparison.Ordinal) && r.Range is string range
            && long.Parse(range[6..^1]) is > 0 and <= 20_000);
    }

    [Fact]
    public async Task CorruptFileIsFetchedAgain()
    {
        string commit = _hub.Push(Model());
        _hub.Corrupt[$"{Repo}/resolve/{commit}/dit_step.onnx.data"] = 1;
        var log = new List<string>();

        string dir = await Install(log);

        Assert.Equal(Weights, File.ReadAllBytes(Path.Combine(dir, "dit_step.onnx.data")));
        Assert.Equal(2, _hub.FileRequests("dit_step.onnx.data"));
        Assert.Contains(log, l => l.Contains("did not match", StringComparison.Ordinal));
    }

    [Fact]
    public async Task SmallFilesAreCheckedByTheirGitBlobId()
    {
        string commit = _hub.Push(Model());
        _hub.Corrupt[$"{Repo}/resolve/{commit}/tokenizer/tokenizer.json"] = 1;

        await Install();

        Assert.Equal(2, _hub.FileRequests("tokenizer.json"));
    }

    [Fact]
    public async Task FileThatStaysCorruptFailsWithoutInstalling()
    {
        string commit = _hub.Push(Model());
        _hub.Corrupt[$"{Repo}/resolve/{commit}/dit_step.onnx.data"] = int.MaxValue;

        await Assert.ThrowsAsync<InvalidDataException>(() => Install());

        Assert.Null(OnnxModelStore.FindInstalled(_root, Repo, "main"));
    }

    [Fact]
    public async Task AModelWithoutItsConfigIsRefusedBeforeDownloading()
    {
        var files = Model();
        files.Remove("irodori_onnx.json");
        _hub.Push(files);

        await Assert.ThrowsAsync<InvalidDataException>(() => Install());
        Assert.DoesNotContain(_hub.Requests, r => r.Path.Contains("/resolve/"));
    }

    [Theory]
    [InlineData("../evil")]
    [InlineData("a/../../evil")]
    [InlineData("a\\b")]
    [InlineData("C:")]
    [InlineData("/abs")]
    public void PathsMustStayInTheModelFolder(string path)
    {
        string json = new JsonObject
        {
            ["sha"] = new string('a', 40),
            ["siblings"] = new JsonArray(
                new JsonObject { ["rfilename"] = "irodori_onnx.json", ["blobId"] = new string('b', 40), ["size"] = 2 },
                new JsonObject { ["rfilename"] = path, ["blobId"] = new string('c', 40), ["size"] = 2 }),
        }.ToJsonString();
        Assert.Throws<InvalidDataException>(() => OnnxModelStore.ParseRevision(Repo, json));
    }

    [Theory]
    [InlineData("owner")]
    [InlineData("owner/name/extra")]
    [InlineData("../name")]
    public void RepositoryMustBeOwnerAndName(string repo) =>
        Assert.Throws<ArgumentException>(() => OnnxModelStore.StoreId(repo));

    [Fact]
    public async Task GitBlobIdMatchesGit()
    {
        string file = Path.Combine(_root, "hello.txt");
        File.WriteAllText(file, "hello\n");
        // git hash-object of "hello\n"
        Assert.Equal("ce013625030ba8dba906f756967f9e9ca394464a", await OnnxModelStore.HashAsync(file, sha256: false, CancellationToken.None));
        Assert.Equal("5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03", await OnnxModelStore.HashAsync(file, sha256: true, CancellationToken.None));
    }

    [Fact]
    public void FindInstalledTakesTheLatestVersionInstalledForTheRevision()
    {
        string Make(char c, DateTime completed, params string[] revisions)
        {
            string commit = new string(c, 40);
            string folder = Path.Combine(_root, StoreId, commit, Folder);
            Directory.CreateDirectory(folder);
            File.WriteAllText(Path.Combine(folder, "irodori_onnx.json"), "{}");
            string marker = Path.Combine(_root, StoreId, commit, ".complete");
            File.WriteAllText(marker, Folder + "\n");
            File.SetLastWriteTimeUtc(marker, completed);
            File.WriteAllLines(Path.Combine(_root, StoreId, commit, ".revisions"), revisions);
            return folder;
        }
        string older = Make('f', new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc), "main", "v1");
        string newer = Make('0', new DateTime(2026, 2, 1, 0, 0, 0, DateTimeKind.Utc), "main");
        Directory.CreateDirectory(Path.Combine(_root, StoreId, new string('1', 40), Folder));  // never finished
        Directory.CreateDirectory(Path.Combine(_root, StoreId, new string('2', 40) + ".download"));

        Assert.Equal(newer, OnnxModelStore.FindInstalled(_root, Repo, "main"));
        Assert.Equal(older, OnnxModelStore.FindInstalled(_root, Repo, "v1"));
        Assert.Equal(older, OnnxModelStore.FindInstalled(_root, Repo, new string('f', 40)));
        Assert.Null(OnnxModelStore.FindInstalled(_root, Repo, "v2"));
        Assert.Null(OnnxModelStore.FindInstalled(_root, Repo, new string('1', 40)));
        Assert.Null(OnnxModelStore.FindInstalled(_root, "owner/other", "main"));
    }

    [Fact]
    public async Task InstallRecordsTheRevisionItWasAskedFor()
    {
        string commit = _hub.Push(Model());
        string dir = await Install();

        Assert.Equal(dir, OnnxModelStore.FindInstalled(_root, Repo, "main"));
        Assert.Null(OnnxModelStore.FindInstalled(_root, Repo, "other-branch"));
        Assert.Equal(dir, OnnxModelStore.FindInstalled(_root, Repo, commit));
    }

    [Fact]
    public async Task AnInstalledVersionLeavesTheStoreAloneWhileAnotherProcessHoldsTheLock()
    {
        string first = _hub.Push(Model());
        await Install();
        string second = _hub.Push(Model(Bytes(50_000, 2)));
        await Install();
        // Put the old version back, as if another process were still installing next to it.
        string old = Path.Combine(_root, StoreId, first);
        Directory.CreateDirectory(old);

        await using (FileLock.TryAcquire(Path.Combine(_root, StoreId, ".lock")))
        {
            await Install();
            Assert.True(Directory.Exists(old));
        }
        await Install();
        Assert.False(Directory.Exists(old));
        Assert.True(Directory.Exists(Path.Combine(_root, StoreId, second)));
    }

    [Fact]
    public async Task ARevisionIsRecordedEvenWhileAnotherProcessHoldsTheLock()
    {
        _hub.Push(Model());
        string dir = await Install();

        await using (FileLock.TryAcquire(Path.Combine(_root, StoreId, ".lock")))
        {
            Assert.Equal(dir, await OnnxModelStore.InstallAsync(_root, Repo, "v1", null, _ => { }, CancellationToken.None));
        }

        // Offline later: the tag still finds the version.
        Assert.Equal(dir, OnnxModelStore.FindInstalled(_root, Repo, "v1"));
        Assert.Equal(dir, OnnxModelStore.FindInstalled(_root, Repo, "main"));
        Assert.Empty(Directory.EnumerateFiles(_root, "*.tmp", SearchOption.AllDirectories));
    }

    [Fact]
    public void FreeSpaceCountsWhatIsStillToBeWritten()
    {
        long margin = 64L * 1048576;
        OnnxModelStore.EnsureFreeSpace(_root, 1000, available: 1000 + margin);
        Assert.Throws<IOException>(() => OnnxModelStore.EnsureFreeSpace(_root, 1001, available: 1000 + margin));
    }
}
