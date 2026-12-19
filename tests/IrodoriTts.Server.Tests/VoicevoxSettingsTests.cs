using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using IrodoriTts.Server.Voicevox;

namespace IrodoriTts.Server.Tests;

/// <summary>The VOICEVOX engine's settings page (GET /setting) and how its settings reach the engine.</summary>
public class VoicevoxSettingsTests
{
    private static string TempFile() =>
        Path.Combine(Path.GetTempPath(), "irodori-server-tests", Guid.NewGuid().ToString("N"), "voicevox-settings.json");

    private static Task<TestServer> Start(VoicevoxSettingsStore? store = null, string? apiKey = null, bool useGpu = false,
        IReadOnlyList<string>? notes = null) =>
        TestServer.StartAsync(
            apiKey: apiKey,
            prepareVoices: dir => TestServer.WriteWav(Path.Combine(dir, "alice.wav")),
            voicevox: new VoicevoxOptions
            {
                EngineVersion = "9.8.7",
                LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir"),
                Settings = store ?? new VoicevoxSettingsStore(null),
                UseGpu = useGpu,
                SupportedDevices = () => new JsonObject { ["cpu"] = true, ["cuda"] = true, ["dml"] = false },
                StartupNotes = notes ?? [],
            });

    private static async Task<JsonObject> Values(TestServer s) =>
        JsonNode.Parse(await s.Client.GetStringAsync("/setting/values"))!.AsObject();

    private static async Task<HttpResponseMessage> Post(TestServer s, string json, string? bearer = null) =>
        await s.PostJsonAsync("/setting/values", json, bearer);

    private static async Task<int> StyleId(TestServer s)
    {
        var speakers = JsonNode.Parse(await s.Client.GetStringAsync("/speakers"))!.AsArray();
        return (int)speakers[0]!["styles"]![0]!["id"]!;
    }

    private static async Task Synthesize(TestServer s, int style)
    {
        var q = await s.Client.PostAsync($"/audio_query?text={Uri.EscapeDataString("こんにちは。")}&speaker={style}", null);
        var r = await s.PostJsonAsync($"/synthesis?speaker={style}", await q.Content.ReadAsStringAsync());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
    }

    [Fact]
    public async Task ThePageAndItsValuesAreServed()
    {
        await using var s = await Start(notes: ["note"]);
        var page = await s.Client.GetAsync("/setting");
        Assert.Equal(HttpStatusCode.OK, page.StatusCode);
        Assert.Equal("text/html", page.Content.Headers.ContentType?.MediaType);
        Assert.Contains("エンジンの設定", await page.Content.ReadAsStringAsync());

        var v = await Values(s);
        Assert.Equal("standard", (string?)v["settings"]!["quality"]);
        Assert.Equal("auto", (string?)v["settings"]!["gpu_backend"]);
        Assert.Equal("auto", (string?)v["settings"]!["gpu_precision"]);
        Assert.Equal("meanflow", (string?)v["settings"]!["cpu_v4_model"]);
        Assert.False((bool)v["needs_restart"]!);
        Assert.False((bool)v["use_gpu"]!);
        Assert.True((bool)v["devices"]!["cuda"]!);
        Assert.Equal("fake", (string?)v["backend"]);
        Assert.Equal("9.8.7", (string?)v["version"]);
        Assert.Equal("note", (string?)v["notes"]![0]);
    }

    [Fact]
    public async Task TheManifestLinksToThePageAtTheEnginesPort()
    {
        await using var s = await Start();
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        // The test server listens on port 0 (any free port); VOICEVOX passes the port it chose with --port.
        Assert.Equal("http://127.0.0.1:0/setting", (string?)manifest["url"]);
        var terms = (string)manifest["terms_of_service"]!;
        Assert.StartsWith("> **[エンジンの設定を開く](http://127.0.0.1:0/setting)**", terms);
        Assert.Contains("利用規約", terms);  // the packaged terms follow
    }

    [Theory]
    [InlineData("127.0.0.1", 50121, "http://127.0.0.1:50121/setting")]
    [InlineData("0.0.0.0", 50122, "http://127.0.0.1:50122/setting")]
    [InlineData("localhost", 50121, "http://localhost:50121/setting")]
    [InlineData("::1", 50121, "http://[::1]:50121/setting")]
    public void TheSettingsUrlIsReachableFromThisPc(string host, int port, string expected) =>
        Assert.Equal(expected, VoicevoxApi.SettingsUrl(host, port));

    [Fact]
    public async Task TheQualityAppliesToTheNextSynthesis()
    {
        await using var s = await Start();
        int style = await StyleId(s);

        await Synthesize(s, style);
        Assert.Null(s.Engine.Requests[^1].NumSteps);            // standard: the checkpoint's default
        Assert.Null(s.Engine.Requests[^1].MeanFlowNumSteps);

        var r = await Post(s, """{"quality":"fast"}""");
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.False((bool)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["needs_restart"]!);
        await Synthesize(s, style);
        Assert.Equal(20, s.Engine.Requests[^1].NumSteps);
        Assert.Equal(2, s.Engine.Requests[^1].MeanFlowNumSteps);

        await Post(s, """{"quality":"quality"}""");
        await Synthesize(s, style);
        Assert.Equal(64, s.Engine.Requests[^1].NumSteps);
        Assert.Equal(8, s.Engine.Requests[^1].MeanFlowNumSteps);
    }

    [Fact]
    public async Task StartUpSettingsAreSavedAndAskForARestart()
    {
        string file = TempFile();
        await using (var s = await Start(new VoicevoxSettingsStore(file)))
        {
            var r = await Post(s, """{"gpu_backend":"cuda","gpu_precision":"fp32"}""");
            Assert.Equal(HttpStatusCode.OK, r.StatusCode);
            var v = JsonNode.Parse(await r.Content.ReadAsStringAsync())!;
            Assert.True((bool)v["needs_restart"]!);
            Assert.Equal("cuda", (string?)v["settings"]!["gpu_backend"]);
            Assert.Equal("auto", (string?)v["running"]!["gpu_backend"]);
            Assert.Equal("standard", (string?)v["settings"]!["quality"]);   // keys left out are kept

            // Back to what the engine runs with: no restart needed.
            await Post(s, """{"gpu_backend":"auto","gpu_precision":"auto"}""");
            Assert.False((bool)(await Values(s))["needs_restart"]!);
            await Post(s, """{"cpu_v4_model":"standard"}""");
        }

        // The next start reads the file.
        var store = new VoicevoxSettingsStore(file);
        Assert.Null(store.LoadError);
        Assert.Equal("standard", store.Running.CpuV4Model);
        Assert.Equal("auto", store.Running.GpuBackend);
        Assert.False(File.Exists(file + ".tmp"));
    }

    [Theory]
    [InlineData("""{"quality":"best"}""", "quality")]
    [InlineData("""{"gpu_backend":"rocm"}""", "gpu_backend")]
    [InlineData("""{"gpu_precision":3}""", "gpu_precision")]
    [InlineData("""{"gpu_precision":"fp16"}""", "gpu_precision")]   // TorchSharp here has no fp16
    public async Task UnknownValuesAreRefused(string json, string key)
    {
        await using var s = await Start();
        var r = await Post(s, json);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
        Assert.Contains(key, await r.Content.ReadAsStringAsync());
        Assert.Equal("standard", (string?)(await Values(s))["settings"]!["quality"]);
        Assert.Equal("auto", (string?)(await Values(s))["settings"]!["gpu_backend"]);
    }

    [Fact]
    public async Task OnlyJsonIsAccepted()
    {
        // A form (which a page of any site could send without asking first) is refused.
        await using var s = await Start();
        var r = await s.Client.PostAsync("/setting/values", new StringContent("quality=fast", Encoding.UTF8, "application/x-www-form-urlencoded"));
        Assert.Equal(HttpStatusCode.UnsupportedMediaType, r.StatusCode);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, (await Post(s, "[1]")).StatusCode);
        Assert.Equal("standard", (string?)(await Values(s))["settings"]!["quality"]);
    }

    [Fact]
    public async Task APageOfAnotherSiteCannotChangeThem()
    {
        await using var s = await Start();
        var req = new HttpRequestMessage(HttpMethod.Post, "/setting/values")
        {
            Content = new StringContent("""{"quality":"fast"}""", Encoding.UTF8, "application/json"),
        };
        req.Headers.Add("Origin", "https://example.com");
        Assert.Equal(HttpStatusCode.Forbidden, (await s.Client.SendAsync(req)).StatusCode);
        Assert.Equal("standard", (string?)(await Values(s))["settings"]!["quality"]);
    }

    [Fact]
    public async Task WithAnApiKeyThePageOpensButTheValuesNeedTheKey()
    {
        await using var s = await Start(apiKey: "k");
        var page = await s.Client.GetAsync("/setting");
        Assert.Equal(HttpStatusCode.OK, page.StatusCode);
        // The page asks for the key when the values answer 401, and sends it with both reads and saves.
        string html = await page.Content.ReadAsStringAsync();
        Assert.Contains("id=\"key-box\"", html);
        Assert.Contains("headers.Authorization = `Bearer ${key}`", html);
        Assert.Equal(HttpStatusCode.Unauthorized, (await s.Client.GetAsync("/setting/values")).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await Post(s, """{"quality":"fast"}""")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await Post(s, """{"quality":"fast"}""", bearer: "k")).StatusCode);
    }

    [Fact]
    public async Task TwoSavesAtOnceKeepEachOthersChanges()
    {
        var store = new VoicevoxSettingsStore(null);
        using var merging = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var first = Task.Run(() => store.Update(current =>
        {
            merging.Set();
            release.Wait();
            return VoicevoxSettings.FromJson(JsonNode.Parse("""{"quality":"fast"}""")!.AsObject(), current);
        }));
        Assert.True(merging.Wait(TimeSpan.FromSeconds(10)));
        // A second save while the first is still merging waits for it, and merges into what it saved.
        var second = Task.Run(() => store.Update(current => VoicevoxSettings.FromJson(JsonNode.Parse("""{"song":"on"}""")!.AsObject(), current)));
        await Task.Delay(100);
        Assert.False(second.IsCompleted);
        release.Set();
        await Task.WhenAll(first, second);
        Assert.Equal("fast", store.Current.Quality);
        Assert.Equal("on", store.Current.Song);
    }

    [Fact]
    public void AFileThatCannotBeReadGivesTheDefaults()
    {
        string file = TempFile();
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        File.WriteAllText(file, "{ not json");
        var store = new VoicevoxSettingsStore(file);
        Assert.Equal(new VoicevoxSettings(), store.Running);
        Assert.Contains(file, store.LoadError);

        File.WriteAllText(file, """{"quality":"loud"}""");
        Assert.NotNull(new VoicevoxSettingsStore(file).LoadError);

        File.Delete(file);
        var missing = new VoicevoxSettingsStore(file);
        Assert.Null(missing.LoadError);
        Assert.Equal(new VoicevoxSettings(), missing.Running);
    }

    // ---- start-up options ----

    private static Dictionary<string, List<string>> Opts(params string[] argv) => Args.Parse(argv);

    private static List<string> Apply(Dictionary<string, List<string>> opts, VoicevoxSettings s, bool useGpu,
        bool nvidia = false, bool webgpu = false, Dictionary<string, string>? env = null) =>
        VoicevoxStartup.Apply(opts, s, useGpu, nvidia, webgpu, k => env?.GetValueOrDefault(k));

    [Fact]
    public void CpuModeCanUseTheStandardV4()
    {
        var opts = Opts("--voicevox");
        Assert.Empty(Apply(opts, new VoicevoxSettings { CpuV4Model = "standard" }, useGpu: false));
        Assert.Equal(VoicevoxStartup.StandardV4, Args.Str(opts, "hf-checkpoint"));

        // The default (MeanFlow) adds nothing: TtsBackend picks MeanFlow on the CPU.
        var plain = Opts("--voicevox");
        Assert.Empty(Apply(plain, new VoicevoxSettings(), useGpu: false));
        Assert.False(plain.ContainsKey("hf-checkpoint"));

        // A checkpoint given by hand (command line or environment) wins.
        var byHand = Opts("--voicevox", "--checkpoint", "x.safetensors");
        Assert.Single(Apply(byHand, new VoicevoxSettings { CpuV4Model = "standard" }, useGpu: false));
        Assert.False(byHand.ContainsKey("hf-checkpoint"));
        var byEnv = Opts("--voicevox");
        Assert.Single(Apply(byEnv, new VoicevoxSettings { CpuV4Model = "standard" }, useGpu: false,
            env: new() { ["IRODORI_HF_CHECKPOINT"] = "someone/model" }));
        Assert.False(byEnv.ContainsKey("hf-checkpoint"));
    }

    [Fact]
    public void GpuSettingsAreIgnoredInCpuMode()
    {
        var opts = Opts("--voicevox");
        Apply(opts, new VoicevoxSettings { GpuBackend = "cuda", GpuPrecision = "bf16" }, useGpu: false, nvidia: true);
        Assert.False(opts.ContainsKey("model-device"));
        Assert.False(opts.ContainsKey("model-precision"));
    }

    [Fact]
    public void GpuModeChoosesTheGpuKindWhenThePcHasIt()
    {
        var cuda = Opts("--voicevox", "--use_gpu");
        Assert.Empty(Apply(cuda, new VoicevoxSettings { GpuBackend = "cuda" }, useGpu: true, nvidia: true));
        Assert.Equal("cuda", Args.Str(cuda, "model-device"));

        var noNvidia = Opts("--voicevox", "--use_gpu");
        Assert.Single(Apply(noNvidia, new VoicevoxSettings { GpuBackend = "cuda" }, useGpu: true, nvidia: false, webgpu: true));
        Assert.False(noNvidia.ContainsKey("model-device"));

        var webgpu = Opts("--voicevox", "--use_gpu");
        Assert.Empty(Apply(webgpu, new VoicevoxSettings { GpuBackend = "webgpu" }, useGpu: true, nvidia: true, webgpu: true));
        Assert.True(webgpu.ContainsKey("onnx-auto"));
        Assert.Equal("webgpu", Args.Str(webgpu, "onnx-device"));
        Assert.True(webgpu.ContainsKey("no-cuda-download"));

        var noWebGpu = Opts("--voicevox", "--use_gpu");
        Assert.Single(Apply(noWebGpu, new VoicevoxSettings { GpuBackend = "webgpu" }, useGpu: true));
        Assert.False(noWebGpu.ContainsKey("onnx-auto"));

        var auto = Opts("--voicevox", "--use_gpu");
        Assert.Empty(Apply(auto, new VoicevoxSettings(), useGpu: true, nvidia: true, webgpu: true));
        Assert.Equal(3, auto.Count);  // the GPU kind left to the server; only the precision (below) added
    }

    [Fact]
    public void TheAutomaticPrecisionIsBf16OnCuda()
    {
        // The settings page's 自動（bf16）: given no precision, the server would run fp32 on CUDA.
        var opts = Opts("--voicevox", "--use_gpu");
        Assert.Empty(Apply(opts, new VoicevoxSettings(), useGpu: true, nvidia: true));
        Assert.Equal("auto", Args.Str(opts, "model-precision"));
        Assert.Equal("bf16", IrodoriTts.Hosting.TtsBackend.ModelPrecision(Args.Str(opts, "model-precision"), "cuda"));
        Assert.Equal("fp32", IrodoriTts.Hosting.TtsBackend.ModelPrecision(null, "cuda"));

        // A precision given by hand wins, without a note: the setting left it to the automatic choice.
        var byHand = Opts("--voicevox", "--use_gpu", "--model-precision", "fp32");
        Assert.Empty(Apply(byHand, new VoicevoxSettings(), useGpu: true, nvidia: true));
        Assert.Equal("fp32", Args.Str(byHand, "model-precision"));
        var byEnv = Opts("--voicevox", "--use_gpu");
        Assert.Empty(Apply(byEnv, new VoicevoxSettings(), useGpu: true, nvidia: true, env: new() { ["IRODORI_MODEL_PRECISION"] = "fp32" }));
        Assert.False(byEnv.ContainsKey("model-precision"));
    }

    [Fact]
    public void GpuOptionsGivenByHandWin()
    {
        var opts = Opts("--voicevox", "--use_gpu", "--model-device", "cpu", "--model-precision", "fp32");
        var notes = Apply(opts, new VoicevoxSettings { GpuBackend = "webgpu", GpuPrecision = "bf16" }, useGpu: true, nvidia: true, webgpu: true);
        Assert.Equal(2, notes.Count);
        Assert.Equal("cpu", Args.Str(opts, "model-device"));
        Assert.Equal("fp32", Args.Str(opts, "model-precision"));
        Assert.False(opts.ContainsKey("onnx-auto"));

        var precision = Opts("--voicevox", "--use_gpu");
        Assert.Empty(Apply(precision, new VoicevoxSettings { GpuPrecision = "fp32" }, useGpu: true, nvidia: true));
        Assert.Equal("fp32", Args.Str(precision, "model-precision"));
    }

    [Fact]
    public void ThePrecisionIsOnlyGivenWhenTheModelGoesOnCuda()
    {
        // WebGPU (ONNX), or no NVIDIA GPU (the model runs on the CPU): the precision would not apply there.
        var webgpu = Opts("--voicevox", "--use_gpu");
        Apply(webgpu, new VoicevoxSettings { GpuBackend = "webgpu", GpuPrecision = "fp32" }, useGpu: true, nvidia: true, webgpu: true);
        Assert.False(webgpu.ContainsKey("model-precision"));
        var noNvidia = Opts("--voicevox", "--use_gpu");
        Apply(noNvidia, new VoicevoxSettings { GpuPrecision = "fp32" }, useGpu: true, nvidia: false, webgpu: true);
        Assert.False(noNvidia.ContainsKey("model-precision"));
    }

    [Theory]
    [InlineData("auto", "auto")]
    [InlineData("bf16", "bf16")]
    [InlineData("fp32", "fp32")]
    public void AWebGpuSettingThatFallsBackToCudaKeepsThePrecision(string precision, string expected)
    {
        // No discrete WebGPU GPU on an NVIDIA PC: the automatic choice puts the model on CUDA, where the precision applies.
        var opts = Opts("--voicevox", "--use_gpu");
        Assert.Single(Apply(opts, new VoicevoxSettings { GpuBackend = "webgpu", GpuPrecision = precision }, useGpu: true, nvidia: true, webgpu: false));
        Assert.False(opts.ContainsKey("onnx-device"));
        Assert.Equal(expected, Args.Str(opts, "model-precision"));
    }
}
