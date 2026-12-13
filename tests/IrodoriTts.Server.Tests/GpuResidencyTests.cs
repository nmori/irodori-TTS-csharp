using System.Net;
using System.Text.Json.Nodes;

namespace IrodoriTts.Server.Tests;

/// <summary>
/// How the main model and v5 are placed on one GPU (<see cref="GpuResidency"/>): as configured when both fit, else
/// both in their memory-saving form, else only the model in use.
/// </summary>
public class GpuResidencyTests
{
    private const long MB = 1048576;

    /// <summary>An engine that records its loads and unloads in a shared log.</summary>
    private sealed class Concurrency
    {
        public int Active;
        public int Max;
    }

    private sealed class TrackedEngine(string name, List<string> events, Concurrency? concurrency = null) : ISpeechEngine, IDisposable
    {
        private readonly Concurrency _c = concurrency ?? new Concurrency();
        public string Description => name;
        public bool IsMeanFlow => false;

        public SamplingResult Synthesize(SamplingRequest request)
        {
            int now = Interlocked.Increment(ref _c.Active);
            lock (_c) _c.Max = Math.Max(_c.Max, now);
            Thread.Sleep(20);
            Interlocked.Decrement(ref _c.Active);
            return new SamplingResult
            {
                Audio = new float[10], Audios = [new float[10]], SampleRate = 48000,
                StageTimings = [], TotalToDecode = 0, UsedSeed = 0, Messages = [],
            };
        }

        public void Dispose()
        {
            lock (events) events.Add("unload " + name);
        }
    }

    /// <summary>A model of <paramref name="configured"/> MB (<paramref name="saving"/> MB in its memory-saving form).</summary>
    private static ResidentModel Model(GpuResidency gpu, string name, long configured, long saving, List<string> events, bool loaded = false)
    {
        ISpeechEngine Load(bool memorySaving)
        {
            string id = name + (memorySaving ? " saving" : " configured");
            lock (events) events.Add("load " + id);
            return new TrackedEngine(id, events);
        }
        return new ResidentModel(gpu, name, Load, s => (s ? saving : configured) * MB,
            loaded ? new TrackedEngine(name + " configured", events) : null);
    }

    private static readonly SamplingRequest Request = new() { Text = "テスト", NoRef = true };

    // main: 3000 MB as configured (fp32), 1500 MB saving; v5: 1400 / 1300 MB; codec 300 MB; workspace 1500 MB.
    private static (GpuResidency Gpu, ResidentModel Main, ResidentModel V5, List<string> Events) Setup(long? budgetMb)
    {
        var events = new List<string>();
        var gpu = new GpuResidency(budgetMb * MB, 1500 * MB, _ => { }) { SharedBytes = 300 * MB };
        var main = Model(gpu, "main", 3000, 1500, events, loaded: true);
        var v5 = Model(gpu, "v5", 1400, 1300, events);
        return (gpu, main, v5, events);
    }

    [Fact]
    public void BothFit_LoadsAsConfigured()
    {
        var (_, main, v5, events) = Setup(budgetMb: 8000);   // 3000 + 1400 + 300 + 1500 = 6200
        v5.EnsureLoaded();
        Assert.Equal(["load v5 configured"], events);
        Assert.True(main.IsLoaded);
        Assert.False(main.MemorySaving);
        Assert.False(v5.MemorySaving);
    }

    [Fact]
    public void NotAsConfigured_LoadsBothInTheMemorySavingForm()
    {
        var (_, main, v5, events) = Setup(budgetMb: 5000);   // configured 6200 > 5000; saving 1500 + 1300 + 1800 = 4600
        v5.EnsureLoaded();
        Assert.Equal(["unload main configured", "load main saving", "load v5 saving"], events);
        Assert.True(main.MemorySaving && main.IsLoaded);
        Assert.True(v5.MemorySaving && v5.IsLoaded);

        // Both stay: no further loads.
        main.Synthesize(Request);
        v5.Synthesize(Request);
        Assert.Equal(3, events.Count);
    }

    [Fact]
    public void NotEvenSaving_KeepsOnlyTheModelInUse()
    {
        var (_, main, v5, events) = Setup(budgetMb: 4000);   // saving 4600 > 4000
        v5.Synthesize(Request);                              // v5 alone: 1400 + 1800 = 3200 fits as configured
        Assert.Equal(["unload main configured", "load v5 configured"], events);
        Assert.False(main.IsLoaded);
        Assert.Contains("off the GPU", main.Description);

        main.Synthesize(Request);                            // main alone: 3000 + 1800 = 4800 > 4000 -> saving
        Assert.Equal(["unload main configured", "load v5 configured", "unload v5 configured", "load main saving"], events);
        Assert.True(main.MemorySaving);
        Assert.False(v5.IsLoaded);

        v5.Synthesize(Request);
        Assert.Equal("load v5 configured", events[^1]);
        Assert.Equal("unload main saving", events[^2]);
    }

    [Fact]
    public void NoBudget_LoadsAsConfiguredAndKeepsEverything()
    {
        var (_, main, v5, events) = Setup(budgetMb: null);
        v5.Synthesize(Request);
        main.Synthesize(Request);
        Assert.Equal(["load v5 configured"], events);
        Assert.True(main.IsLoaded && v5.IsLoaded);
    }

    [Fact]
    public async Task ModelsSynthesizeOneAtATime()
    {
        var events = new List<string>();
        var both = new Concurrency();
        var gpu = new GpuResidency(null, 0, _ => { });
        var a = new TrackedEngine("a", events, both);
        var b = new TrackedEngine("b", events, both);
        var ma = new ResidentModel(gpu, "a", _ => a, _ => 0, a);
        var mb = new ResidentModel(gpu, "b", _ => b, _ => 0, b);
        var tasks = Enumerable.Range(0, 8).Select(i => Task.Run(() => (i % 2 == 0 ? ma : mb).Synthesize(Request))).ToArray();
        await Task.WhenAll(tasks);
        Assert.Equal(1, both.Max);
    }

    [Fact]
    public void Dispose_UnloadsAndForgets()
    {
        var (_, main, v5, events) = Setup(budgetMb: 4000);
        v5.EnsureLoaded();
        v5.Dispose();
        Assert.Equal("unload v5 configured", events[^1]);
        // v5 is no longer counted: main comes back as configured? It does not fit alone as configured (4800 > 4000).
        main.Synthesize(Request);
        Assert.Equal("load main saving", events[^1]);
    }

    [Fact]
    public void MainLoadedBeforeTheBudget_IsReloadedInTheMemorySavingFormWhenItDoesNotFit()
    {
        var (_, main, _, events) = Setup(budgetMb: 4000);   // main as configured: 3000 + 1800 = 4800 > 4000
        main.FitToBudget();
        Assert.Equal(["unload main configured", "load main saving"], events);
        Assert.True(main.IsLoaded && main.MemorySaving);

        var (_, fits, _, none) = Setup(budgetMb: 8000);
        fits.FitToBudget();
        Assert.Empty(none);
        Assert.False(fits.MemorySaving);
    }

    [Fact]
    public void MainAlreadyInBf16_IsNotLoadedAgain()
    {
        // Started with --model-precision bf16: the memory-saving form is no smaller, so reloading would gain nothing.
        var events = new List<string>();
        var gpu = new GpuResidency(2000 * MB, 1500 * MB, _ => { }) { SharedBytes = 300 * MB };
        var main = Model(gpu, "main", 1500, 1500, events, loaded: true);
        main.FitToBudget();
        Assert.Empty(events);
        Assert.True(main.IsLoaded);
    }

    [Fact]
    public async Task LoadEndpoint_PutsAModelTakenOffTheGpuBack()
    {
        var (_, main, v5, _) = Setup(budgetMb: 4000);
        v5.EnsureLoaded();   // takes main off the GPU
        Assert.False(main.IsLoaded);
        await using var s = await TestServer.StartAsync(mainEngine: main, extraModels: new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = v5 });
        var r = await s.Client.PostAsync("/v1/models/irodori-tts/load", null);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        for (int i = 0; i < 100 && !main.IsLoaded; i++) await Task.Delay(20);
        Assert.True(main.IsLoaded);
        Assert.False(v5.IsLoaded);
    }

    [Fact]
    public async Task VoicevoxInitialize_LoadsAModelTakenOffTheGpu()
    {
        var (_, main, v5, _) = Setup(budgetMb: 4000);
        await using var s = await TestServer.StartAsync(
            prepareVoices: dir => TestServer.WriteWav(Path.Combine(dir, "alice.wav")),
            mainEngine: main, extraModels: new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = v5 },
            voicevox: new Voicevox.VoicevoxOptions { EngineVersion = "1", LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir") });
        var styles = JsonNode.Parse(await s.Client.GetStringAsync("/speakers"))![0]!["styles"]!.AsArray();
        int v5Style = (int)styles.First(x => (string?)x!["name"] == "v5")!["id"]!;
        int mainStyle = (int)styles.First(x => (string?)x!["name"] == "v4")!["id"]!;

        Assert.False(JsonNode.Parse(await s.Client.GetStringAsync($"/is_initialized_speaker?speaker={v5Style}"))!.GetValue<bool>());
        Assert.Equal(HttpStatusCode.NoContent, (await s.Client.PostAsync($"/initialize_speaker?speaker={v5Style}", null)).StatusCode);
        Assert.True(v5.IsLoaded);
        Assert.True(JsonNode.Parse(await s.Client.GetStringAsync($"/is_initialized_speaker?speaker={v5Style}"))!.GetValue<bool>());
        // Loading v5 took main off the GPU: the editor is told so, and initializing it brings it back.
        Assert.False(JsonNode.Parse(await s.Client.GetStringAsync($"/is_initialized_speaker?speaker={mainStyle}"))!.GetValue<bool>());
        Assert.Equal(HttpStatusCode.NoContent, (await s.Client.PostAsync($"/initialize_speaker?speaker={mainStyle}", null)).StatusCode);
        Assert.True(main.IsLoaded);
    }

    [Fact]
    public async Task Health_ShowsWhereTheModelIs()
    {
        var (_, _, v5, _) = Setup(budgetMb: 4000);
        await using var s = await TestServer.StartAsync(extraModels: new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = v5 });
        var health = JsonNode.Parse(await s.Client.GetStringAsync("/health"))!;
        var model = health["models"]!.AsArray().First(m => (string?)m!["id"] == "irodori-tts-v5")!;
        Assert.False((bool)model["on_gpu"]!);
        v5.EnsureLoaded();
        health = JsonNode.Parse(await s.Client.GetStringAsync("/health"))!;
        model = health["models"]!.AsArray().First(m => (string?)m!["id"] == "irodori-tts-v5")!;
        Assert.True((bool)model["on_gpu"]!);
        Assert.False((bool)model["memory_saving"]!);
    }
}
