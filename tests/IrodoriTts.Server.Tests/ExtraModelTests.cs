using System.Net;
using System.Text.Json.Nodes;

namespace IrodoriTts.Server.Tests;

/// <summary>A second model (Irodori-TTS v5) served next to the first, picked by the request's <c>model</c>.</summary>
public class ExtraModelTests
{
    private static JsonObject Speech(string model) => new()
    {
        ["model"] = model,
        ["input"] = "テストです。",
        ["voice"] = "none",
    };

    [Fact]
    public async Task Speech_RoutesByModelName()
    {
        var v5 = new FakeEngine();
        await using var s = await TestServer.StartAsync(extraModels: new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = v5 });
        Assert.Equal(HttpStatusCode.OK, (await s.SpeechAsync(Speech("irodori-tts-v5"))).StatusCode);
        Assert.Single(v5.Requests);
        Assert.Empty(s.Engine.Requests);
        Assert.Equal(HttpStatusCode.OK, (await s.SpeechAsync(Speech("irodori-tts"))).StatusCode);
        Assert.Single(s.Engine.Requests);
    }

    [Fact]
    public async Task UnknownModel_ListsTheServedOnes()
    {
        await using var s = await TestServer.StartAsync(extraModels: new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = new FakeEngine() });
        var r = await s.SpeechAsync(Speech("other"));
        Assert.Equal(HttpStatusCode.NotFound, r.StatusCode);
        Assert.Contains("'irodori-tts-v5'", await r.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task ModelsAndHealth_ListEveryModel()
    {
        var lazy = new LazyEngine(() => new FakeEngine(), "irodori-tts-v5");
        await using var s = await TestServer.StartAsync(extraModels: new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = lazy });
        var models = JsonNode.Parse(await s.Client.GetStringAsync("/v1/models"))!["data"]!.AsArray().Select(m => (string)m!["id"]!).ToList();
        Assert.Equal(new[] { "irodori-tts", "irodori-tts-v5" }, models);
        var health = JsonNode.Parse(await s.Client.GetStringAsync("/health"))!;
        Assert.Equal("not_loaded", (string?)health["models"]![1]!["status"]);
        Assert.Equal("loaded", (string?)health["models"]![0]!["status"]);
    }

    [Fact]
    public async Task V5Options_ReachTheRequest()
    {
        var v5 = new FakeEngine();
        await using var s = await TestServer.StartAsync(extraModels: new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = v5 });
        var body = Speech("irodori-tts-v5");
        body["irodori"] = new JsonObject
        {
            ["voice_caption"] = "落ち着いた女性の声",
            ["style_caption"] = "ささやくように",
            ["cfg_scale_tag"] = 4.0,
            ["cfg_min_t_style"] = 0.6,
            ["max_style_len"] = 64,
        };
        Assert.Equal(HttpStatusCode.OK, (await s.SpeechAsync(body)).StatusCode);
        var req = Assert.Single(v5.Requests);
        Assert.Equal("落ち着いた女性の声", req.VoiceCaption);
        Assert.Equal("ささやくように", req.StyleCaption);
        Assert.Equal(4.0, req.CfgScaleTag);
        Assert.Equal(0.6, req.CfgMinTStyle);
        Assert.Equal(64, req.MaxStyleLen);
    }

    [Fact]
    public async Task LoadEndpoint_LoadsInTheBackground()
    {
        var gate = new ManualResetEventSlim();
        var lazy = new LazyEngine(() => { gate.Wait(); return new FakeEngine(); }, "irodori-tts-v5");
        await using var s = await TestServer.StartAsync(extraModels: new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = lazy });
        var r = await s.Client.PostAsync("/v1/models/irodori-tts-v5/load", null);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("loading", (string?)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["status"]);
        gate.Set();
        await lazy.StartLoading();
        for (int i = 0; i < 50 && lazy.Status != "loaded"; i++) await Task.Delay(20);
        Assert.Equal("loaded", lazy.Status);
        Assert.Equal(HttpStatusCode.NotFound, (await s.Client.PostAsync("/v1/models/nothing/load", null)).StatusCode);
    }

    [Fact]
    public void LazyEngine_LoadsOnceOnFirstUse_AndRetriesAfterAFailure()
    {
        int loads = 0;
        bool fail = true;
        var lazy = new LazyEngine(() =>
        {
            loads++;
            if (fail) throw new InvalidDataException("broken download");
            return new FakeEngine();
        }, "v5");
        Assert.Null(lazy.Loaded);
        Assert.Throws<InvalidDataException>(() => lazy.Synthesize(new SamplingRequest { Text = "a" }));
        for (int i = 0; i < 50 && lazy.Status != "failed"; i++) Thread.Sleep(20);
        Assert.Equal("failed", lazy.Status);
        Assert.Equal("broken download", lazy.Error);
        fail = false;
        lazy.Synthesize(new SamplingRequest { Text = "a" });
        lazy.Synthesize(new SamplingRequest { Text = "b" });
        Assert.Equal(2, loads);
        Assert.Equal("fake", lazy.Description);
    }
}
