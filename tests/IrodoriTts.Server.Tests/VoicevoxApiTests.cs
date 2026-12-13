using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using IrodoriTts.Audio;
using IrodoriTts.Server.Voicevox;

namespace IrodoriTts.Server.Tests;

/// <summary>The VOICEVOX ENGINE compatible API (--voicevox), as the VOICEVOX editor calls it.</summary>
public class VoicevoxApiTests
{
    private static Task<TestServer> Start(IReadOnlyDictionary<string, ISpeechEngine>? extra = null, ISpeechEngine? main = null) =>
        TestServer.StartAsync(
            prepareVoices: dir =>
            {
                TestServer.WriteWav(Path.Combine(dir, "alice.wav"));
                TestServer.WriteWav(Path.Combine(dir, "bob.wav"));
            },
            extraModels: extra,
            voicevox: new VoicevoxOptions { EngineVersion = "9.8.7", LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir") },
            mainEngine: main);

    private static async Task<JsonArray> Speakers(TestServer s) =>
        JsonNode.Parse(await s.Client.GetStringAsync("/speakers"))!.AsArray();

    private static async Task<int> StyleId(TestServer s, string voice, string styleName)
    {
        var speaker = (await Speakers(s)).First(x => (string)x!["name"]! == voice)!;
        return (int)speaker["styles"]!.AsArray().First(x => (string)x!["name"]! == styleName)!["id"]!;
    }

    private static async Task<JsonObject> AudioQuery(TestServer s, string text, int style)
    {
        var r = await s.Client.PostAsync($"/audio_query?text={Uri.EscapeDataString(text)}&speaker={style}", null);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        return JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsObject();
    }

    private static Task<HttpResponseMessage> Synthesis(TestServer s, JsonObject query, int style) =>
        s.PostJsonAsync($"/synthesis?speaker={style}", query.ToJsonString());

    [Fact]
    public async Task VersionAndManifest()
    {
        await using var s = await Start();
        Assert.Equal("9.8.7", JsonNode.Parse(await s.Client.GetStringAsync("/version"))!.GetValue<string>());
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.Equal("Irodori-TTS", (string?)manifest["name"]);
        Assert.Equal(48000, (int)manifest["default_sampling_rate"]!);
        Assert.True((bool)manifest["supported_features"]!["adjust_speed_scale"]!);
        Assert.False((bool)manifest["supported_features"]!["adjust_mora_pitch"]!);
        Assert.False((bool)manifest["supported_features"]!["sing"]!);
        Assert.StartsWith("iVBORw0KGgo", (string?)manifest["icon"]);  // PNG
        Assert.NotEmpty((string?)manifest["terms_of_service"] ?? "");
        Assert.NotEmpty(manifest["update_infos"]!.AsArray());
    }

    [Fact]
    public async Task Speakers_AreTheVoicesWithAStylePerModel()
    {
        await using var s = await Start(new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = new FakeEngine(), ["irodori-tts-v5-mf"] = new FakeEngine() });
        var speakers = await Speakers(s);
        Assert.Equal(new[] { "alice", "bob" }, speakers.Select(x => (string)x!["name"]!));  // "none" is left out
        var styles = speakers[0]!["styles"]!.AsArray();
        Assert.Equal(new[] { "v4", "v5", "v5 高速" }, styles.Select(x => (string)x!["name"]!));
        Assert.All(styles, x => Assert.Equal("talk", (string?)x!["type"]));
        var ids = speakers.SelectMany(x => x!["styles"]!.AsArray()).Select(x => (int)x!["id"]!).ToList();
        Assert.Equal(ids.Count, ids.Distinct().Count());

        // Ids and UUIDs do not change between calls (or restarts: they come from the names).
        var again = await Speakers(s);
        Assert.Equal(speakers.ToJsonString(), again.ToJsonString());
        Assert.Equal(VoicevoxCatalog.SpeakerUuid("alice"), (string?)speakers[0]!["speaker_uuid"]);

        var info = JsonNode.Parse(await s.Client.GetStringAsync($"/speaker_info?speaker_uuid={speakers[0]!["speaker_uuid"]}"))!;
        Assert.Equal(3, info["style_infos"]!.AsArray().Count);
        Assert.Equal(Convert.FromBase64String((string)info["portrait"]!)[..8], new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A });
        Assert.Single(info["style_infos"]![0]!["voice_samples"]!.AsArray());  // the reference clip
        Assert.Contains("alice", (string?)info["policy"]);
    }

    [Fact]
    public async Task AudioQuery_Synthesis_CarriesTheTextToTheModelOfTheStyle()
    {
        var v5 = new FakeEngine();
        await using var s = await Start(new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = v5 });
        int style = await StyleId(s, "bob", "v5");
        const string text = "今日は良い天気ですね。散歩に行きましょう！";
        var query = await AudioQuery(s, text, style);
        Assert.Equal(2, query["accent_phrases"]!.AsArray().Count);
        Assert.Equal("。", (string?)query["accent_phrases"]![0]!["pause_mora"]!["text"]);

        query["speedScale"] = 1.25;
        var r = await Synthesis(s, query, style);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("audio/wav", r.Content.Headers.ContentType?.MediaType);
        var req = Assert.Single(v5.Requests);
        Assert.Empty(s.Engine.Requests);
        Assert.Equal(text, req.Text);
        Assert.EndsWith("bob.wav", Assert.Single(req.RefWavs!));
        Assert.Equal(VoicevoxCatalog.StableSeed(text, style), req.Seed);

        // The same query gives the same seed (VOICEVOX expects the same audio again).
        await Synthesis(s, query, style);
        Assert.Equal(v5.Requests[0].Seed, v5.Requests[1].Seed);
    }

    [Fact]
    public async Task Synthesis_AppliesTheOutputSettings()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "テスト。", style);
        query["prePhonemeLength"] = 0.5;
        query["postPhonemeLength"] = 0.25;
        query["outputSamplingRate"] = 24000;
        query["outputStereo"] = true;
        query["volumeScale"] = 2.0;
        var r = await Synthesis(s, query, style);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var wav = WavFile.Read(await r.Content.ReadAsStreamAsync());
        Assert.Equal(24000, wav.SampleRate);
        Assert.Equal(2, wav.Channels);
        // 0.5 s + the engine's 0.5 s + 0.25 s
        Assert.InRange(wav.Length, 24000 * 1.25 - 2, 24000 * 1.25 + 2);
        Assert.True(wav.Samples[0].Take(24000 * 45 / 100).All(x => x == 0));   // leading silence
        Assert.True(wav.Samples[0].Max() > 0.45);                              // the 0.25 tone doubled
    }

    [Fact]
    public async Task EmptyQuery_GivesSilence()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "", style);
        Assert.Empty(query["accent_phrases"]!.AsArray());
        var r = await Synthesis(s, query, style);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Empty(s.Engine.Requests);
    }

    [Fact]
    public async Task UnknownStyle_Is404WithDetail()
    {
        await using var s = await Start();
        var r = await s.Client.PostAsync("/audio_query?text=a&speaker=12345", null);
        Assert.Equal(HttpStatusCode.NotFound, r.StatusCode);
        Assert.NotNull(JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
    }

    [Fact]
    public async Task MoraEndpoints_ReturnThePhrasesUnchanged()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var phrases = (await AudioQuery(s, "こんにちは、世界。", style))["accent_phrases"]!.ToJsonString();
        foreach (var path in new[] { "/mora_data", "/mora_length", "/mora_pitch" })
        {
            var r = await s.PostJsonAsync($"{path}?speaker={style}", phrases);
            Assert.Equal(HttpStatusCode.OK, r.StatusCode);
            Assert.Equal(JsonNode.Parse(phrases)!.ToJsonString(), JsonNode.Parse(await r.Content.ReadAsStringAsync())!.ToJsonString());
        }
    }

    [Fact]
    public async Task Cors_AllowsTheEditor()
    {
        await using var s = await Start();
        var preflight = new HttpRequestMessage(HttpMethod.Options, "/synthesis?speaker=1");
        preflight.Headers.Add("Origin", "app://.");
        preflight.Headers.Add("Access-Control-Request-Method", "POST");
        preflight.Headers.Add("Access-Control-Request-Headers", "content-type");
        var r = await s.Client.SendAsync(preflight);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("app://.", r.Headers.GetValues("Access-Control-Allow-Origin").Single());

        var other = new HttpRequestMessage(HttpMethod.Get, "/version");
        other.Headers.Add("Origin", "https://example.com");
        Assert.False((await s.Client.SendAsync(other)).Headers.Contains("Access-Control-Allow-Origin"));
    }

    [Fact]
    public async Task WhileTheModelLoads_TheEngineAnswersAndSynthesisWaits()
    {
        var loaded = new TaskCompletionSource<ISpeechEngine>(TaskCreationOptions.RunContinuationsAsynchronously);
        var fake = new FakeEngine();
        await using var s = await Start(main: new PendingEngine(loaded.Task, "irodori-tts"));
        Assert.Equal(HttpStatusCode.OK, (await s.Client.GetAsync("/version")).StatusCode);
        int style = await StyleId(s, "alice", "v4");
        Assert.False(JsonNode.Parse(await s.Client.GetStringAsync($"/is_initialized_speaker?speaker={style}"))!.GetValue<bool>());
        Assert.Equal("loading", (string?)JsonNode.Parse(await s.Client.GetStringAsync("/health"))!["models"]![0]!["status"]);

        var synthesis = Synthesis(s, await AudioQuery(s, "まだかな。", style), style);
        await Task.Delay(200);
        Assert.False(synthesis.IsCompleted);
        loaded.SetResult(fake);
        Assert.Equal(HttpStatusCode.OK, (await synthesis).StatusCode);
        Assert.Single(fake.Requests);
        Assert.True(JsonNode.Parse(await s.Client.GetStringAsync($"/is_initialized_speaker?speaker={style}"))!.GetValue<bool>());
    }

    [Fact]
    public async Task ConnectWaves_JoinsThem()
    {
        await using var s = await Start();
        string Wav(int frames)
        {
            using var m = new MemoryStream();
            WavFile.WritePcm16(m, [new float[frames]], 24000);
            return Convert.ToBase64String(m.ToArray());
        }
        var r = await s.PostJsonAsync("/connect_waves", new JsonArray(Wav(100), Wav(50)).ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var wav = WavFile.Read(await r.Content.ReadAsStreamAsync());
        Assert.Equal(150, wav.Length);
        Assert.Equal(24000, wav.SampleRate);
    }

    [Theory]
    [InlineData("こんにちは、世界。")]
    [InlineData("Hello world, this is a test.")]
    [InlineData("あははっ🤭、それ本当？…😮‍💨まぁ、いいけど")]
    [InlineData("、先頭が句読点")]
    [InlineData("「かっこ」と   空白  ")]
    public void Text_SurvivesTheAccentPhrases(string text)
    {
        var phrases = VoicevoxText.ToAccentPhrases(text);
        Assert.Equal(text.Trim(), VoicevoxText.FromAccentPhrases(JsonNode.Parse(phrases.ToJsonString())));
        Assert.All(phrases, p => Assert.InRange((int)p!["accent"]!, 1, p["moras"]!.AsArray().Count));
    }

    [Fact]
    public void Kana_DropsTheAccentMarks()
    {
        var phrases = VoicevoxText.ToAccentPhrases("コンニチワ'/セ'カイ、", isKana: true);
        Assert.Equal("コンニチワセカイ、", VoicevoxText.FromAccentPhrases(phrases));
    }

    [Fact]
    public void GeneratedIcon_IsAPng()
    {
        var png = PngImage.VoiceIcon(12345, 64);
        Assert.Equal(new byte[] { 0x89, 0x50, 0x4E, 0x47 }, png[..4]);
        Assert.Equal(Encoding.ASCII.GetBytes("IEND"), png[^8..^4]);
    }
}
