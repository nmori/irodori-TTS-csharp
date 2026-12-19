using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using IrodoriTts.Audio;
using IrodoriTts.Server.Voicevox;

namespace IrodoriTts.Server.Tests;

/// <summary>The VOICEVOX ENGINE compatible API (--voicevox), as the VOICEVOX editor calls it.</summary>
public class VoicevoxApiTests
{
    private static Task<TestServer> Start(IReadOnlyDictionary<string, ISpeechEngine>? extra = null, ISpeechEngine? main = null, string? apiKey = null) =>
        TestServer.StartAsync(
            apiKey: apiKey,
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
        Assert.All(styles, x => Assert.Equal("streaming_talk", (string?)x!["type"]));   // the editor plays them by streaming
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

        var local = new HttpRequestMessage(HttpMethod.Get, "/version");
        local.Headers.Add("Origin", "http://localhost:5173");
        r = await s.Client.SendAsync(local);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("http://localhost:5173", r.Headers.GetValues("Access-Control-Allow-Origin").Single());
    }

    [Fact]
    public async Task OtherSites_AreRefused()
    {
        // A page elsewhere could send a "simple" request (text/plain, no preflight): it must not reach the model.
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "テスト。", style);
        foreach (var origin in new[] { "https://example.com", "null", "http://localhost.example.com" })
        {
            var simple = new HttpRequestMessage(HttpMethod.Post, $"/synthesis?speaker={style}")
            {
                Content = new StringContent(query.ToJsonString(), Encoding.UTF8, "text/plain"),
            };
            simple.Headers.Add("Origin", origin);
            var r = await s.Client.SendAsync(simple);
            Assert.Equal(HttpStatusCode.Forbidden, r.StatusCode);
            Assert.False(r.Headers.Contains("Access-Control-Allow-Origin"));

            var init = new HttpRequestMessage(HttpMethod.Post, $"/initialize_speaker?speaker={style}");
            init.Headers.Add("Origin", origin);
            Assert.Equal(HttpStatusCode.Forbidden, (await s.Client.SendAsync(init)).StatusCode);
        }
        Assert.Empty(s.Engine.Requests);

        // The server's own pages (the studio) are its own origin.
        var own = new HttpRequestMessage(HttpMethod.Get, "/speakers");
        own.Headers.Add("Origin", s.Client.BaseAddress!.GetLeftPart(UriPartial.Authority));
        Assert.Equal(HttpStatusCode.OK, (await s.Client.SendAsync(own)).StatusCode);
    }

    [Fact]
    public async Task ApiKey_CoversTheVoicevoxApi_ButNotThePreflight()
    {
        await using var s = await Start(apiKey: "secret");
        Assert.Equal(HttpStatusCode.Unauthorized, (await s.Client.GetAsync("/speakers")).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await s.Client.PostAsync("/audio_query?text=a&speaker=1", null)).StatusCode);
        var withKey = new HttpRequestMessage(HttpMethod.Get, "/speakers");
        withKey.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", "secret");
        Assert.Equal(HttpStatusCode.OK, (await s.Client.SendAsync(withKey)).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await s.Client.GetAsync("/health")).StatusCode);

        var preflight = new HttpRequestMessage(HttpMethod.Options, "/speakers");
        preflight.Headers.Add("Origin", "app://.");
        preflight.Headers.Add("Access-Control-Request-Method", "GET");
        preflight.Headers.Add("Access-Control-Request-Headers", "authorization");
        var r = await s.Client.SendAsync(preflight);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("app://.", r.Headers.GetValues("Access-Control-Allow-Origin").Single());
    }

    [Theory]
    [InlineData("prePhonemeLength", 1e9)]
    [InlineData("postPhonemeLength", 31.0)]
    [InlineData("prePhonemeLength", -1.0)]
    [InlineData("volumeScale", -1.0)]
    [InlineData("outputSamplingRate", 1e12)]
    [InlineData("outputSamplingRate", 16001.0)]   // would need a multi-GB resampling kernel
    [InlineData("outputSamplingRate", 48001.0)]
    [InlineData("outputSamplingRate", 44100.5)]
    public async Task OutOfRangeSettings_Are422(string key, double value)
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "テスト。", style);
        query[key] = value;
        var r = await Synthesis(s, query, style);
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
        Assert.NotNull(JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
        Assert.Empty(s.Engine.Requests);
    }

    [Fact]
    public async Task TooLongTextOrTooManyQueries_Are422()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "あ", style);
        query["accent_phrases"] = VoicevoxText.ToAccentPhrases(new string('あ', ServerApp.MaxInputChars + 1));
        Assert.Equal((HttpStatusCode)422, (await Synthesis(s, query, style)).StatusCode);

        var small = await AudioQuery(s, "あ", style);
        var many = new JsonArray(Enumerable.Range(0, VoicevoxApi.MaxMultiSynthesis + 1).Select(_ => (JsonNode)small.DeepClone()).ToArray());
        Assert.Equal((HttpStatusCode)422, (await s.PostJsonAsync($"/multi_synthesis?speaker={style}", many.ToJsonString())).StatusCode);
        Assert.Empty(s.Engine.Requests);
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

    [Theory]
    [InlineData("/multi_synthesis?speaker={0}")]
    [InlineData("/connect_waves")]
    [InlineData("/morphable_targets")]
    public async Task ListEndpoints_AnswerMalformedJsonWith422(string path)
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var r = await s.PostJsonAsync(string.Format(System.Globalization.CultureInfo.InvariantCulture, path, style), "[1, ");
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
        Assert.NotNull(JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
    }

    [Theory]
    [InlineData("[null]")]
    [InlineData("[1]")]
    [InlineData("[{}]")]
    public async Task ConnectWaves_RefusesItemsThatAreNotBase64Strings(string body)
    {
        await using var s = await Start();
        var r = await s.PostJsonAsync("/connect_waves", body);
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
    }

    [Fact]
    public async Task ConnectWaves_RefusesUnrelatedSampleRates()
    {
        await using var s = await Start();
        string Wav(int rate)
        {
            using var m = new MemoryStream();
            WavFile.WritePcm16(m, [new float[100]], rate);
            return Convert.ToBase64String(m.ToArray());
        }
        var r = await s.PostJsonAsync("/connect_waves", new JsonArray(Wav(48000), Wav(16001)).ToJsonString());
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
        // Common rates still mix.
        r = await s.PostJsonAsync("/connect_waves", new JsonArray(Wav(48000), Wav(44100)).ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
    }

    [Theory]
    [InlineData(0)]    // no sample size
    [InlineData(12)]   // one the reader does not decode
    public async Task ConnectWaves_RefusesAWavOfAnUnsupportedSampleSize(int bits)
    {
        await using var s = await Start();
        using var m = new MemoryStream();
        WavFile.WritePcm16(m, [new float[100]], 24000);
        string wav = Convert.ToBase64String(WithBitsPerSample(m.ToArray(), bits));
        var r = await s.PostJsonAsync("/connect_waves", new JsonArray(wav).ToJsonString());
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
        Assert.Contains("WAV", (string?)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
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
    public async Task SpeakerInfo_AsUrls_ServesTheFiles()
    {
        await using var s = await Start();
        var uuid = (string)(await Speakers(s))[0]!["speaker_uuid"]!;
        var info = JsonNode.Parse(await s.Client.GetStringAsync($"/speaker_info?speaker_uuid={uuid}&resource_format=url"))!;
        string portrait = (string)info["portrait"]!;
        Assert.StartsWith(s.Client.BaseAddress!.GetLeftPart(UriPartial.Authority) + "/_resources/", portrait);
        var png = await s.Client.GetAsync(portrait);
        Assert.Equal(HttpStatusCode.OK, png.StatusCode);
        Assert.Equal("image/png", png.Content.Headers.ContentType?.MediaType);
        Assert.Equal("max-age=2592000", png.Headers.CacheControl?.ToString());
        var bytes = await png.Content.ReadAsByteArrayAsync();
        Assert.EndsWith(Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes)), portrait);

        var sample = (string)info["style_infos"]![0]!["voice_samples"]![0]!;
        var wav = WavFile.Read(new MemoryStream(await s.Client.GetByteArrayAsync(sample)));
        Assert.Equal(16000, wav.SampleRate);

        Assert.Equal(HttpStatusCode.NotFound, (await s.Client.GetAsync("/_resources/" + new string('0', 64))).StatusCode);
        Assert.Equal((HttpStatusCode)422, (await s.Client.GetAsync($"/speaker_info?speaker_uuid={uuid}&resource_format=png")).StatusCode);
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.True((bool)manifest["supported_features"]!["return_resource_url"]!);
    }

    [Fact]
    public async Task UserDict_AddRewriteDelete_AndTheReadingReachesTheModel()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var add = await s.Client.PostAsync("/user_dict_word?surface=VOICEVOX&pronunciation=ボイスボックス&accent_type=5&priority=7", null);
        Assert.Equal(HttpStatusCode.OK, add.StatusCode);
        string id = JsonNode.Parse(await add.Content.ReadAsStringAsync())!.GetValue<string>();
        var dict = JsonNode.Parse(await s.Client.GetStringAsync("/user_dict"))!;
        var word = dict[id]!;
        Assert.Equal("ＶＯＩＣＥＶＯＸ", (string?)word["surface"]);   // stored in full width, as VOICEVOX does
        Assert.Equal(7, (int)word["mora_count"]!);   // ボ・イ・ス・ボ・ッ・ク・ス
        Assert.Equal("固有名詞", (string?)word["part_of_speech_detail_1"]);

        // Half-width text matches the full-width surface; the reading is what the model gets.
        var query = await AudioQuery(s, "VOICEVOXで読む。", style);
        Assert.Equal("ボイスボックスで読む。", VoicevoxText.FromAccentPhrases(query["accent_phrases"]));
        await Synthesis(s, query, style);
        Assert.Equal("ボイスボックスで読む。", Assert.Single(s.Engine.Requests).Text);
        // Kana input is the reading already.
        var kana = JsonNode.Parse(await (await s.Client.PostAsync($"/accent_phrases?text={Uri.EscapeDataString("VOICEVOX")}&speaker={style}&is_kana=true", null)).Content.ReadAsStringAsync());
        Assert.Equal("VOICEVOX", VoicevoxText.FromAccentPhrases(kana));

        var put = new HttpRequestMessage(HttpMethod.Put, $"/user_dict_word/{id}?surface=VOICEVOX&pronunciation=ボイボ&accent_type=1");
        Assert.Equal(HttpStatusCode.NoContent, (await s.Client.SendAsync(put)).StatusCode);
        Assert.Equal("ボイボで読む。", VoicevoxText.FromAccentPhrases((await AudioQuery(s, "VOICEVOXで読む。", style))["accent_phrases"]));

        Assert.Equal(HttpStatusCode.NoContent, (await s.Client.DeleteAsync($"/user_dict_word/{id}")).StatusCode);
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/user_dict"))!.AsObject());
        Assert.Equal((HttpStatusCode)422, (await s.Client.DeleteAsync($"/user_dict_word/{id}")).StatusCode);
    }

    [Theory]
    [InlineData("surface=a&pronunciation=ひらがな&accent_type=0")]      // not katakana
    [InlineData("surface=a&pronunciation=キャァ&accent_type=0")]        // two small kana in a row
    [InlineData("surface=a&pronunciation=アイ&accent_type=3")]          // accent past the last mora
    [InlineData("surface=a&pronunciation=アイ&accent_type=1&priority=11")]
    [InlineData("surface=a&pronunciation=アイ&accent_type=1&word_type=ADVERB")]
    [InlineData("surface=a,b&pronunciation=ア,イ&accent_type=1")]
    public async Task UserDict_RefusesWhatVoicevoxRefuses(string query)
    {
        await using var s = await Start();
        Assert.Equal((HttpStatusCode)422, (await s.Client.PostAsync("/user_dict_word?" + query, null)).StatusCode);
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/user_dict"))!.AsObject());
    }

    [Fact]
    public async Task UserDict_ImportAsTheEditorSyncsIt()
    {
        await using var s = await Start();
        string id = Guid.NewGuid().ToString();
        JsonObject Word(string pronunciation) => new()
        {
            ["surface"] = "ｔｅｓｔ", ["priority"] = 5, ["context_id"] = 1348, ["part_of_speech"] = "名詞",
            ["part_of_speech_detail_1"] = "固有名詞", ["part_of_speech_detail_2"] = "一般", ["part_of_speech_detail_3"] = "*",
            ["inflectional_type"] = "*", ["inflectional_form"] = "*", ["stem"] = "*", ["yomi"] = pronunciation,
            ["pronunciation"] = pronunciation, ["accent_type"] = 1, ["mora_count"] = 3, ["accent_associative_rule"] = "*",
        };
        var r = await s.PostJsonAsync("/import_user_dict?override=true", new JsonObject { [id] = Word("テスト") }.ToJsonString());
        Assert.Equal(HttpStatusCode.NoContent, r.StatusCode);
        // Without override an existing word stays.
        await s.PostJsonAsync("/import_user_dict?override=false", new JsonObject { [id] = Word("テストー") }.ToJsonString());
        Assert.Equal("テスト", (string?)JsonNode.Parse(await s.Client.GetStringAsync("/user_dict"))![id]!["pronunciation"]);
        await s.PostJsonAsync("/import_user_dict?override=true", new JsonObject { [id] = Word("テストー") }.ToJsonString());
        Assert.Equal("テストー", (string?)JsonNode.Parse(await s.Client.GetStringAsync("/user_dict"))![id]!["pronunciation"]);

        Assert.Equal((HttpStatusCode)422, (await s.PostJsonAsync("/import_user_dict?override=true", new JsonObject { ["not-a-uuid"] = Word("テスト") }.ToJsonString())).StatusCode);
    }

    [Fact]
    public async Task UserDict_ReadingsThatMakeTheTextTooLongToSynthesize_Are422()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        string pronunciation = new('ア', 4000);
        var word = new JsonObject
        {
            ["surface"] = "ａ", ["priority"] = 5, ["context_id"] = 1348, ["part_of_speech"] = "名詞",
            ["part_of_speech_detail_1"] = "固有名詞", ["part_of_speech_detail_2"] = "一般", ["part_of_speech_detail_3"] = "*",
            ["inflectional_type"] = "*", ["inflectional_form"] = "*", ["stem"] = "*", ["yomi"] = pronunciation,
            ["pronunciation"] = pronunciation, ["accent_type"] = 0, ["accent_associative_rule"] = "*",
        };
        var r = await s.PostJsonAsync("/import_user_dict?override=true", new JsonObject { [Guid.NewGuid().ToString()] = word }.ToJsonString());
        Assert.Equal(HttpStatusCode.NoContent, r.StatusCode);

        // One reading fits the synthesis limit; two do not, and the answer comes before any accent phrase is made.
        Assert.Equal(pronunciation, VoicevoxText.FromAccentPhrases((await AudioQuery(s, "a", style))["accent_phrases"]));
        foreach (var path in new[] { "/audio_query", "/accent_phrases" })
        {
            r = await s.Client.PostAsync($"{path}?text={new string('a', 2000)}&speaker={style}", null);
            Assert.Equal((HttpStatusCode)422, r.StatusCode);
            Assert.Contains(ServerApp.MaxInputChars.ToString(), (string?)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
        }
        // Text without the word is not limited here (the synthesis checks its length).
        r = await s.Client.PostAsync($"/audio_query?text={new string('b', ServerApp.MaxInputChars + 1)}&speaker={style}", null);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
    }

    [Fact]
    public void UserDict_IsKeptInItsFile_AndLongerWordsWin()
    {
        string file = Path.Combine(Path.GetTempPath(), "irodori-server-tests", Guid.NewGuid().ToString("N"), "dict.json");
        try
        {
            var dict = new VoicevoxUserDict(file);
            dict.Add("東京", "トーキョー", 0, null, null);
            dict.Add("東京都", "トーキョート", 0, "COMMON_NOUN", 3);
            var again = new VoicevoxUserDict(file);
            Assert.Null(again.LoadError);
            Assert.Equal(2, again.Read().Count);
            Assert.Equal("トーキョートと、トーキョー駅", again.Apply("東京都と、東京駅"));
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(file)!, recursive: true);
        }
    }

    [Fact]
    public void UserDict_AWordThatCannotBeRead_IsLeftOutAlone_AndTheFileIsKept()
    {
        string file = Path.Combine(Path.GetTempPath(), "irodori-server-tests", Guid.NewGuid().ToString("N"), "dict.json");
        try
        {
            var dict = new VoicevoxUserDict(file);
            string good = dict.Add("東京", "トーキョー", 0, null, null);
            // A hand edit breaks one word, and another is not a word at all.
            var stored = JsonNode.Parse(File.ReadAllText(file))!.AsObject();
            var bad = stored[good]!.DeepClone().AsObject();
            bad["pronunciation"] = "ひらがな";
            string badId = Guid.NewGuid().ToString(), otherId = Guid.NewGuid().ToString();
            stored[badId] = bad;
            stored[otherId] = 3;
            string original = stored.ToJsonString();
            File.WriteAllText(file, original);

            var again = new VoicevoxUserDict(file);
            Assert.Equal(new[] { good }, again.Read().Select(w => w.Key));
            Assert.Equal("トーキョー駅", again.Apply("東京駅"));
            Assert.Contains("2 語", again.LoadError);
            Assert.Contains(badId, again.LoadError);
            Assert.Contains(otherId, again.LoadError);
            // The next change writes the file without them, so the file as it was is kept next to it.
            Assert.Equal(original, File.ReadAllText(file + ".bak"));
            again.Add("大阪", "オーサカ", 0, null, null);
            Assert.Equal(2, new VoicevoxUserDict(file).Read().Count);
            Assert.Equal(original, File.ReadAllText(file + ".bak"));

            // A file that is not JSON at all starts empty, and is kept too.
            File.WriteAllText(file, "{ not json");
            var broken = new VoicevoxUserDict(file);
            Assert.Empty(broken.Read());
            Assert.Contains("空の辞書", broken.LoadError);
            Assert.Equal("{ not json", File.ReadAllText(file + ".bak"));
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(file)!, recursive: true);
        }
    }

    [Fact]
    public void UserDict_AChangeThatCannotBeSaved_ChangesNothing()
    {
        string file = Path.Combine(Path.GetTempPath(), "irodori-server-tests", Guid.NewGuid().ToString("N"), "dict.json");
        try
        {
            var dict = new VoicevoxUserDict(file);
            string id = dict.Add("東京", "トーキョー", 0, null, null);
            string saved = File.ReadAllText(file);
            // The temporary file cannot be written (a folder is in its place).
            Directory.CreateDirectory(file + ".tmp");

            void Unchanged()
            {
                Assert.Equal(new[] { id }, dict.Read().Select(w => w.Key));
                Assert.Equal("トーキョー駅とオーサカ", dict.Apply("東京駅とオーサカ"));
                Assert.Equal("トーキョーと大阪", dict.Apply("東京と大阪"));
                Assert.Equal(saved, File.ReadAllText(file));
            }
            Assert.NotNull(Throws(() => dict.Add("大阪", "オーサカ", 0, null, null)));
            Unchanged();
            Assert.NotNull(Throws(() => dict.Rewrite(id, "東京", "トキオ", 0, null, null)));
            Unchanged();
            Assert.NotNull(Throws(() => dict.Delete(id)));
            Unchanged();
            var import = new JsonObject { [Guid.NewGuid().ToString()] = dict.Read()[id]!.DeepClone() };
            import.First().Value!["surface"] = "大阪";
            Assert.NotNull(Throws(() => dict.Import(import, overwrite: true)));
            Unchanged();

            // Once the file can be written, the same request goes through once (no word left over from the failure).
            Directory.Delete(file + ".tmp");
            dict.Add("大阪", "オーサカ", 0, null, null);
            Assert.Equal(2, dict.Read().Count);
            Assert.Equal(2, new VoicevoxUserDict(file).Read().Count);
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(file)!, recursive: true);
        }

        static Exception? Throws(Action action)
        {
            try
            {
                action();
                return null;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return ex;
            }
        }
    }

    private static async Task<AudioData> SynthesisWav(TestServer s, JsonObject query, int style, string extra = "")
    {
        var r = await s.PostJsonAsync($"/synthesis?speaker={style}{extra}", query.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        return WavFile.Read(new MemoryStream(await r.Content.ReadAsByteArrayAsync()));
    }

    private static double MedianF0(AudioData wav, double fromSeconds, double toSeconds)
    {
        var track = Prosody.EstimateF0(wav.Samples[0], wav.SampleRate);
        var hz = track.Hz.Where((h, i) => h > 0 && i * track.Hop >= fromSeconds * wav.SampleRate && i * track.Hop < toSeconds * wav.SampleRate)
            .OrderBy(h => h).ToList();
        return hz.Count == 0 ? 0 : hz[hz.Count / 2];
    }

    [Fact]
    public async Task PitchScale_MovesTheF0AsVoicevoxDoes()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "テスト。", style);
        query["prePhonemeLength"] = 0;
        query["postPhonemeLength"] = 0;
        Assert.InRange(MedianF0(await SynthesisWav(s, query, style), 0.1, 0.4), 435, 445);   // the fake engine's 440 Hz

        query["pitchScale"] = 0.1;   // log F0 × 2^0.1
        var wav = await SynthesisWav(s, query, style);
        Assert.Equal(24000, wav.Length);   // the timing is kept
        double expected = Math.Exp(Math.Log(440) * Math.Pow(2, 0.1));
        Assert.InRange(MedianF0(wav, 0.1, 0.4), expected * 0.97, expected * 1.03);

        // A flat tone has no intonation to scale.
        query["pitchScale"] = 0;
        query["intonationScale"] = 2.0;
        Assert.InRange(MedianF0(await SynthesisWav(s, query, style), 0.1, 0.4), 435, 445);
    }

    [Fact]
    public async Task InterrogativeUpspeak_RaisesTheEndOfAQuestion()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "そうですか？", style);
        Assert.True((bool)query["accent_phrases"]![0]!["is_interrogative"]!);
        query["prePhonemeLength"] = 0;
        query["postPhonemeLength"] = 0;
        var off = await SynthesisWav(s, query, style, "&enable_interrogative_upspeak=false");
        Assert.InRange(MedianF0(off, 0.4, 0.5), 435, 445);
        var on = await SynthesisWav(s, query, style, "&enable_interrogative_upspeak=true");
        Assert.InRange(MedianF0(on, 0.1, 0.3), 435, 445);
        Assert.InRange(MedianF0(on, 0.46, 0.5), 440 * 1.15, 440 * Math.Exp(0.3) * 1.03);
        Assert.Equal(off.Length, on.Length);
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(2.0)]
    [InlineData(0.5)]
    public void InterrogativeUpspeak_Lasts015Seconds_DividedBySpeed(double speed)
    {
        // VOICEVOX adds the rise to the query's morae before every length is ÷ speedScale: 0.15 s ÷ speed is heard.
        // Here the rise goes on before the time stretch, so it covers 0.15 s of the speech at the model's pace.
        const int rate = 48000;
        var tone = Enumerable.Range(0, rate).Select(i => (float)(0.5 * Math.Sin(2 * Math.PI * 220 * i / rate))).ToArray();
        var output = VoicevoxProsody.Apply(tone, rate, [new VoicevoxPhrase(10, false, true)], [],
            new VoicevoxProsodySettings { InterrogativeUpspeak = true, SpeedScale = speed });
        Assert.InRange(output.Length, rate / speed - 2, rate / speed + 2);
        // The frames raised by more than a tenth of the rise (+0.03 in ln F0): its last nine tenths (measured 0.31 s at
        // speed 0.5, 0.14 s at 1, 0.06 s at 2; 0.19 / 0.14 / 0.13 s when it was 0.15 s as heard at every speed).
        var f0 = IrodoriTts.Audio.Prosody.EstimateF0(output, rate);
        double raised = f0.Hz.Count(h => h > 220 * Math.Exp(0.03)) * f0.Hop / (double)rate;
        double expected = 0.9 * VoicevoxProsody.UpspeakSeconds / speed;
        Assert.InRange(raised, expected * 0.8 - 0.01, expected * 1.2 + 0.01);
    }

    [Fact]
    public async Task PauseLength_SetsThePauseBetweenSentences()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        // Two sentences long enough to be synthesized apart: the fake engine gives 0.5 s for each, with no silence.
        var query = await AudioQuery(s, new string('あ', 85) + "。" + new string('い', 85) + "。", style);
        query["prePhonemeLength"] = 0;
        query["postPhonemeLength"] = 0;
        Assert.Equal(48000, (await SynthesisWav(s, query, style)).Length);

        query["pauseLength"] = 0.3;
        var wav = await SynthesisWav(s, query, style);
        Assert.InRange(wav.Length, 48000 * 1.3 - 2, 48000 * 1.3 + 2);
        Assert.True(wav.Samples[0].Skip(24000 + 480).Take(14400 - 960).All(x => x == 0));   // the pause is silent

        query["pauseLengthScale"] = 2.0;    // after pauseLength, and both before speedScale (VOICEVOX's order)
        query["speedScale"] = 2.0;
        wav = await SynthesisWav(s, query, style);
        Assert.InRange(wav.Length, 48000 * 0.8 - 2, 48000 * 0.8 + 2);     // (1 s + 0.3 s × 2) ÷ 2

        query["pauseLength"] = null;   // the model's own pause (none here) × 2 is still none
        Assert.InRange((await SynthesisWav(s, query, style)).Length, 24000 - 2, 24000 + 2);
    }

    [Theory]
    [InlineData(0.5)]
    [InlineData(1.5)]
    [InlineData(2.0)]
    public async Task SpeedScale_StretchesTheSpeech_NotTheModel(double speed)
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "こんにちは。", style);
        query["prePhonemeLength"] = 0.2;
        query["postPhonemeLength"] = 0.1;
        query["speedScale"] = speed;
        var wav = await SynthesisWav(s, query, style);
        // The model speaks at its own pace (asked for another, it garbles the speech).
        var req = Assert.Single(s.Engine.Requests);
        Assert.Equal(1.0, req.DurationScale);
        // Everything, the silence around the speech too, ÷ speed (VOICEVOX); the pitch stays.
        double expected = (0.2 + 0.5 + 0.1) / speed * 48000;
        Assert.InRange(wav.Length, expected - 3, expected + 3);
        double start = 0.2 / speed, length = 0.5 / speed;
        Assert.InRange(MedianF0(wav, start + length * 0.2, start + length * 0.8), 435, 445);
        Assert.True(wav.Samples[0].Take((int)(start * 48000) - 2).All(x => x == 0));
    }

    [Theory]
    [InlineData("pitchScale", 1.5)]
    [InlineData("intonationScale", -0.1)]
    [InlineData("pauseLengthScale", 11.0)]
    [InlineData("pauseLength", 31.0)]
    public async Task OutOfRangeProsody_Is422(string key, double value)
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "テスト。", style);
        query[key] = value;
        Assert.Equal((HttpStatusCode)422, (await Synthesis(s, query, style)).StatusCode);
    }

    [Theory]
    [InlineData(4, "{}", 0.0)]                                    // streamed while decoding
    [InlineData(4, "{}", 0.33)]                                   // from the middle (the editor's play position)
    [InlineData(4, """{"outputStereo":true}""", 0.05)]
    [InlineData(0, "{}", 0.2)]                                    // a runtime that does not stream
    [InlineData(4, """{"pitchScale":0.05}""", 0.0)]               // applied to the whole speech: made whole first
    [InlineData(4, """{"outputSamplingRate":24000}""", 0.1)]      // resampled: made whole first
    public async Task StreamingSynthesis_IsTheSynthesisFromTheOffset(int pieces, string settings, double offset)
    {
        await using var s = await Start();
        s.Engine.StreamPieces = pieces;
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "ストリーミング。", style);
        foreach (var (key, value) in JsonNode.Parse(settings)!.AsObject()) query[key] = value!.DeepClone();
        var whole = await (await Synthesis(s, query, style)).Content.ReadAsByteArrayAsync();

        var r = await s.PostJsonAsync($"/streaming_synthesis?speaker={style}&start_offset={offset.ToString(System.Globalization.CultureInfo.InvariantCulture)}&segment_length=0.3", query.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("audio/wav", r.Content.Headers.ContentType?.MediaType);
        var streamed = await r.Content.ReadAsByteArrayAsync();
        Assert.Equal(streamed.Length, r.Content.Headers.ContentLength);

        var a = WavFile.Read(new MemoryStream(whole));
        var b = WavFile.Read(new MemoryStream(streamed));
        Assert.Equal(a.SampleRate, b.SampleRate);
        Assert.Equal(a.Channels, b.Channels);
        int skip = (int)Math.Round(offset * a.SampleRate);
        Assert.Equal(a.Length - skip, b.Length);
        Assert.Equal(whole.AsSpan(44 + skip * 2 * a.Channels).ToArray(), streamed.AsSpan(44).ToArray());
    }

    [Fact]
    public async Task StreamingSynthesis_SendsTheStartBeforeTheEndIsMade()
    {
        await using var s = await Start();
        s.Engine.StreamPieces = 4;
        using var hold = new SemaphoreSlim(0);
        s.Engine.HoldAfterFirstPiece = hold;
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "ストリーミング。", style);
        var request = new HttpRequestMessage(HttpMethod.Post, $"/streaming_synthesis?speaker={style}")
        {
            Content = new StringContent(query.ToJsonString(), Encoding.UTF8, "application/json"),
        };
        using var r = await s.Client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
        Assert.Equal(44 + (4800 + 24000 + 4800) * 2, r.Content.Headers.ContentLength);
        await using var body = await r.Content.ReadAsStreamAsync();
        var start = new byte[44 + 4800 * 2 + 100];
        await body.ReadExactlyAsync(start);   // the header, the leading silence and the first piece, while the model waits
        Assert.Equal("RIFF", Encoding.ASCII.GetString(start, 0, 4));
        hold.Release();
        var rest = new MemoryStream();
        await body.CopyToAsync(rest);
        Assert.Equal(r.Content.Headers.ContentLength, start.Length + rest.Length);
    }

    [Fact]
    public async Task StreamingSynthesis_PastTheEnd_Is400()
    {
        await using var s = await Start();
        s.Engine.StreamPieces = 4;
        int style = await StyleId(s, "alice", "v4");
        var query = await AudioQuery(s, "短い。", style);
        // 0.1 s + 0.5 s + 0.1 s
        var r = await s.PostJsonAsync($"/streaming_synthesis?speaker={style}&start_offset=0.7", query.ToJsonString());
        Assert.Equal(HttpStatusCode.BadRequest, r.StatusCode);
        r = await s.PostJsonAsync($"/streaming_synthesis?speaker={style}&start_offset=-1", query.ToJsonString());
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.True((bool)manifest["supported_features"]!["streaming_synthesis"]!);
    }

    [Fact]
    public void PauseMatching_PairsPausesWithTheSilencesInOrder()
    {
        // Three phrases of equal length; silences at 1/3 and 2/3 of the speech, and a breath inside the first phrase.
        var phrases = new[] { new VoicevoxPhrase(10, true, false), new VoicevoxPhrase(10, true, false), new VoicevoxPhrase(10, true, false) };
        var gaps = new List<(int, int)> { (4000, 5000), (31000, 36000), (64000, 70000) };
        var matched = VoicevoxProsody.MatchPauses(phrases, gaps, (0, 100000), 48000);
        Assert.Equal((31000, 36000), matched[0]);
        Assert.Equal((64000, 70000), matched[1]);
        Assert.Null(matched[2]);   // the last phrase's pause is after the speech
    }

    [Fact]
    public async Task MorphableTargets_AreTheStylesOfTheSameModel()
    {
        await using var s = await Start(new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = new FakeEngine() });
        int aliceV4 = await StyleId(s, "alice", "v4"), bobV4 = await StyleId(s, "bob", "v4"), bobV5 = await StyleId(s, "bob", "v5");
        var r = await s.PostJsonAsync("/morphable_targets", $"[{aliceV4}]");
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var targets = JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsArray()[0]!;
        Assert.True((bool)targets[bobV4.ToString()]!["is_morphable"]!);
        Assert.True((bool)targets[aliceV4.ToString()]!["is_morphable"]!);
        Assert.False((bool)targets[bobV5.ToString()]!["is_morphable"]!);
        Assert.Equal(HttpStatusCode.NotFound, (await s.PostJsonAsync("/morphable_targets", "[987654]")).StatusCode);

        var speaker = (await Speakers(s)).First(x => (string)x!["name"]! == "alice")!;
        Assert.Equal("ALL", (string?)speaker["supported_features"]!["permitted_synthesis_morphing"]);
    }

    [Fact]
    public async Task SynthesisMorphing_GivesTheModelTheSecondSpeaker()
    {
        await using var s = await Start(new Dictionary<string, ISpeechEngine> { ["irodori-tts-v5"] = new FakeEngine() });
        int alice = await StyleId(s, "alice", "v4"), bob = await StyleId(s, "bob", "v4"), bobV5 = await StyleId(s, "bob", "v5");
        var query = await AudioQuery(s, "こんにちは。", alice);
        var r = await s.PostJsonAsync($"/synthesis_morphing?base_speaker={alice}&target_speaker={bob}&morph_rate=0.25", query.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("audio/wav", r.Content.Headers.ContentType?.MediaType);
        var req = Assert.Single(s.Engine.Requests);
        Assert.EndsWith("alice.wav", Assert.Single(req.RefWavs!));
        Assert.NotNull(req.Morph);
        Assert.Equal(0.25, req.Morph!.Rate);
        Assert.EndsWith("bob.wav", Assert.Single(req.Morph.RefWavs!));
        var target = req.Morph.TargetOf(req);
        Assert.EndsWith("bob.wav", Assert.Single(target.RefWavs!));
        Assert.Null(target.Morph);

        string Url(object b, object t, object rate) => $"/synthesis_morphing?base_speaker={b}&target_speaker={t}&morph_rate={rate}";
        Assert.Equal(HttpStatusCode.BadRequest, (await s.PostJsonAsync(Url(alice, bobV5, 0.5), query.ToJsonString())).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await s.PostJsonAsync(Url(alice, 987654, 0.5), query.ToJsonString())).StatusCode);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, (await s.PostJsonAsync(Url(alice, bob, 1.5), query.ToJsonString())).StatusCode);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, (await s.PostJsonAsync(Url(alice, bob, 0.5), "[]")).StatusCode);
        Assert.Single(s.Engine.Requests);
    }

    private const string LibraryUuid = "1b4a5d3c-7e1f-4c2b-9a0d-3f6e8c2b1a90";

    /// <summary>A .vvlib for this engine: its manifest and the files given (name → bytes).</summary>
    private static byte[] Vvlib(IReadOnlyDictionary<string, byte[]> files, string version = "1.0.0", string? engineUuid = null, string uuid = LibraryUuid)
    {
        using var m = new MemoryStream();
        using (var zip = new System.IO.Compression.ZipArchive(m, System.IO.Compression.ZipArchiveMode.Create, leaveOpen: true))
        {
            var manifest = new JsonObject
            {
                ["manifest_version"] = "0.15.0",
                ["name"] = "テストの声",
                ["version"] = version,
                ["uuid"] = uuid,
                ["brand_name"] = "Irodori-TTS",
                ["engine_name"] = "Irodori-TTS",
                ["engine_uuid"] = engineUuid ?? (string)VoicevoxManifest.Packaged()["uuid"]!,
            };
            using (var w = new StreamWriter(zip.CreateEntry("vvlib_manifest.json").Open())) w.Write(manifest.ToJsonString());
            foreach (var (name, bytes) in files)
            {
                using var e = zip.CreateEntry(name).Open();
                e.Write(bytes);
            }
        }
        return m.ToArray();
    }

    private static byte[] WavBytes()
    {
        string path = Path.Combine(Path.GetTempPath(), $"vvlib-{Guid.NewGuid():N}.wav");
        TestServer.WriteWav(path);
        var bytes = File.ReadAllBytes(path);
        File.Delete(path);
        return bytes;
    }

    /// <summary>A copy of a 16-bit PCM WAV (44-byte header) whose fmt chunk claims another sample size.</summary>
    private static byte[] WithBitsPerSample(byte[] wav, int bits)
    {
        wav = (byte[])wav.Clone();
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(34), (ushort)bits);
        return wav;
    }

    private static Task<HttpResponseMessage> Install(TestServer s, byte[] vvlib, string uuid = LibraryUuid) =>
        s.Client.PostAsync($"/install_library/{uuid}", new ByteArrayContent(vvlib));

    [Fact]
    public async Task Library_InstallsAndRemovesItsVoices()
    {
        await using var s = await Start();
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.True((bool)manifest["supported_features"]!["manage_library"]!);
        Assert.Equal("0.15.0", (string?)manifest["supported_vvlib_manifest_version"]);
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/downloadable_libraries"))!.AsArray());

        var png = Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==");
        var r = await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = WavBytes(), ["carol.png"] = png, ["dave.wav"] = WavBytes() }));
        Assert.Equal(HttpStatusCode.NoContent, r.StatusCode);
        Assert.Equal(new[] { "alice", "bob", "carol", "dave" }, (await Speakers(s)).Select(x => (string)x!["name"]!));
        Assert.True(File.Exists(Path.Combine(s.VoicesDir, "carol.png")));

        var installed = JsonNode.Parse(await s.Client.GetStringAsync("/installed_libraries"))!.AsObject();
        var library = installed[LibraryUuid]!;
        Assert.Equal("テストの声", (string?)library["name"]);
        Assert.Equal("1.0.0", (string?)library["version"]);
        Assert.True((bool)library["uninstallable"]!);
        Assert.Equal(new[] { "carol", "dave" }, library["speakers"]!.AsArray().Select(x => (string)x!["speaker"]!["name"]!).Order());
        Assert.StartsWith("http", (string?)library["speakers"]![0]!["speaker_info"]!["portrait"]);

        // A newer version replaces the older's files: dave is gone.
        r = await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = WavBytes() }, version: "1.1.0"));
        Assert.Equal(HttpStatusCode.NoContent, r.StatusCode);
        Assert.Equal(new[] { "alice", "bob", "carol" }, (await Speakers(s)).Select(x => (string)x!["name"]!));
        Assert.False(File.Exists(Path.Combine(s.VoicesDir, "carol.png")));

        r = await s.Client.PostAsync($"/uninstall_library/{LibraryUuid}", null);
        Assert.Equal(HttpStatusCode.NoContent, r.StatusCode);
        Assert.Equal(new[] { "alice", "bob" }, (await Speakers(s)).Select(x => (string)x!["name"]!));
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/installed_libraries"))!.AsObject());
        Assert.Equal(HttpStatusCode.NotFound, (await s.Client.PostAsync($"/uninstall_library/{LibraryUuid}", null)).StatusCode);
    }

    [Fact]
    public async Task Library_ThatIsNotOneForThisEngine_Is422AndChangesNothing()
    {
        await using var s = await Start();
        var wav = WavBytes();
        var before = Directory.GetFiles(s.VoicesDir).Order().ToList();
        async Task Rejected(byte[] body, string uuid = LibraryUuid)
        {
            var r = await Install(s, body, uuid);
            Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
            Assert.NotEmpty((string?)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"] ?? "");
        }
        await Rejected("not a zip"u8.ToArray());
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }, engineUuid: "c7b58856-bd56-4aa1-afb7-b8415f824b06"));   // VOICEVOX ENGINE's
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }), uuid: "2c4a5d3c-7e1f-4c2b-9a0d-3f6e8c2b1a90");     // not its uuid
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }, version: "v1"));
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["../carol.wav"] = wav }));
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["sub/carol.wav"] = wav }));
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.exe"] = wav, ["dave.wav"] = wav }));
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.png"] = wav }));                      // no voice
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = "RIFF"u8.ToArray() }));        // not a WAV
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = WithBitsPerSample(wav, 0) })); // no sample size
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["alice.wav"] = wav }));                       // the folder's own voice
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["alice.speaker.safetensors"] = wav }));       // ... in another form
        Assert.Equal(before, Directory.GetFiles(s.VoicesDir).Order().ToList());
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/installed_libraries"))!.AsObject());

        // Nor may a second library take the first one's voice.
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }))).StatusCode);
        const string other = "3d4a5d3c-7e1f-4c2b-9a0d-3f6e8c2b1a90";
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }, uuid: other), other);
    }

    /// <summary>Overwrite a field of the entry <paramref name="name"/>'s local and central headers in a ZIP.</summary>
    private static byte[] PatchEntry(byte[] zip, string name, int localOffset, int centralOffset, uint value, int size)
    {
        zip = (byte[])zip.Clone();
        var nameBytes = Encoding.UTF8.GetBytes(name);
        void Write(int at)
        {
            if (size == 2) System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(zip.AsSpan(at), (ushort)value);
            else System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(zip.AsSpan(at), value);
        }
        int patched = 0;
        for (int i = 0; i + 46 <= zip.Length; i++)
        {
            if (zip[i] != 0x50 || zip[i + 1] != 0x4B) continue;
            if (zip[i + 2] == 3 && zip[i + 3] == 4 && zip.AsSpan(i + 30).StartsWith(nameBytes) && BitConverter.ToUInt16(zip, i + 26) == nameBytes.Length)
            {
                Write(i + localOffset);
                patched++;
            }
            else if (zip[i + 2] == 1 && zip[i + 3] == 2 && zip.AsSpan(i + 46).StartsWith(nameBytes) && BitConverter.ToUInt16(zip, i + 28) == nameBytes.Length)
            {
                Write(i + centralOffset);
                patched++;
            }
        }
        Assert.Equal(2, patched);
        return zip;
    }

    [Fact]
    public async Task Library_WithAnEnormousManifest_Is422BeforeItIsRead()
    {
        await using var s = await Start();
        var wav = WavBytes();
        // A manifest of 2 MiB (whitespace, so it would parse): too large as declared, and when its declared size lies.
        var body = Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav });
        using (var m = new MemoryStream())
        {
            m.Write(body);
            using (var zip = new System.IO.Compression.ZipArchive(m, System.IO.Compression.ZipArchiveMode.Update, leaveOpen: true))
            {
                var entry = zip.GetEntry("vvlib_manifest.json")!;
                string json;
                using (var r = new StreamReader(entry.Open())) json = r.ReadToEnd();
                entry.Delete();
                using var w = new StreamWriter(zip.CreateEntry("vvlib_manifest.json").Open());
                w.Write(new string(' ', VoicevoxLibraries.MaxManifestBytes * 2));
                w.Write(json);
            }
            body = m.ToArray();
        }
        foreach (var vvlib in new[] { body, PatchEntry(body, "vvlib_manifest.json", 22, 24, 100, 4) })
        {
            var r = await Install(s, vvlib);
            Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
        }
        Assert.False(File.Exists(Path.Combine(s.VoicesDir, "carol.wav")));
    }

    [Fact]
    public async Task Library_WithAnEntryThatCannotBeUnpacked_Is422AndChangesNothing()
    {
        await using var s = await Start();
        var before = Directory.GetFiles(s.VoicesDir).Order().ToList();
        // Its compression method made BZip2 (12), which System.IO.Compression does not unpack.
        var body = PatchEntry(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = WavBytes() }), "carol.wav", 8, 10, 12, 2);
        var r = await Install(s, body);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
        Assert.Contains("carol.wav", (string?)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
        Assert.Equal(before, Directory.GetFiles(s.VoicesDir).Order().ToList());
        Assert.False(Directory.Exists(Path.Combine(s.VoicesDir, ".libraries", LibraryUuid + ".tmp")));
    }

    [Fact]
    public async Task Library_MayNotTakeAVoiceOfAnotherKindOrOfVoicesJson()
    {
        await using var s = await Start();
        var wav = WavBytes();
        File.WriteAllBytes(Path.Combine(s.VoicesDir, "erin.pt"), [0]);
        File.WriteAllBytes(Path.Combine(s.VoicesDir, "frank.pth"), [0]);
        File.WriteAllText(Path.Combine(s.VoicesDir, "voices.json"), """{"gina": "alice.wav", "hana": {"ref_wavs": ["bob.wav"]}}""");
        var before = Directory.GetFiles(s.VoicesDir).Order().ToList();
        foreach (var name in new[] { "erin.wav", "FRANK.speaker.safetensors", "gina.wav", "Hana.wav" })
        {
            var r = await Install(s, Vvlib(new Dictionary<string, byte[]> { [name] = wav }));
            Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
        }
        Assert.Equal(before, Directory.GetFiles(s.VoicesDir).Order().ToList());

        // A voice the library already brought stays its own, even once voices.json names it.
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }))).StatusCode);
        File.WriteAllText(Path.Combine(s.VoicesDir, "voices.json"), """{"carol": "carol.wav"}""");
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }, version: "1.1.0"))).StatusCode);
    }

    [Fact]
    public async Task Library_UpgradeThatFails_LeavesThePreviousVersion()
    {
        await using var s = await Start();
        var wav = WavBytes();
        var png = Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==");
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["carol.png"] = png, ["dave.wav"] = wav }))).StatusCode);
        var before = Directory.GetFiles(s.VoicesDir).Order().ToList();

        // The record cannot be written (a folder stands where it is written first): its files are put back.
        string blocker = Path.Combine(s.VoicesDir, ".libraries", LibraryUuid + ".json.tmp");
        Directory.CreateDirectory(blocker);
        var r = await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["erin.wav"] = wav }, version: "1.1.0"));
        Assert.Equal(HttpStatusCode.InternalServerError, r.StatusCode);
        Assert.Equal(before, Directory.GetFiles(s.VoicesDir).Order().ToList());
        Assert.Equal(png, File.ReadAllBytes(Path.Combine(s.VoicesDir, "carol.png")));
        var installed = JsonNode.Parse(await s.Client.GetStringAsync("/installed_libraries"))!.AsObject();
        Assert.Equal("1.0.0", (string?)installed[LibraryUuid]!["version"]);
        Assert.False(Directory.Exists(Path.Combine(s.VoicesDir, ".libraries", LibraryUuid + ".tmp")));

        Directory.Delete(blocker);
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["erin.wav"] = wav }, version: "1.1.0"))).StatusCode);
        Assert.Equal(new[] { "alice", "bob", "carol", "erin" }, (await Speakers(s)).Select(x => (string)x!["name"]!));
    }

    [Fact]
    public async Task Library_UpgradeThatRenamesAFileByCase_KeepsOnlyTheNewName()
    {
        await using var s = await Start();
        var wav = WavBytes();
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }))).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["CAROL.wav"] = wav }, version: "1.1.0"))).StatusCode);
        Assert.Equal(new[] { "CAROL.wav" }, Directory.GetFiles(s.VoicesDir, "*.wav").Select(Path.GetFileName).Where(f => f!.Equals("carol.wav", StringComparison.OrdinalIgnoreCase)));

        Assert.Equal(HttpStatusCode.NoContent, (await s.Client.PostAsync($"/uninstall_library/{LibraryUuid}", null)).StatusCode);
        Assert.Equal(new[] { "alice.wav", "bob.wav" }, Directory.GetFiles(s.VoicesDir, "*.wav").Select(Path.GetFileName).Order());
    }

    [Fact]
    public async Task KatakanaEnglish_ReadsEnglishWords_UnlessTurnedOff()
    {
        string model = Path.Combine(IrodoriTts.IO.HuggingFaceHub.CacheRoot, IrodoriTts.Text.Kanalizer.Repo.Replace('/', Path.DirectorySeparatorChar),
            IrodoriTts.Text.Kanalizer.Revision, IrodoriTts.Text.Kanalizer.FileName.Replace('/', Path.DirectorySeparatorChar));
        Assert.SkipWhen(!File.Exists(model), "The kanalizer model is not in the Hugging Face cache.");
        await using var s = await TestServer.StartAsync(
            prepareVoices: dir => TestServer.WriteWav(Path.Combine(dir, "alice.wav")),
            voicevox: new VoicevoxOptions
            {
                LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir"),
                Kanalizer = Task.FromResult<IrodoriTts.Text.Kanalizer?>(new IrodoriTts.Text.Kanalizer(model)),
            });
        int style = await StyleId(s, "alice", "v4");
        string Read(JsonNode? phrases) => VoicevoxText.FromAccentPhrases(phrases);
        Assert.Equal("今日はグーグルで検索。", Read((await AudioQuery(s, "今日はGoogleで検索。", style))["accent_phrases"]));
        var r = await s.Client.PostAsync($"/audio_query?text={Uri.EscapeDataString("今日はGoogleで検索。")}&speaker={style}&enable_katakana_english=false", null);
        Assert.Equal("今日はGoogleで検索。", Read(JsonNode.Parse(await r.Content.ReadAsStringAsync())!["accent_phrases"]));
        r = await s.Client.PostAsync($"/accent_phrases?text={Uri.EscapeDataString("Slackに投稿")}&speaker={style}", null);
        Assert.Equal("スラックに投稿", Read(JsonNode.Parse(await r.Content.ReadAsStringAsync())));

        // A word of the user dictionary keeps its reading.
        await s.Client.PostAsync("/user_dict_word?surface=Google&pronunciation=ゴーグル&accent_type=1", null);
        Assert.Equal("今日はゴーグルで検索。", Read((await AudioQuery(s, "今日はGoogleで検索。", style))["accent_phrases"]));
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.True((bool)manifest["supported_features"]!["apply_katakana_english"]!);
    }

    [Fact]
    public void GeneratedIcon_IsAPng()
    {
        var png = PngImage.VoiceIcon(12345, 64);
        Assert.Equal(new byte[] { 0x89, 0x50, 0x4E, 0x47 }, png[..4]);
        Assert.Equal(Encoding.ASCII.GetBytes("IEND"), png[^8..^4]);
    }
}
