using System.Net;
using System.Text.Json.Nodes;
using IrodoriTts.Audio;
using IrodoriTts.Server.Voicevox;

namespace IrodoriTts.Server.Tests;

/// <summary>Hears the given phonemes, evenly spread over the speech (one frame each), and blanks around them.</summary>
public sealed class FakeRecognizer(params string[] phonemes) : IPhonemeRecognizer
{
    public static readonly string[] Vocab = ["PAD", "a", "i", "u", "e", "o", "I", "U", "N", "cl", "k", "ky", "n", "ch", "w", "s", "t", "sh", "m", "r", "pau", "sil"];

    public const double Frame = 0.02;

    private int _calls;
    public int Calls => Volatile.Read(ref _calls);

    /// <summary>The frames the phonemes are heard at, as of the last call.</summary>
    public int[] Frames { get; private set; } = [];

    public PhonemeLattice Recognize(float[] mono, int sampleRate)
    {
        Interlocked.Increment(ref _calls);
        int frames = (int)Math.Ceiling(mono.Length / (double)sampleRate / Frame);
        int classes = Vocab.Length;
        var lp = new float[frames * classes];
        Array.Fill(lp, -10f);
        for (int f = 0; f < frames; f++) lp[f * classes] = 0;
        // Between 10 % and 90 % of the speech.
        Frames = phonemes.Select((_, k) => (int)(frames * (0.1 + 0.8 * k / phonemes.Length))).ToArray();
        for (int k = 0; k < phonemes.Length; k++)
        {
            int f = Frames[k], c = Array.IndexOf(Vocab, phonemes[k]);
            lp[f * classes] = -10;
            lp[f * classes + c] = 0;
        }
        return new PhonemeLattice(lp, Vocab, Frame, Frame / 2);
    }
}

/// <summary>Editing morae (setting mora_editing on): reading them from the speech, and their edits applied to it.</summary>
public class VoicevoxMoraTests
{
    private static async Task<TestServer> Start(FakeRecognizer recognizer, double seconds = 0.5)
    {
        var s = await TestServer.StartAsync(
            prepareVoices: dir => TestServer.WriteWav(Path.Combine(dir, "alice.wav")),
            voicevox: new VoicevoxOptions
            {
                EngineVersion = "9.8.7",
                LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir"),
                Settings = new VoicevoxSettingsStore(null, new VoicevoxSettings { MoraEditing = "on" }),
                Phonemes = Task.FromResult<IPhonemeRecognizer?>(recognizer),
            });
        s.Engine.Seconds = seconds;
        return s;
    }

    private static FakeRecognizer Konnichiwa() => new("k", "o", "N", "n", "i", "ch", "i", "w", "a");

    private static async Task<int> Style(TestServer s)
    {
        var speakers = JsonNode.Parse(await s.Client.GetStringAsync("/speakers"))!.AsArray();
        return (int)speakers.First(x => (string)x!["name"]! == "alice")!["styles"]!.AsArray().First(x => (string)x!["name"]! == "v4")!["id"]!;
    }

    private static async Task<JsonObject> AudioQuery(TestServer s, string text, int style)
    {
        var r = await s.Client.PostAsync($"/audio_query?text={Uri.EscapeDataString(text)}&speaker={style}", null);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        return JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsObject();
    }

    private static async Task<AudioData> Synthesis(TestServer s, JsonObject query, int style)
    {
        var r = await s.PostJsonAsync($"/synthesis?speaker={style}", query.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        return WavFile.Read(new MemoryStream(await r.Content.ReadAsByteArrayAsync()));
    }

    private static List<JsonObject> Moras(JsonObject query) =>
        query["accent_phrases"]!.AsArray().SelectMany(p => p!["moras"]!.AsArray()).Select(m => m!.AsObject()).ToList();

    private static double MedianF0(AudioData wav, double fromSeconds, double toSeconds)
    {
        var track = Prosody.EstimateF0(wav.Samples[0], wav.SampleRate);
        var hz = track.Hz.Where((h, i) => h > 0 && i * track.Hop >= fromSeconds * wav.SampleRate && i * track.Hop < toSeconds * wav.SampleRate)
            .OrderBy(h => h).ToList();
        return hz.Count == 0 ? 0 : hz[hz.Count / 2];
    }

    [Fact]
    public async Task Manifest_SaysMoraeCanBeAdjusted()
    {
        await using var s = await Start(Konnichiwa());
        var features = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!["supported_features"]!;
        Assert.True((bool)features["adjust_mora_pitch"]!);
        Assert.True((bool)features["adjust_phoneme_length"]!);
    }

    [Fact]
    public async Task AudioQuery_ReadsTheMoraeFromTheSpeech_AndSynthesisUsesThatSpeech()
    {
        var recognizer = Konnichiwa();
        await using var s = await Start(recognizer);
        int style = await Style(s);
        var query = await AudioQuery(s, "今日は", style);
        var moras = Moras(query);
        Assert.Equal(["コ", "ン", "ニ", "チ", "ワ"], moras.Select(m => (string)m["text"]!));
        Assert.Equal(["k", null, "n", "ch", "w"], moras.Select(m => (string?)m["consonant"]));
        Assert.Equal(["o", "N", "i", "i", "a"], moras.Select(m => (string)m["vowel"]!));
        // The tone is 440 Hz throughout: every voiced mora measures ln 440.
        Assert.All(moras, m => Assert.Equal(Math.Log(440), (double)m["pitch"]!, 2));
        // The lengths add up to the speech.
        double total = moras.Sum(m => ((double?)m["consonant_length"] ?? 0) + (double)m["vowel_length"]!);
        Assert.InRange(total, 0.35, 0.5);
        Assert.Equal("コンニチワ'", (string?)query["kana"]);
        var request = Assert.Single(s.Engine.Requests);
        Assert.Equal("今日は", request.Text);

        // Played as it is: the speech made for the query (not synthesized again), untouched.
        var wav = await Synthesis(s, query, style);
        Assert.Single(s.Engine.Requests);
        Assert.Equal((int)Math.Round((0.1 + 0.5 + 0.1) * 48000), wav.Samples[0].Length);
    }

    [Fact]
    public async Task ReplacedVoice_SaysTheSentenceAgain()
    {
        await using var s = await Start(Konnichiwa());
        int style = await Style(s);
        await AudioQuery(s, "今日は", style);
        Assert.Single(s.Engine.Requests);

        // The same voice id (so the same style id), another reference clip.
        TestServer.WriteWav(Path.Combine(s.VoicesDir, "alice.wav"), seconds: 0.3);
        Assert.Equal(style, await Style(s));
        var query = await AudioQuery(s, "今日は", style);
        Assert.Equal(2, s.Engine.Requests.Count);
        // The synthesis plays the new voice's speech, kept for that query.
        await Synthesis(s, query, style);
        Assert.Equal(2, s.Engine.Requests.Count);

        // Morphed toward a voice that is replaced too.
        TestServer.WriteWav(Path.Combine(s.VoicesDir, "bob.wav"));
        var speakers = JsonNode.Parse(await s.Client.GetStringAsync("/speakers"))!.AsArray();
        int bob = (int)speakers.First(x => (string)x!["name"]! == "bob")!["styles"]!.AsArray().First(x => (string)x!["name"]! == "v4")!["id"]!;
        async Task Morph()
        {
            var r = await s.PostJsonAsync($"/synthesis_morphing?base_speaker={style}&target_speaker={bob}&morph_rate=0.5", query.ToJsonString());
            Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        }
        await Morph();
        await Morph();
        Assert.Equal(3, s.Engine.Requests.Count);
        TestServer.WriteWav(Path.Combine(s.VoicesDir, "bob.wav"), seconds: 0.3);
        await Morph();
        Assert.Equal(4, s.Engine.Requests.Count);
    }

    [Fact]
    public async Task AudioQuery_MakesAPhrasePerWord()
    {
        // 山に行きましょう heard as ヤマニーキマショー: the い of 行き is a long ニー.
        await using var s = await Start(new FakeRecognizer("s", "a", "m", "a", "n", "i", "i", "k", "i", "m", "a", "sh", "o", "o"));
        int style = await Style(s);
        var query = await AudioQuery(s, "山に行きましょう", style);
        var phrases = ((JsonArray)query["accent_phrases"]!).OfType<JsonObject>().ToList();
        Assert.Equal(["サマニ", "イキマショー"], phrases.Select(p => string.Concat(((JsonArray)p["moras"]!).Select(m => (string)m!["text"]!))));
    }

    [Fact]
    public async Task MoraData_MeasuresTheSameValues()
    {
        await using var s = await Start(Konnichiwa());
        int style = await Style(s);
        var query = await AudioQuery(s, "今日は", style);
        var r = await s.PostJsonAsync($"/mora_data?speaker={style}", query["accent_phrases"]!.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var phrases = JsonNode.Parse(await r.Content.ReadAsStringAsync())!;
        Assert.True(JsonNode.DeepEquals(query["accent_phrases"], phrases));
        Assert.Single(s.Engine.Requests);
    }

    [Fact]
    public async Task LongerVowel_MakesTheSpeechLongerByAsMuch()
    {
        await using var s = await Start(Konnichiwa());
        int style = await Style(s);
        var query = await AudioQuery(s, "今日は", style);
        var mora = Moras(query)[2];
        mora["vowel_length"] = (double)mora["vowel_length"]! + 0.1;
        var wav = await Synthesis(s, query, style);
        double expected = (0.1 + 0.5 + 0.1 + 0.1) * 48000;
        Assert.InRange(wav.Samples[0].Length, expected - 48, expected + 48);
        Assert.InRange(MedianF0(wav, 0.15, 0.75), 435, 445);   // the pitch stays
    }

    [Fact]
    public async Task HigherPitch_RaisesTheF0OfThoseMorae()
    {
        await using var s = await Start(Konnichiwa());
        int style = await Style(s);
        var query = await AudioQuery(s, "今日は", style);
        foreach (var m in Moras(query)) m["pitch"] = (double)m["pitch"]! + 0.2;
        var wav = await Synthesis(s, query, style);
        Assert.InRange(MedianF0(wav, 0.25, 0.5), 440 * Math.Exp(0.2) - 10, 440 * Math.Exp(0.2) + 10);
        Assert.Equal((int)Math.Round(0.7 * 48000), wav.Samples[0].Length);
    }

    [Fact]
    public async Task ChangedAccent_GetsThePitchOfThatAccent_AndTheReportedOneItsOwn()
    {
        await using var s = await Start(Konnichiwa());
        int style = await Style(s);
        var query = await AudioQuery(s, "今日は", style);
        var phrases = query["accent_phrases"]!.AsArray();
        int reported = (int)phrases[0]!["accent"]!;
        phrases[0]!["accent"] = 1;
        var r = await s.PostJsonAsync($"/mora_pitch?speaker={style}", phrases.ToJsonString());
        var changed = JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsArray()[0]!["moras"]!.AsArray().Select(m => (double)m!["pitch"]!).ToList();
        // Accent 1: high first, then lower.
        Assert.True(changed[0] > changed[1] + 0.1);
        Assert.All(changed.Skip(1), p => Assert.True(p < changed[0]));

        phrases[0]!["accent"] = reported;
        r = await s.PostJsonAsync($"/mora_pitch?speaker={style}", phrases.ToJsonString());
        var back = JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsArray()[0]!["moras"]!.AsArray().Select(m => (double)m!["pitch"]!);
        Assert.All(back, p => Assert.Equal(Math.Log(440), p, 2));
    }

    [Fact]
    public async Task RetypedReading_IsSaidAsKana_AndTheRestAsWritten()
    {
        await using var s = await Start(new FakeRecognizer("k", "o", "N", "n", "i", "ch", "i", "w", "a"));
        int style = await Style(s);
        var query = await AudioQuery(s, "今日は、", style);
        var r = await s.Client.PostAsync($"/accent_phrases?text={Uri.EscapeDataString("コンバン'ワ、")}&speaker={style}&is_kana=true", null);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var typed = JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsArray();
        Assert.Equal(["コ", "ン", "バ", "ン", "ワ"], typed[0]!["moras"]!.AsArray().Select(m => (string)m!["text"]!));
        Assert.Equal(4, (int)typed[0]!["accent"]!);
        Assert.Equal("b", (string?)typed[0]!["moras"]![2]!["consonant"]);

        var both = new JsonArray(query["accent_phrases"]!.AsArray()[0]!.DeepClone(), typed[0]!.DeepClone());
        r = await s.PostJsonAsync($"/mora_data?speaker={style}", both.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("今日は、コンバンワ、", s.Engine.Requests[^1].Text);
    }

    [Theory]
    [InlineData("今日は。")]
    [InlineData("ああ、コーヒー。")]   // characters that are kana of the placeholder's vowel (a) are not measured either
    public async Task QueryMadeWithMoraEditingOff_IsNotEdited(string text)
    {
        await using var s = await Start(Konnichiwa());
        int style = await Style(s);
        // Characters as morae, with the placeholder lengths and pitch.
        var query = new JsonObject
        {
            ["accent_phrases"] = VoicevoxText.ToAccentPhrases(text),
            ["speedScale"] = 1.0, ["pitchScale"] = 0.0, ["intonationScale"] = 1.0, ["volumeScale"] = 1.0,
            ["prePhonemeLength"] = 0.1, ["postPhonemeLength"] = 0.1, ["outputSamplingRate"] = 48000, ["outputStereo"] = false,
        };
        var wav = await Synthesis(s, query, style);
        Assert.Equal((int)Math.Round(0.7 * 48000), wav.Samples[0].Length);
        Assert.InRange(MedianF0(wav, 0.15, 0.55), 435, 445);
        Assert.Equal(text, s.Engine.Requests[^1].Text);

        // Measured (an accent changed): the values are what the speech measures, so still not edits.
        var r = await s.PostJsonAsync($"/mora_data?speaker={style}", query["accent_phrases"]!.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        query["accent_phrases"] = JsonNode.Parse(await r.Content.ReadAsStringAsync());
        Assert.Equal(wav.Samples[0].Length, (await Synthesis(s, query, style)).Samples[0].Length);
    }

    [Fact]
    public async Task WithoutTheRecognizer_TheMoraeAreTheCharacters()
    {
        await using var s = await TestServer.StartAsync(
            prepareVoices: dir => TestServer.WriteWav(Path.Combine(dir, "alice.wav")),
            voicevox: new VoicevoxOptions
            {
                LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir"),
                Settings = new VoicevoxSettingsStore(null, new VoicevoxSettings { MoraEditing = "on" }),
                Phonemes = Task.FromResult<IPhonemeRecognizer?>(null),
            });
        int style = await Style(s);
        var query = await AudioQuery(s, "今日は", style);
        Assert.Equal(["今", "日", "は"], Moras(query).Select(m => (string)m["text"]!));
        Assert.Empty(s.Engine.Requests);
    }
}
