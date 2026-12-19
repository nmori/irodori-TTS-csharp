using System.Net;
using System.Text.Json.Nodes;
using IrodoriTts.Audio;
using IrodoriTts.Server.Voicevox;

namespace IrodoriTts.Server.Tests;

/// <summary>Singing (setting song on): the query from a score, and the speech fitted to it.</summary>
public class VoicevoxSongTests
{
    private static async Task<TestServer> Start(FakeRecognizer recognizer, bool song = true)
    {
        var s = await TestServer.StartAsync(
            prepareVoices: dir => TestServer.WriteWav(Path.Combine(dir, "alice.wav")),
            voicevox: new VoicevoxOptions
            {
                EngineVersion = "9.8.7",
                LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir"),
                Settings = new VoicevoxSettingsStore(null, new VoicevoxSettings { Song = song ? "on" : "off" }),
                Phonemes = Task.FromResult<IPhonemeRecognizer?>(recognizer),
            });
        s.Engine.Seconds = 1.0;
        return s;
    }

    // ラーラー: the lyrics are said with their vowels long.
    private static FakeRecognizer Rara() => new("r", "a", "a", "r", "a", "a");

    private static async Task<int> Singer(TestServer s)
    {
        var singers = JsonNode.Parse(await s.Client.GetStringAsync("/singers"))!.AsArray();
        return (int)singers.First(x => (string)x!["name"]! == "alice")!["styles"]!.AsArray().First(x => (string)x!["name"]! == "v4")!["id"]!;
    }

    private static JsonObject Note(string id, int? key, int frames, string lyric) =>
        new() { ["id"] = id, ["key"] = key, ["frame_length"] = frames, ["lyric"] = lyric };

    // A rest, ら at A4 (440 Hz) and at C5 (523 Hz), half a second each, and a rest. (The fake model says a pure tone,
    // which PSOLA cannot move far: shifted copies of a sine cancel. A voice's pulses do not.)
    private static JsonObject Score() => new()
    {
        ["notes"] = new JsonArray(Note("r0", null, 10, ""), Note("a", 69, 47, "ら"), Note("b", 72, 47, "ら"), Note("r1", null, 10, "")),
    };

    private static async Task<JsonObject> Query(TestServer s, int style, JsonObject score)
    {
        var r = await s.PostJsonAsync($"/sing_frame_audio_query?speaker={style}", score.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        return JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsObject();
    }

    [Fact]
    public async Task EverySpeakerIsASinger_WithItsOwnStyles()
    {
        await using var s = await Start(Rara());
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.True((bool)manifest["supported_features"]!["sing"]!);
        Assert.Equal(93.75, (double)manifest["frame_rate"]!);

        var speakers = JsonNode.Parse(await s.Client.GetStringAsync("/speakers"))!.AsArray();
        var singers = JsonNode.Parse(await s.Client.GetStringAsync("/singers"))!.AsArray();
        var alice = singers.Single(x => (string)x!["name"]! == "alice")!;
        Assert.Equal((string)speakers.Single(x => (string)x!["name"]! == "alice")!["speaker_uuid"]!, (string)alice["speaker_uuid"]!);
        Assert.All(alice["styles"]!.AsArray(), st => Assert.Equal("sing", (string)st!["type"]!));
        var talkIds = speakers.SelectMany(x => x!["styles"]!.AsArray()).Select(st => (int)st!["id"]!).ToHashSet();
        Assert.DoesNotContain(alice["styles"]!.AsArray(), st => talkIds.Contains((int)st!["id"]!));

        var info = JsonNode.Parse(await s.Client.GetStringAsync($"/singer_info?speaker_uuid={(string)alice["speaker_uuid"]!}"))!;
        Assert.Equal(alice["styles"]!.AsArray().Select(st => (int)st!["id"]!), info["style_infos"]!.AsArray().Select(st => (int)st!["id"]!));
    }

    [Fact]
    public async Task SongOff_HasNoSingers()
    {
        await using var s = await Start(Rara(), song: false);
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.False((bool)manifest["supported_features"]!["sing"]!);
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/singers"))!.AsArray());
        var speakers = JsonNode.Parse(await s.Client.GetStringAsync("/speakers"))!.AsArray();
        int talk = (int)speakers[0]!["styles"]![0]!["id"]!;
        var r = await s.PostJsonAsync($"/sing_frame_audio_query?speaker={talk}", Score().ToJsonString());
        Assert.Equal(HttpStatusCode.NotFound, r.StatusCode);
    }

    [Fact]
    public async Task Query_LaysThePhonemesOutOnTheNotes_AtTheirPitch()
    {
        await using var s = await Start(Rara());
        int style = await Singer(s);
        var query = await Query(s, style, Score());

        var phonemes = query["phonemes"]!.AsArray();
        Assert.Equal(["pau", "r", "a", "r", "a", "pau"], phonemes.Select(p => (string)p!["phoneme"]!));
        Assert.Equal(["r0", "a", "a", "b", "b", "r1"], phonemes.Select(p => (string?)p!["note_id"]));
        Assert.Equal(10 + 47 + 47 + 10, phonemes.Sum(p => (int)p!["frame_length"]!));
        // Each vowel starts with its note: a consonant takes the end of the note before it.
        Assert.Equal(10, (int)phonemes[0]!["frame_length"]! + (int)phonemes[1]!["frame_length"]!);
        Assert.Equal(47, (int)phonemes[2]!["frame_length"]! + (int)phonemes[3]!["frame_length"]!);

        var f0 = query["f0"]!.AsArray().Select(v => (double)v!).ToArray();
        var volume = query["volume"]!.AsArray().Select(v => (double)v!).ToArray();
        Assert.Equal(114, f0.Length);
        Assert.Equal(114, volume.Length);
        // The rests unvoiced and silent, the lyrics heard as said.
        int at = 0;
        foreach (var p in phonemes)
        {
            int frames = (int)p!["frame_length"]!;
            bool rest = (string)p["phoneme"]! == "pau";
            for (int f = at; f < at + frames; f++)
            {
                Assert.Equal(rest, f0[f] == 0);
                Assert.Equal(rest ? 0 : 1, volume[f]);
            }
            at += frames;
        }
        Assert.Equal(440, f0[10 + 20], 1);   // in the middle of the first vowel (before vibrato and the glide)
        Assert.Equal(523.2511, f0[57 + 20], 1);
        // The lyrics were said once, long.
        Assert.Equal("ラーラー", Assert.Single(s.Engine.Requests).Text);
    }

    [Fact]
    public async Task Synthesis_FitsTheSpeechToTheFrames_AndTheNotes()
    {
        await using var s = await Start(Rara());
        int style = await Singer(s);
        var query = await Query(s, style, Score());
        var r = await s.PostJsonAsync($"/frame_synthesis?speaker={style}", query.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var wav = WavFile.Read(new MemoryStream(await r.Content.ReadAsByteArrayAsync()));
        Assert.Equal(48000, wav.SampleRate);
        Assert.Equal(114 * 512, wav.Samples[0].Length);
        // The speech made for the query, not synthesized again.
        Assert.Single(s.Engine.Requests);

        // The tone (440 Hz) sung at A4 and then an octave up, and nothing in the rests.
        var track = Prosody.EstimateF0(wav.Samples[0], wav.SampleRate);
        double Median(double from, double to)
        {
            var hz = track.Hz.Where((h, i) => h > 0 && i * track.Hop >= from * 48000 && i * track.Hop < to * 48000).OrderBy(h => h).ToList();
            return hz.Count == 0 ? 0 : hz[hz.Count / 2];
        }
        Assert.InRange(Median(0.15, 0.35), 430, 450);
        Assert.InRange(Median(0.68, 0.85), 510, 535);
        int lead = (int)query["phonemes"]![0]!["frame_length"]!;
        Assert.All(wav.Samples[0].Take(Math.Max(0, lead - 1) * 512), v => Assert.Equal(0, v));
        Assert.All(wav.Samples[0].TakeLast(9 * 512), v => Assert.Equal(0, v));

        // At another rate, as long in time.
        query["outputSamplingRate"] = 24000;
        r = await s.PostJsonAsync($"/frame_synthesis?speaker={style}", query.ToJsonString());
        Assert.Equal(114 * 256, WavFile.Read(new MemoryStream(await r.Content.ReadAsByteArrayAsync())).Samples[0].Length);
    }

    [Fact]
    public async Task PitchAndVolume_FollowThePhonemesWhereTheEditorMovedThem()
    {
        await using var s = await Start(Rara());
        int style = await Singer(s);
        var query = await Query(s, style, Score());
        // The second r moved 5 frames earlier.
        var phonemes = query["phonemes"]!.AsArray();
        phonemes[2]!["frame_length"] = (int)phonemes[2]!["frame_length"]! - 5;
        phonemes[3]!["frame_length"] = (int)phonemes[3]!["frame_length"]! + 5;
        var body = new JsonObject { ["score"] = Score(), ["frame_audio_query"] = query.DeepClone() }.ToJsonString();
        var r = await s.PostJsonAsync($"/sing_frame_f0?speaker={style}", body);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal(114, JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsArray().Count);
        r = await s.PostJsonAsync($"/sing_frame_volume?speaker={style}", body);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);

        // Phonemes that are not the score's.
        phonemes[1]!["phoneme"] = "k";
        body = new JsonObject { ["score"] = Score(), ["frame_audio_query"] = query.DeepClone() }.ToJsonString();
        r = await s.PostJsonAsync($"/sing_frame_f0?speaker={style}", body);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
    }

    [Theory]
    [InlineData("""{"notes": [{"key": 60, "frame_length": 10, "lyric": "ら"}]}""")]                                       // no rest first
    [InlineData("""{"notes": [{"key": null, "frame_length": 10, "lyric": ""}, {"key": 60, "frame_length": 10, "lyric": ""}]}""")]
    [InlineData("""{"notes": [{"key": null, "frame_length": 10, "lyric": ""}, {"key": null, "frame_length": 10, "lyric": "ら"}]}""")]
    [InlineData("""{"notes": [{"key": null, "frame_length": 10, "lyric": ""}, {"key": 60, "frame_length": 10, "lyric": "らら"}]}""")]
    [InlineData("""{"notes": [{"key": null, "frame_length": 10, "lyric": ""}, {"key": 60, "frame_length": -1, "lyric": "ら"}]}""")]
    public async Task BadScores_AreRefused(string score)
    {
        await using var s = await Start(Rara());
        int style = await Singer(s);
        var r = await s.PostJsonAsync($"/sing_frame_audio_query?speaker={style}", score);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
    }

    [Theory]
    [InlineData("/sing_frame_audio_query", "[1, 2]")]
    [InlineData("/sing_frame_audio_query", "\"notes\"")]
    [InlineData("/sing_frame_f0", "[]")]
    [InlineData("/sing_frame_f0", "{\"score\": {\"notes\": [{\"key\": null, \"frame_length\": 10, \"lyric\": \"\"}]}, \"frame_audio_query\": [1]}")]
    [InlineData("/sing_frame_volume", "{\"score\": {\"notes\": [{\"key\": null, \"frame_length\": 10, \"lyric\": \"\"}]}, \"frame_audio_query\": {\"phonemes\": [1]}}")]
    [InlineData("/frame_synthesis", "{\"phonemes\": [\"pau\"], \"f0\": [0], \"volume\": [0]}")]
    [InlineData("/frame_synthesis", "[]")]
    public async Task BodiesOfTheWrongShape_AreRefused(string path, string body)
    {
        await using var s = await Start(Rara());
        int style = await Singer(s);
        var r = await s.PostJsonAsync($"{path}?speaker={style}", body);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
    }

    [Fact]
    public async Task ALongSongAtAHighRate_IsAsLongAsItsFrames()
    {
        // 12,000 frames at 192 kHz: more samples than frames × rate fits in an int (the length is counted in double).
        await using var s = await Start(Rara());
        int style = await Singer(s);
        var score = new JsonObject { ["notes"] = new JsonArray(Note("r0", null, 10, ""), Note("a", 69, 47, "ら"), Note("r1", null, 12000, "")) };
        var query = await Query(s, style, score);
        query["outputSamplingRate"] = 192000;
        var r = await s.PostJsonAsync($"/frame_synthesis?speaker={style}", query.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var wav = WavFile.Read(new MemoryStream(await r.Content.ReadAsByteArrayAsync()));
        Assert.Equal((int)Math.Round(12057.0 * 192000 / VoicevoxSong.FrameRate), wav.Samples[0].Length);
    }

    [Theory]
    [InlineData(30)]
    [InlineData(90)]
    public void APhonemeSetToNoFrames_IsNotHeard(int vowelFrames)
    {
        // あ, then た whose t is a 1 kHz burst, set to 0 frames in the editor. PSOLA's pulses reach a period past where
        // they are read: skipped only in the time map, the burst was heard at the join.
        const int rate = 24000;
        static float[] Tone(double hz, double seconds) =>
            Enumerable.Range(0, (int)(seconds * rate)).Select(i => (float)(0.3 * Math.Sin(2 * Math.PI * hz * i / rate))).ToArray();
        var vowel = Tone(200, 0.25);
        var burst = Tone(1000, 0.08);
        var speech = vowel.Concat(burst).Concat(vowel).ToArray();
        int l = vowel.Length, b = burst.Length;
        var spans = new[] { new MoraSpan(0, 0, l), new MoraSpan(l, l + b, l + b + l) };
        var moras = new[] { new SongMora(-1, 1, false, true), new SongMora(2, 3, false, false) };
        var phonemes = new[] { new SongPhoneme("pau", 10, 0), new SongPhoneme("a", vowelFrames, 1), new SongPhoneme("t", 0, 2), new SongPhoneme("a", vowelFrames, 2), new SongPhoneme("pau", 10, 3) };
        int frames = phonemes.Sum(p => p.Frames);
        var f0 = Enumerable.Range(0, frames).Select(f => f >= 10 && f < frames - 10 ? 200.0 : 0).ToArray();
        var volume = f0.Select(h => h > 0 ? 1.0 : 0).ToArray();
        var sung = VoicevoxSong.Render(speech, rate, Prosody.EstimateF0(speech, rate), spans, phonemes, moras, f0, volume);
        Assert.Equal((int)Math.Round(frames * rate / VoicevoxSong.FrameRate), sung.Length);
        double Power(double hz)
        {
            double re = 0, im = 0;
            for (int i = 0; i < sung.Length; i++)
            {
                re += sung[i] * Math.Cos(2 * Math.PI * hz * i / rate);
                im += sung[i] * Math.Sin(2 * Math.PI * hz * i / rate);
            }
            return (re * re + im * im) / sung.Length;
        }
        // 1 kHz against 200 Hz: about 1e-5 before (the burst's edges), 1e-9 with the burst taken out.
        Assert.True(Power(1000) < 1e-7 * Power(200), $"1 kHz {Power(1000)}, 200 Hz {Power(200)}");
    }

    [Fact]
    public void Phonemes_AreLaidOutAsVoicevoxDoes()
    {
        // VOICEVOX ENGINE's example: a rest, て て (key 30) す, と (key 40), a rest; consonants 5, 1, 1 frames long.
        var notes = new List<SongNote>
        {
            new(null, null, 10, ""), new(null, 30, 3, "て"), new(null, 30, 3, "す"), new(null, 40, 1, "と"), new(null, null, 10, ""),
        };
        var phonemes = VoicevoxSong.Phonemes(notes, [0, 5, 1, 1, 0]);
        Assert.Equal(["pau", "t", "e", "s", "u", "t", "o", "pau"], phonemes.Select(p => p.Phoneme));
        Assert.Equal([5, 5, 2, 1, 2, 1, 1, 10], phonemes.Select(p => p.Frames));
        // A consonant takes at most half of the note before it (all of a rest).
        Assert.Equal([5, 5, 2, 1, 2, 1, 1, 10], VoicevoxSong.Phonemes(notes, [0, 5, 9, 9, 0]).Select(p => p.Frames));
        Assert.Equal([1, 9, 2, 1, 2, 1, 1, 10], VoicevoxSong.Phonemes(notes, [0, 9, 1, 1, 0]).Select(p => p.Frames));
    }

    [Fact]
    public void Lyrics_AreSaidLong_InRunsBetweenRests()
    {
        var notes = new List<SongNote>
        {
            new(null, null, 10, ""), new(null, 60, 20, "さ"), new(null, 62, 20, "ん"), new(null, null, 10, ""), new(null, 64, 20, "か"), new(null, null, 10, ""),
        };
        var lyrics = VoicevoxSong.Lyrics(VoicevoxSong.Phonemes(notes, new int[notes.Count]));
        Assert.Equal("サーン、カー", lyrics.Text);
        Assert.Equal(2, lyrics.Segments.Count);
        Assert.Equal([true, false, true], lyrics.Moras.Select(m => m.Long));
        Assert.Equal([true, false, true], lyrics.Moras.Select(m => m.First));
    }
}
