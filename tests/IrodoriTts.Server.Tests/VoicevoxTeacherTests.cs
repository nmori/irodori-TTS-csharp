using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using IrodoriTts.Audio;
using IrodoriTts.Server.Voicevox;

namespace IrodoriTts.Server.Tests;

/// <summary>VOICEVOX ENGINE's singing teachers offered as this engine's (settings song and song_teacher on).</summary>
public class VoicevoxTeacherTests
{
    /// <summary>A VOICEVOX ENGINE with one singer, 波音リツ: a teacher style (6000) and a singing-only one (3009).</summary>
    private sealed class FakeVoicevox : HttpMessageHandler
    {
        public bool Down { get; set; }
        public bool InfoDown { get; set; }
        public List<(string Path, string? Body)> Requests { get; } = [];
        public List<bool> Headers { get; } = [];

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            string? body = request.Content is null ? null : await request.Content.ReadAsStringAsync(ct);
            lock (Requests)
            {
                Requests.Add((request.RequestUri!.PathAndQuery, body));
                Headers.Add(request.Headers.Contains(VoicevoxTeachers.LookupHeader));
            }
            if (Down || (InfoDown && request.RequestUri.AbsolutePath == "/singer_info")) throw new HttpRequestException("connection refused");
            string path = request.RequestUri.AbsolutePath;
            JsonNode answer = path switch
            {
                "/singers" => JsonNode.Parse("""
                    [{"name": "波音リツ", "speaker_uuid": "b1a81618-b27b-40d2-b0ea-27a9ad408c4b", "version": "0.26.2",
                      "styles": [{"name": "ノーマル", "id": 6000, "type": "sing"}, {"name": "ノーマル", "id": 3009, "type": "frame_decode"}]}]
                    """)!,
                "/singer_info" => new JsonObject { ["policy"] = "波音リツの規約", ["portrait"] = "x", ["style_infos"] = new JsonArray() },
                "/sing_frame_audio_query" => Query(JsonNode.Parse(body!)!["notes"]!.AsArray()),
                "/sing_frame_f0" => new JsonArray(Enumerable.Range(0, Frames(JsonNode.Parse(body!)!["score"]!["notes"]!.AsArray())).Select(_ => (JsonNode)440.0).ToArray()),
                "/sing_frame_volume" => new JsonArray(Enumerable.Range(0, Frames(JsonNode.Parse(body!)!["score"]!["notes"]!.AsArray())).Select(_ => (JsonNode)0.035).ToArray()),
                _ => new JsonObject { ["detail"] = "Not Found" },
            };
            return new HttpResponseMessage(answer is JsonObject o && o["detail"] is not null ? HttpStatusCode.NotFound : HttpStatusCode.OK)
            {
                Content = new StringContent(answer.ToJsonString(), Encoding.UTF8, "application/json"),
            };
        }

        private static int Frames(JsonArray notes) => notes.Sum(n => (int)n!["frame_length"]!);

        // VOICEVOX's layout of ら ら: the consonants 3 frames before their notes, A4 throughout, its volume 0.07 (1 here).
        private static JsonObject Query(JsonArray notes)
        {
            var phonemes = new JsonArray();
            int n = notes.Count;
            phonemes.Add(new JsonObject { ["phoneme"] = "pau", ["frame_length"] = (int)notes[0]!["frame_length"]! - 3, ["note_id"] = notes[0]!["id"]?.DeepClone() });
            for (int i = 1; i < n - 1; i++)
            {
                int next = i + 1 < n - 1 ? 3 : 0;
                phonemes.Add(new JsonObject { ["phoneme"] = "r", ["frame_length"] = 3, ["note_id"] = notes[i]!["id"]?.DeepClone() });
                phonemes.Add(new JsonObject { ["phoneme"] = "a", ["frame_length"] = (int)notes[i]!["frame_length"]! - next, ["note_id"] = notes[i]!["id"]?.DeepClone() });
            }
            phonemes.Add(new JsonObject { ["phoneme"] = "pau", ["frame_length"] = (int)notes[n - 1]!["frame_length"]!, ["note_id"] = notes[n - 1]!["id"]?.DeepClone() });
            int frames = Frames(notes);
            int lead = (int)notes[0]!["frame_length"]! - 3, tail = (int)notes[n - 1]!["frame_length"]!;
            return new JsonObject
            {
                ["f0"] = new JsonArray(Enumerable.Range(0, frames).Select(f => (JsonNode)(f < lead || f >= frames - tail ? 0.0 : 440.0)).ToArray()),
                ["volume"] = new JsonArray(Enumerable.Range(0, frames).Select(f => (JsonNode)(f < lead || f >= frames - tail ? 0.0 : 0.07)).ToArray()),
                ["phonemes"] = phonemes,
                ["volumeScale"] = 1.0,
                ["outputSamplingRate"] = 24000,
                ["outputStereo"] = false,
            };
        }
    }

    private static async Task<TestServer> Start(FakeVoicevox voicevox, string? file = null, bool teacherOn = true)
    {
        var settings = new VoicevoxSettings { Song = "on", SongTeacher = teacherOn ? "on" : "off" };
        var s = await TestServer.StartAsync(
            prepareVoices: dir => TestServer.WriteWav(Path.Combine(dir, "alice.wav")),
            voicevox: new VoicevoxOptions
            {
                EngineVersion = "9.8.7",
                LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir"),
                Settings = new VoicevoxSettingsStore(null, settings),
                Phonemes = Task.FromResult<IPhonemeRecognizer?>(new FakeRecognizer("r", "a", "a", "r", "a", "a")),
                Teachers = settings.SongTeacherOn ? new VoicevoxTeachers(settings.SongTeacherUrl, file, voicevox) : null,
            });
        s.Engine.Seconds = 1.0;
        return s;
    }

    private static JsonObject Score() => new()
    {
        ["notes"] = new JsonArray(
            new JsonObject { ["id"] = "r0", ["key"] = null, ["frame_length"] = 10, ["lyric"] = "" },
            new JsonObject { ["id"] = "a", ["key"] = 69, ["frame_length"] = 47, ["lyric"] = "ら" },
            new JsonObject { ["id"] = "b", ["key"] = 69, ["frame_length"] = 47, ["lyric"] = "ら" },
            new JsonObject { ["id"] = "r1", ["key"] = null, ["frame_length"] = 10, ["lyric"] = "" }),
    };

    private static async Task<JsonArray> Singers(TestServer s) => JsonNode.Parse(await s.Client.GetStringAsync("/singers"))!.AsArray();

    [Fact]
    public async Task TheTeachersAreListed_AsTeacherOnlyStyles()
    {
        var voicevox = new FakeVoicevox();
        await using var s = await Start(voicevox);
        var singers = await Singers(s);
        var teacher = singers.Single(x => (string)x!["name"]! == "波音リツ（VOICEVOX）")!;
        var style = Assert.Single(teacher["styles"]!.AsArray())!;   // the singing-only style (frame_decode) is not a teacher
        Assert.Equal("singing_teacher", (string)style["type"]!);
        Assert.Equal("ノーマル", (string)style["name"]!);
        // Its own character (not VOICEVOX's), with an id of this engine.
        Assert.NotEqual("b1a81618-b27b-40d2-b0ea-27a9ad408c4b", (string)teacher["speaker_uuid"]!);
        Assert.NotEqual(6000, (int)style["id"]!);
        Assert.DoesNotContain(singers.Where(x => x != teacher).SelectMany(x => x!["styles"]!.AsArray()), st => (int)st!["id"]! == (int)style["id"]!);

        var info = JsonNode.Parse(await s.Client.GetStringAsync($"/singer_info?speaker_uuid={(string)teacher["speaker_uuid"]!}&resource_format=url"))!;
        Assert.Contains("波音リツの規約", (string)info["policy"]!);
        Assert.Equal((int)style["id"]!, (int)info["style_infos"]![0]!["id"]!);
        Assert.Equal(HttpStatusCode.OK, (await s.Client.GetAsync((string)info["portrait"]!)).StatusCode);
    }

    [Fact]
    public async Task TheTeachersQuery_IsVoicevoxs_AndThisEngineSingsIt()
    {
        var voicevox = new FakeVoicevox();
        await using var s = await Start(voicevox);
        var singers = await Singers(s);
        int teacher = (int)singers.Single(x => (string)x!["name"]! == "波音リツ（VOICEVOX）")!["styles"]![0]!["id"]!;
        int singer = (int)singers.Single(x => (string)x!["name"]! == "alice")!["styles"]![0]!["id"]!;

        var r = await s.PostJsonAsync($"/sing_frame_audio_query?speaker={teacher}", Score().ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var query = JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsObject();
        var asked = voicevox.Requests.Single(q => q.Path.StartsWith("/sing_frame_audio_query"));
        Assert.Equal("/sing_frame_audio_query?speaker=6000", asked.Path);
        Assert.Equal(Score().ToJsonString(), JsonNode.Parse(asked.Body!)!.ToJsonString());
        // VOICEVOX's volume on this engine's scale, and this engine's rate.
        Assert.Equal(1.0, (double)query["volume"]![20]!, 6);
        Assert.Equal(0.0, (double)query["volume"]![0]!);
        Assert.Equal(48000, (int)query["outputSamplingRate"]!);
        Assert.Empty(s.Engine.Requests);   // the teacher said nothing

        // The singer sings VOICEVOX's query in its voice.
        r = await s.PostJsonAsync($"/frame_synthesis?speaker={singer}", query.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var wav = WavFile.Read(new MemoryStream(await r.Content.ReadAsByteArrayAsync()));
        Assert.Equal(114 * 512, wav.Samples[0].Length);
        Assert.Equal("ラーラー", Assert.Single(s.Engine.Requests).Text);

        // The teacher's pitch and volume as the editor moves the phonemes.
        var body = new JsonObject { ["score"] = Score(), ["frame_audio_query"] = query.DeepClone() }.ToJsonString();
        r = await s.PostJsonAsync($"/sing_frame_f0?speaker={teacher}", body);
        Assert.True(r.IsSuccessStatusCode, await r.Content.ReadAsStringAsync());
        Assert.Equal(440.0, (double)JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsArray()[0]!);
        r = await s.PostJsonAsync($"/sing_frame_volume?speaker={teacher}", body);
        Assert.Equal(0.5, (double)JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsArray()[0]!, 6);
        Assert.Contains(voicevox.Requests, q => q.Path == "/sing_frame_f0?speaker=6000");
        Assert.Contains(voicevox.Requests, q => q.Path == "/sing_frame_volume?speaker=6000");

        // A teacher does not sing.
        r = await s.PostJsonAsync($"/frame_synthesis?speaker={teacher}", query.ToJsonString());
        Assert.Equal(HttpStatusCode.NotFound, r.StatusCode);
    }

    [Fact]
    public async Task VoicevoxDown_ListsTheTeachersLastSeen_AndTheirQueryWaitsForIt()
    {
        string dir = Path.Combine(Path.GetTempPath(), "irodori-teacher-" + Guid.NewGuid().ToString("N"));
        string file = Path.Combine(dir, "voicevox-teachers.json");
        try
        {
            int id;
            await using (var first = await Start(new FakeVoicevox(), file))
                id = (int)(await Singers(first)).Single(x => (string)x!["name"]! == "波音リツ（VOICEVOX）")!["styles"]![0]!["id"]!;
            Assert.True(File.Exists(file));

            var voicevox = new FakeVoicevox { Down = true };
            await using var s = await Start(voicevox, file);
            var teacher = (await Singers(s)).Single(x => (string)x!["name"]! == "波音リツ（VOICEVOX）")!;
            Assert.Equal(id, (int)teacher["styles"]![0]!["id"]!);
            var r = await s.PostJsonAsync($"/sing_frame_audio_query?speaker={id}", Score().ToJsonString());
            Assert.Equal(HttpStatusCode.ServiceUnavailable, r.StatusCode);
            Assert.Contains("VOICEVOX", (string)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]!);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public async Task NeverSeen_AndOff_ListNoTeachers()
    {
        await using (var down = await Start(new FakeVoicevox { Down = true }))
            Assert.DoesNotContain(await Singers(down), x => ((string)x!["name"]!).EndsWith("（VOICEVOX）"));

        var voicevox = new FakeVoicevox();
        await using var off = await Start(voicevox, teacherOn: false);
        Assert.DoesNotContain(await Singers(off), x => ((string)x!["name"]!).EndsWith("（VOICEVOX）"));
        Assert.Empty(voicevox.Requests);
    }

    [Fact]
    public async Task TheTermsLastSeen_StayWhenTheyCannotBeFetched()
    {
        var voicevox = new FakeVoicevox();
        var teachers = new VoicevoxTeachers("http://127.0.0.1:50021", null, voicevox);
        Assert.Equal("波音リツの規約", Assert.Single(await teachers.RefreshAsync()).RemotePolicy);
        voicevox.InfoDown = true;
        Assert.Equal("波音リツの規約", Assert.Single(await teachers.RefreshAsync()).RemotePolicy);
    }

    [Fact]
    public async Task LookupsAtOnce_LeaveTheFileAsTheListInMemory()
    {
        string dir = Path.Combine(Path.GetTempPath(), "irodori-teacher-" + Guid.NewGuid().ToString("N"));
        string file = Path.Combine(dir, "voicevox-teachers.json");
        try
        {
            var teachers = new VoicevoxTeachers("http://127.0.0.1:50021", file, new FakeVoicevox());
            await Task.WhenAll(Enumerable.Range(0, 16).Select(_ => Task.Run(() => teachers.RefreshAsync())));
            Assert.Equal(teachers.Known.Select(t => t.Id), new VoicevoxTeachers("http://127.0.0.1:50021", file, new FakeVoicevox { Down = true }).Known.Select(t => t.Id));
            Assert.False(File.Exists(file + ".tmp"));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public async Task AnEngineLookingForTeachers_IsToldNone()
    {
        // When the URL leads back to an engine of this kind, its answer lists no teachers, so the lookup does not loop.
        var voicevox = new FakeVoicevox();
        await using var s = await Start(voicevox);
        using var request = new HttpRequestMessage(HttpMethod.Get, "/singers");
        request.Headers.Add(VoicevoxTeachers.LookupHeader, "1");
        var singers = JsonNode.Parse(await (await s.Client.SendAsync(request)).Content.ReadAsStringAsync())!.AsArray();
        Assert.Contains(singers, x => (string)x!["name"]! == "alice");
        Assert.DoesNotContain(singers, x => ((string)x!["name"]!).EndsWith("（VOICEVOX）"));
        Assert.Empty(voicevox.Requests);

        // And it sends the header itself.
        await Singers(s);
        Assert.NotEmpty(voicevox.Requests);
        Assert.All(voicevox.Headers, h => Assert.True(h));
    }

    [Fact]
    public async Task ARedirect_IsNotFollowed()
    {
        // A server on this PC that sends the score elsewhere (307): the teacher does not follow it.
        using var elsewhere = new System.Net.Sockets.TcpListener(IPAddress.Loopback, 0);
        using var redirecting = new System.Net.Sockets.TcpListener(IPAddress.Loopback, 0);
        elsewhere.Start();
        redirecting.Start();
        int target = ((IPEndPoint)elsewhere.LocalEndpoint).Port;
        var accepted = elsewhere.AcceptTcpClientAsync();
        var serve = Task.Run(async () =>
        {
            using var client = await redirecting.AcceptTcpClientAsync();
            using var stream = client.GetStream();
            var buffer = new byte[65536];
            await stream.ReadAsync(buffer);
            var answer = Encoding.ASCII.GetBytes($"HTTP/1.1 307 Temporary Redirect\r\nLocation: http://127.0.0.1:{target}/sing_frame_audio_query?speaker=6000\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            await stream.WriteAsync(answer);
        });
        var teachers = new VoicevoxTeachers($"http://127.0.0.1:{((IPEndPoint)redirecting.LocalEndpoint).Port}", null);
        var teacher = new VoicevoxTeacher(1, 6000, "ノーマル", "u", "r", "波音リツ", null);
        var (status, _) = await teachers.PostAsync("/sing_frame_audio_query", teacher, Score(), CancellationToken.None);
        await serve;
        Assert.Equal(307, status);
        Assert.False(accepted.Wait(TimeSpan.FromMilliseconds(300)));
    }

    [Theory]
    [InlineData("http://127.0.0.1:50021", "http://127.0.0.1:50021")]
    [InlineData(" http://localhost:50025/ ", "http://localhost:50025")]
    [InlineData("http://[::1]:50021", "http://[::1]:50021")]
    [InlineData("", VoicevoxSettings.DefaultSongTeacherUrl)]
    public void TheEnginesUrl_IsOneOnThisPc(string given, string kept) =>
        Assert.Equal(kept, VoicevoxSettings.FromJson(new JsonObject { ["song_teacher_url"] = given }).SongTeacherUrl);

    [Theory]
    [InlineData("http://192.168.1.2:50021")]
    [InlineData("https://127.0.0.1:50021")]
    [InlineData("http://127.0.0.1:50021/api")]
    [InlineData("http://user@127.0.0.1:50021")]
    [InlineData("127.0.0.1:50021")]
    public void OtherUrls_AreRefused(string given) =>
        Assert.Throws<ArgumentException>(() => VoicevoxSettings.FromJson(new JsonObject { ["song_teacher_url"] = given }));

    [Fact]
    public void ChangingTheTeacher_NeedsARestart()
    {
        var running = new VoicevoxSettings { Song = "on" };
        Assert.Equal("on", running.SongTeacher);
        Assert.True(running.SongTeacherOn);
        Assert.False(new VoicevoxSettings { Song = "off" }.SongTeacherOn);
        Assert.True((running with { SongTeacher = "off" }).NeedsRestartFrom(running));
        Assert.True((running with { SongTeacherUrl = "http://127.0.0.1:50022" }).NeedsRestartFrom(running));
        Assert.Equal("on", (string?)running.ToJson()["song_teacher"]);
    }
}
