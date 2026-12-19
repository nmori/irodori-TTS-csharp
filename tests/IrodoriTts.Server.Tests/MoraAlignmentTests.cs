using System.Text.Json.Nodes;
using IrodoriTts.Audio;
using IrodoriTts.Server.Voicevox;

namespace IrodoriTts.Server.Tests;

/// <summary>The parts of mora editing: kana, the recognizer's output read and aligned, and the edits applied.</summary>
public class MoraAlignmentTests
{
    private const int Rate = 48000;

    [Fact]
    public void Kana_SplitsIntoMoraeWithTheirPhonemes()
    {
        var moras = VoicevoxMoras.Split("きょうはヴァイオリンッ")!;
        Assert.Equal(["キョ", "ウ", "ハ", "ヴァ", "イ", "オ", "リ", "ン", "ッ"], moras.Select(m => m.Text));
        Assert.Equal(("ky", "o"), (moras[0].Consonant, moras[0].Vowel));
        Assert.Equal(("v", "a"), (moras[3].Consonant, moras[3].Vowel));
        Assert.Equal((null, "N"), (moras[7].Consonant, moras[7].Vowel));
        Assert.Equal((null, "cl"), (moras[8].Consonant, moras[8].Vowel));
        Assert.Equal("o", VoicevoxMoras.Split("キョー")![1].Vowel);
        Assert.Null(VoicevoxMoras.Split("今日"));
        Assert.Null(VoicevoxMoras.Split("ーア"));
    }

    [Theory]
    [InlineData("ky", "o", null, "キョ")]
    [InlineData("j", "i", null, "ジ")]       // not ヂ
    [InlineData(null, "o", "o", "ー")]       // a vowel said again is long
    [InlineData(null, "o", "a", "オ")]
    [InlineData("s", "U", null, "ス")]       // devoiced
    [InlineData(null, "N", "N", "ン")]
    public void Phonemes_AreWrittenInKatakana(string? consonant, string vowel, string? previous, string text) =>
        Assert.Equal(text, VoicevoxMoras.Text(consonant, vowel, previous));

    [Fact]
    public void AquesTalkKana_BecomesAccentPhrases()
    {
        var phrases = VoicevoxMoraQuery.FromKana("コンニチ'ワ、_シタ'/ア'メ？")!;
        Assert.Equal(3, phrases.Count);
        Assert.Equal(4, (int)phrases[0]!["accent"]!);
        Assert.NotNull(phrases[0]!["pause_mora"]);
        Assert.Equal("I", (string)phrases[1]!["moras"]![0]!["vowel"]!);
        Assert.Equal(0.0, (double)phrases[1]!["moras"]![0]!["pitch"]!);
        Assert.Null(phrases[1]!["pause_mora"]);
        Assert.True((bool)phrases[2]!["is_interrogative"]!);
        Assert.Equal(1, (int)phrases[2]!["accent"]!);
        Assert.Null(VoicevoxMoraQuery.FromKana("今日'ワ"));
        Assert.Null(VoicevoxMoraQuery.FromKana("'ア"));
        // And back.
        Assert.Equal("コンニチ'ワ、_シタ'/ア'メ？", VoicevoxMoraQuery.Kana(phrases));
    }

    /// <summary>A lattice where each token is heard at its frame (log-probability 0) and the blank everywhere else.</summary>
    private static PhonemeLattice Lattice(int frames, params (string Token, int Frame)[] heard)
    {
        var vocab = FakeRecognizer.Vocab;
        var lp = new float[frames * vocab.Length];
        Array.Fill(lp, -10f);
        for (int f = 0; f < frames; f++) lp[f * vocab.Length] = 0;
        foreach (var (token, frame) in heard)
        {
            lp[frame * vocab.Length] = -10;
            lp[frame * vocab.Length + Array.IndexOf(vocab, token)] = 0;
        }
        return new PhonemeLattice(lp, vocab, 0.02, 0.01);
    }

    private static float[] Tone(double seconds, params (double From, double To)[] silences)
    {
        var x = new float[(int)(seconds * Rate)];
        for (int i = 0; i < x.Length; i++)
        {
            double t = i / (double)Rate;
            if (!silences.Any(s => t >= s.From && t < s.To)) x[i] = 0.3f * MathF.Sin(2 * MathF.PI * 200 * i / Rate);
        }
        return x;
    }

    [Fact]
    public void Align_PutsEachMoraWhereItsPhonemesAre()
    {
        // カ at frames 10 / 12, ン at 20, then a silence, then サ at 60 / 62; 1.0 s of speech.
        var lattice = Lattice(50 + 30, ("k", 10), ("a", 12), ("N", 20), ("s", 60), ("a", 62));
        var audio = Tone(1.6, (0.5, 1.15));
        var targets = new List<SegmentTarget>
        {
            new([new MoraTarget("k", "a"), new MoraTarget(null, "N")], true),
            new([new MoraTarget("s", "a")], false),
        };
        var spans = MoraAlignment.Align(lattice, audio, Rate, targets);
        int Sample(double frame) => (int)Math.Round((0.01 + frame * 0.02) * Rate);
        Assert.Equal(Sample(11.5), spans[0].Moras[0].VowelStart);                 // the vowel's frame
        Assert.Equal(Sample(19.5), spans[0].Moras[1].Start);                      // ン
        Assert.Equal(spans[0].Moras[1].Start, spans[0].Moras[0].End);
        // The pause is the silence; the next mora starts as it ends.
        Assert.Equal((0.5 * Rate, 1.15 * Rate), ((double)spans[0].Pause.Start, (double)spans[0].Pause.End), new ToleranceComparer(0.01 * Rate));
        Assert.Equal(spans[0].Pause.Start, spans[0].Moras[1].End);
        Assert.Equal(spans[0].Pause.End, spans[1].Moras[0].Start);
        Assert.Equal(Sample(61.5), spans[1].Moras[0].VowelStart);

        var measured = MoraAlignment.Measure(targets, spans, Prosody.EstimateF0(audio, Rate), Rate);
        Assert.Equal(Math.Log(200), measured.Moras[0][0].Pitch, 2);
        Assert.Equal(0.65, measured.Pauses[0], 1);
        Assert.Null(measured.Moras[0][1].ConsonantLength);
        // The first mora starts with the speech (the recognizer marks its consonant a little late).
        Assert.Equal(0, spans[0].Moras[0].Start);
        Assert.Equal(spans[0].Moras[0].VowelStart / (double)Rate, measured.Moras[0][0].ConsonantLength!.Value, 3);
    }

    private sealed class ToleranceComparer(double tolerance) : IEqualityComparer<(double, double)>
    {
        public bool Equals((double, double) a, (double, double) b) => Math.Abs(a.Item1 - b.Item1) <= tolerance && Math.Abs(a.Item2 - b.Item2) <= tolerance;
        public int GetHashCode((double, double) obj) => 0;
    }

    [Fact]
    public void Align_GivesAMoraOfNoKanaTheSoundBetweenItsNeighbours()
    {
        var lattice = Lattice(50, ("k", 5), ("a", 7), ("t", 20), ("o", 22), ("s", 40), ("a", 42));
        var audio = Tone(1.0);
        // カ, two characters said as "to", サ.
        var targets = new List<SegmentTarget> { new([new MoraTarget("k", "a"), new MoraTarget(null, null), new MoraTarget(null, null), new MoraTarget("s", "a")], false) };
        var spans = MoraAlignment.Align(lattice, audio, Rate, targets)[0].Moras;
        Assert.True(spans[1].Start > spans[0].VowelStart && spans[2].Start > spans[1].Start && spans[3].Start > spans[2].Start);
        Assert.Equal(spans[2].Start - spans[1].Start, spans[3].Start - spans[2].Start, 1.0);
    }

    [Fact]
    public void Partition_CutsTheMoraeHeardWhereTheSpeechIsSilent()
    {
        // そうですか？ (a short silence inside ですか) | それなら、 | また: the cuts go at the long silences.
        var moras = new List<DecodedMora>();
        int frame = 0;
        void Say(int count, int gapAfter)
        {
            for (int i = 0; i < count; i++)
            {
                moras.Add(new DecodedMora(null, "a", frame, frame + 1));
                frame += 5;
            }
            frame += gapAfter;
        }
        Say(4, 4);    // そうです + a 0.08 s pause
        Say(1, 40);   // か + 0.8 s
        Say(4, 30);   // それなら + 0.6 s
        Say(2, 0);    // また
        var lattice = Lattice(frame + 10);
        var silences = new List<(int, int)>();
        int at = 0;
        foreach (var (count, gap) in new[] { (4, 4), (1, 40), (4, 30), (2, 0) })
        {
            at += count * 5;
            if (gap > 0) silences.Add(((int)(lattice.TimeOf(at - 3) * Rate), (int)(lattice.TimeOf(at + gap) * Rate)));
            at += gap;
        }
        var cuts = VoicevoxMoraMode.Partition(moras, [5, 4, 12], lattice, silences, Rate);
        Assert.Equal([0, 5, 9, 11], cuts);
    }

    private static MoraEdits Edits(SegmentSpan[] spans, Func<int, int, double>? vowelRatio = null, Func<int, int, double>? pitch = null, double?[]? pauses = null) => new()
    {
        Spans = spans,
        ConsonantRatio = spans.Select(s => s.Moras.Select(_ => 1.0).ToArray()).ToArray(),
        VowelRatio = spans.Select((s, g) => s.Moras.Select((_, m) => vowelRatio?.Invoke(g, m) ?? 1).ToArray()).ToArray(),
        PitchDelta = spans.Select((s, g) => s.Moras.Select((_, m) => pitch?.Invoke(g, m) ?? 0).ToArray()).ToArray(),
        PauseSeconds = pauses ?? new double?[spans.Length],
        QuestionEnds = [],
    };

    // Two morae of 0.2 s, a pause of 0.3 s, a mora of 0.2 s.
    private static readonly SegmentSpan[] Spans =
    [
        new([new MoraSpan(0, 2400, 9600), new MoraSpan(9600, 12000, 19200)], (19200, 33600)),
        new([new MoraSpan(33600, 36000, 43200)], (43200, 43200)),
    ];

    [Fact]
    public void ApplyMoras_StretchesTheEditedVowel()
    {
        var audio = Tone(0.9, (0.4, 0.7));
        var settings = new VoicevoxProsodySettings();
        var output = VoicevoxProsody.ApplyMoras(audio, Rate, Edits(Spans, vowelRatio: (g, m) => g == 0 && m == 1 ? 2.0 : 1.0), settings);
        // The vowel was 0.15 s: 0.15 s longer.
        Assert.Equal(audio.Length + 7200, output.Length, 2.0);
        // Unedited, nothing changes.
        Assert.Same(audio, VoicevoxProsody.ApplyMoras(audio, Rate, Edits(Spans), settings));
    }

    [Fact]
    public void ApplyMoras_MovesThePitchOfTheEditedMoraOnly()
    {
        var audio = Tone(0.9, (0.4, 0.7));
        var output = VoicevoxProsody.ApplyMoras(audio, Rate, Edits(Spans, pitch: (g, m) => g == 1 ? 0.2 : 0), new VoicevoxProsodySettings());
        Assert.Equal(audio.Length, output.Length);
        var f0 = Prosody.EstimateF0(output, Rate);
        double Median(double from, double to)
        {
            var hz = f0.Hz.Where((h, i) => h > 0 && i * f0.Hop >= from * Rate && i * f0.Hop < to * Rate).OrderBy(h => h).ToList();
            return hz[hz.Count / 2];
        }
        Assert.InRange(Median(0.05, 0.35), 197, 203);
        Assert.InRange(Median(0.75, 0.88), 200 * Math.Exp(0.2) - 5, 200 * Math.Exp(0.2) + 5);
    }

    [Theory]
    [InlineData(0.8, null, 1.0, 0.5)]    // the pause edited: 0.3 → 0.8 s
    [InlineData(0.8, 0.1, 1.0, -0.2)]    // pauseLength replaces the edit (VOICEVOX)
    [InlineData(null, null, 2.0, 0.3)]   // pauseLengthScale
    public void ApplyMoras_MakesThePauseAsLongAsAsked(double? edited, double? pauseLength, double scale, double longer)
    {
        var audio = Tone(0.9, (0.4, 0.7));
        var settings = new VoicevoxProsodySettings { PauseLength = pauseLength, PauseLengthScale = scale };
        var output = VoicevoxProsody.ApplyMoras(audio, Rate, Edits(Spans, pauses: [edited, null]), settings);
        Assert.Equal(audio.Length + longer * Rate, output.Length, 2.0);
    }

    [Fact]
    public void ApplyMoras_TakesTheSpeedWithTheLengths()
    {
        var audio = Tone(0.9, (0.4, 0.7));
        var output = VoicevoxProsody.ApplyMoras(audio, Rate, Edits(Spans, vowelRatio: (g, m) => g == 1 ? 2.0 : 1.0), new VoicevoxProsodySettings { SpeedScale = 2 });
        Assert.Equal((audio.Length + 7200) / 2.0, output.Length, 3.0);
    }

    [Fact]
    public void Readings_AreKeptInTheirFile()
    {
        string file = Path.Combine(Path.GetTempPath(), $"irodori-readings-{Guid.NewGuid():N}.json");
        try
        {
            var query = VoicevoxMoraQuery.Parse(VoicevoxMoraQuery.FromKana("キョ'ーワ、ハレ'"));
            var readings = new VoicevoxReadings(file);
            readings.Remember(query, "今日は、晴れ", ["今日は、", "晴れ"], "voice");
            readings.Save();
            var again = new VoicevoxReadings(file);
            Assert.Null(again.LoadError);
            Assert.Equal("今日は、晴れ", again.TextOf(query));
            Assert.Equal(2, again.AccentOf(query, 1, "voice"));
            // A retyped segment is said as kana, the rest as written.
            var retyped = VoicevoxMoraQuery.Parse(VoicevoxMoraQuery.FromKana("キョ'ーワ、アメ'"));
            Assert.Equal("今日は、アメ", again.TextOf(retyped));
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void Edits_LeaveMoraeOfNoKanaAlone()
    {
        var phrases = VoicevoxText.ToAccentPhrases("今日は。");
        var query = VoicevoxMoraQuery.Parse(phrases);
        Assert.All(query.Targets()[0].Moras, t => Assert.True(t.IsOpaque));
        var baseline = (new[] { new[] { new MoraMeasure(null, 0.2, 6), new MoraMeasure(null, 0.2, 6), new MoraMeasure(null, 0.2, 6) } }, new[] { 0.0 });
        var spans = new[] { new SegmentSpan([new MoraSpan(0, 0, 9600), new MoraSpan(9600, 9600, 19200), new MoraSpan(19200, 19200, 28800)], (28800, 28800)) };
        Assert.False(query.Edits(baseline, spans).Any);
    }

    private static List<DecodedMora> Heard(string kana) =>
        VoicevoxMoras.Split(kana)!.Select((m, i) => new DecodedMora(m.Consonant, m.Vowel, 10 * i, 10 * i + 5)).ToList();

    [Theory]
    [InlineData("明日の会議は午後三時から始まります。", "アシタノカイギワゴゴサンジカラハジマリマス", new[] { 4, 8, 15 })]
    // Read wrong in places (キョー → ジョー, サンポ → サンコ): the kana around still place the words.
    [InlineData("今日は散歩に行きましょう", "ジョーワサンコニイキマショー", new[] { 3, 7 })]
    [InlineData("ゲームをプレイする", "ゲーム オ プレイスル", new[] { 4 })]
    [InlineData("それならまたこんどにしましょう", "ソレナラマタコンドニシマショー", new int[0])]   // all hiragana: one phrase
    public void Words_BeginWhereLettersFollowHiragana(string text, string heard, int[] cuts)
    {
        Assert.Equal(cuts, VoicevoxMoraMode.WordCuts(text, Heard(heard.Replace(" ", ""))));
    }

    [Fact]
    public void Accent_IsWhereThePitchFalls()
    {
        Assert.Equal(1, VoicevoxMoraQuery.EstimateAccent([6.0, 5.7, 5.65, 5.6]));
        Assert.Equal(3, VoicevoxMoraQuery.EstimateAccent([5.6, 5.9, 5.9, 5.6, 5.55]));
        Assert.Equal(4, VoicevoxMoraQuery.EstimateAccent([5.6, 5.8, 5.82, 5.83]));    // no fall: flat (the length)
        Assert.Equal(2, VoicevoxMoraQuery.EstimateAccent([5.6, 5.9, 0, 5.5]));        // an unvoiced mora between
        // Said flat (4): moved to 2, only the morae after the second go down, by the phrase's step (5.75 - 5.6 = 0.15).
        var pitches = VoicevoxMoraQuery.AccentPitches([5.6, 5.8, 0, 5.7], 4, 2);
        Assert.Equal([5.6, 5.8, 0, 5.55], pitches);
        // Moved to 1: the first goes up, the second down.
        Assert.Equal([5.75, 5.65, 0, 5.55], VoicevoxMoraQuery.AccentPitches([5.6, 5.8, 0, 5.7], 4, 1));
        Assert.Equal([5.6, 5.8, 0, 5.7], VoicevoxMoraQuery.AccentPitches([5.6, 5.8, 0, 5.7], 4, 4));
    }

    [Fact]
    public void Align_DoesNotPutンOnAConsonantN()
    {
        // ア, a weak ン at frame 3 (the blank is likelier there), ナ: ン is not taken for the n after it.
        var lattice = Lattice(12, ("a", 1), ("a", 2), ("n", 4), ("n", 5), ("n", 6), ("n", 7), ("a", 8), ("a", 9));
        int classes = lattice.Classes;
        lattice.LogProbs[3 * classes] = -0.3f;
        lattice.LogProbs[3 * classes + lattice.IndexOf("N")] = -0.7f;
        var targets = new List<SegmentTarget> { new([new MoraTarget(null, "a"), new MoraTarget(null, "N"), new MoraTarget("n", "a")], false) };
        var spans = MoraAlignment.Align(lattice, Tone(0.3), Rate, targets)[0].Moras;
        int Sample(double frame) => (int)Math.Round((0.01 + frame * 0.02) * Rate);
        Assert.Equal(Sample(2.5), spans[1].Start);
        Assert.Equal(Sample(3.5), spans[2].Start);
    }

    [Fact]
    public void Align_SharesTheSpeechEvenly_WhenItsTableWouldBeTooLarge()
    {
        // 3,000 morae (6,000 phonemes, a frame each) and 1,000 frames after them: past the table's limit.
        const int rate = 8000, morae = 3000;
        var heard = Enumerable.Range(0, 2 * morae).Select(i => (i % 2 == 0 ? "k" : "a", i)).ToArray();
        var lattice = Lattice(2 * morae + 1000, heard);
        Assert.True((long)lattice.Frames * (4 * morae + 1) > MoraAlignment.MaxCells);
        var audio = new float[(int)(lattice.Frames * 0.02 * rate)];
        for (int i = 0; i < audio.Length; i++) audio[i] = 0.3f * MathF.Sin(2 * MathF.PI * 200 * i / rate);
        var targets = new List<SegmentTarget> { new(Enumerable.Repeat(new MoraTarget("k", "a"), morae).ToList(), false) };
        var spans = MoraAlignment.Align(lattice, audio, rate, targets)[0].Moras;
        var lengths = spans.Select(s => s.End - s.Start).ToList();
        Assert.InRange(lengths.Max() - lengths.Min(), 0, 1);
    }

    [Fact]
    public void Partition_FindsTheSameCutsAsTryingEveryEarlierCut()
    {
        var random = new Random(7);
        for (int trial = 0; trial < 40; trial++)
        {
            int n = random.Next(0, 40), k = random.Next(1, 8), frame = 0;
            var moras = new List<DecodedMora>();
            var silences = new List<(int, int)>();
            var lattice = Lattice(1);
            for (int i = 0; i < n; i++)
            {
                moras.Add(new DecodedMora(null, "a", frame, frame + 1));
                frame += 3;
                if (random.Next(3) == 0)
                {
                    int gap = random.Next(1, 30);
                    silences.Add(((int)(lattice.TimeOf(frame - 1) * Rate), (int)(lattice.TimeOf(frame + gap) * Rate)));
                    frame += gap;
                }
            }
            var weights = Enumerable.Range(0, k).Select(_ => (double)random.Next(0, 10)).ToList();
            Assert.Equal(TryingEveryCut(moras, weights, lattice, silences, Rate), VoicevoxMoraMode.Partition(moras, weights, lattice, silences, Rate));
        }
    }

    /// <summary><see cref="VoicevoxMoraMode.Partition"/> as it was first written: each cut tried against every earlier one.</summary>
    private static int[] TryingEveryCut(IReadOnlyList<DecodedMora> moras, IReadOnlyList<double> weights, PhonemeLattice lattice,
        IReadOnlyList<(int Start, int End)> silences, int rate)
    {
        int k = weights.Count, n = moras.Count;
        var cuts = new int[k + 1];
        cuts[k] = n;
        if (k <= 1 || n == 0) return cuts;
        var silence = new double[n + 1];
        for (int c = 1; c < n; c++)
        {
            int a = (int)(lattice.TimeOf(moras[c - 1].LastFrame + 0.5) * rate), b = (int)(lattice.TimeOf(moras[c].Frame - 0.5) * rate);
            foreach (var (start, end) in silences) silence[c] += Math.Max(0, Math.Min(end, b) - Math.Max(start, a)) / (double)rate;
        }
        double total = weights.Sum(), done = 0;
        var best = new double[k, n + 1];
        var from = new int[k, n + 1];
        for (int c = 0; c <= n; c++) best[0, c] = c == 0 ? 0 : double.NegativeInfinity;
        for (int i = 1; i < k; i++)
        {
            done += weights[i - 1];
            double expected = total > 0 ? done / total : i / (double)k;
            for (int c = 0; c <= n; c++)
            {
                best[i, c] = double.NegativeInfinity;
                for (int p = 0; p <= c; p++)
                {
                    if (double.IsNegativeInfinity(best[i - 1, p])) continue;
                    double v = best[i - 1, p] + (p == c ? 0 : silence[c]) - 0.5 * Math.Abs(c / (double)n - expected);
                    if (v > best[i, c])
                    {
                        best[i, c] = v;
                        from[i, c] = p;
                    }
                }
            }
        }
        int at = 0;
        double top = double.NegativeInfinity;
        for (int c = 0; c <= n; c++)
        {
            if (best[k - 1, c] > top)
            {
                top = best[k - 1, c];
                at = c;
            }
        }
        for (int i = k - 1; i >= 1; i--)
        {
            cuts[i] = at;
            at = from[i, at];
        }
        return cuts;
    }

    [Fact]
    public void Words_AreNotLookedFor_InAPieceTooLongToLineUp()
    {
        string text = string.Concat(Enumerable.Repeat("あ山", 1100));
        var heard = Enumerable.Range(0, 3300).Select(i => new DecodedMora(null, "a", 10 * i, 10 * i + 5)).ToList();
        Assert.Empty(VoicevoxMoraMode.WordCuts(text, heard));
    }

    /// <summary>A query of kana whose morae have the given vowel lengths and pitch (and the given accents).</summary>
    private static VoicevoxMoraQuery Valued(string kana, double[] values, params int[] accents)
    {
        var phrases = VoicevoxMoraQuery.FromKana(kana)!;
        var moras = phrases.SelectMany(p => p!["moras"]!.AsArray()).Select(m => m!.AsObject()).ToList();
        for (int i = 0; i < moras.Count; i++)
        {
            moras[i]["vowel_length"] = values[i];
            moras[i]["pitch"] = 5 + values[i];
        }
        for (int i = 0; i < accents.Length; i++) phrases[i]!["accent"] = accents[i];
        return VoicevoxMoraQuery.Parse(phrases);
    }

    [Fact]
    public void Readings_TellSentencesOfTheSameReadingApart()
    {
        string file = Path.Combine(Path.GetTempPath(), $"irodori-readings-{Guid.NewGuid():N}.json");
        try
        {
            // 雨 and 飴 (both アメ) said by the same voice, and 雨 by another.
            var rain = Valued("アメ", [0.1234, 0.2], 1);
            var candy = Valued("アメ", [0.1111, 0.25], 2);
            var rainToo = Valued("アメ", [0.13, 0.21], 2);
            var readings = new VoicevoxReadings(file);
            readings.Remember(rain, "雨", ["雨"], "voice 1\n雨");
            readings.Remember(candy, "飴", ["飴"], "voice 1\n飴");
            readings.Remember(rainToo, "雨", ["雨"], "voice 2\n雨");
            readings.Save();
            foreach (var r in new[] { readings, new VoicevoxReadings(file) })
            {
                Assert.Equal("雨", r.TextOf(rain));
                Assert.Equal("飴", r.TextOf(candy));
                Assert.Equal("雨", r.TextOf(rainToo));
                // A mora edited: still the sentence most of its values were measured from.
                Assert.Equal("雨", r.TextOf(Valued("アメ", [0.1234, 0.3])));
                // Each speech's accent as it was reported.
                Assert.Equal(1, r.AccentOf(rain, 0, "voice 1\n雨"));
                Assert.Equal(2, r.AccentOf(candy, 0, "voice 1\n飴"));
                Assert.Equal(2, r.AccentOf(rainToo, 0, "voice 2\n雨"));
            }
            // Measured again (another style, /mora_data): those values name the sentence too.
            var again = Valued("アメ", [0.15, 0.22]);
            readings.Heard(again, "飴");
            Assert.Equal("飴", readings.TextOf(again));
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void Readings_RecoverUntouchedSegments_FromTheirOwnSentence()
    {
        string file = Path.Combine(Path.GetTempPath(), $"irodori-readings-{Guid.NewGuid():N}.json");
        try
        {
            // 雨、 and 飴、 both read アメ、 in one sentence; then 晴れ is retyped クモ.
            var query = VoicevoxMoraQuery.Parse(VoicevoxMoraQuery.FromKana("ア'メ、アメ'、ハ'レ"));
            var readings = new VoicevoxReadings(file);
            readings.Remember(query, "雨、飴、晴れ", ["雨、", "飴、", "晴れ"], "voice");
            readings.Save();
            var retyped = VoicevoxMoraQuery.Parse(VoicevoxMoraQuery.FromKana("ア'メ、アメ'、ク'モ"));
            foreach (var r in new[] { readings, new VoicevoxReadings(file) })
                Assert.Equal("雨、飴、クモ", r.TextOf(retyped));
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Theory]
    [InlineData("ア'メト/アメト'")]    // one segment
    [InlineData("ア'メト、アメト'、")]  // two segments that read the same
    public void Readings_KeepTheAccentOfEachOccurrenceOfAPhrase(string kana)
    {
        var query = VoicevoxMoraQuery.Parse(VoicevoxMoraQuery.FromKana(kana));
        var readings = new VoicevoxReadings(null);
        readings.Remember(query, "飴と雨と", ["飴と雨と"], "voice");
        Assert.Equal(1, readings.AccentOf(query, 0, "voice"));
        Assert.Equal(3, readings.AccentOf(query, 1, "voice"));
    }

    [Fact]
    public void Readings_AreSavedAgain_AfterAFailedWrite()
    {
        string file = Path.Combine(Path.GetTempPath(), $"irodori-readings-{Guid.NewGuid():N}.json");
        try
        {
            // A directory where the file goes: the write fails.
            Directory.CreateDirectory(file);
            var query = VoicevoxMoraQuery.Parse(VoicevoxMoraQuery.FromKana("ハレ'"));
            var readings = new VoicevoxReadings(file);
            readings.Remember(query, "晴れ", ["晴れ"], "voice");
            readings.Save();
            Assert.False(File.Exists(file));
            Directory.Delete(file);
            readings.Save();
            Assert.Equal("晴れ", new VoicevoxReadings(file).TextOf(query));
        }
        finally
        {
            if (Directory.Exists(file)) Directory.Delete(file);
            File.Delete(file);
            File.Delete(file + ".tmp");
        }
    }

    [Fact]
    public void Setting_IsOffByDefault_AndNeedsARestart()
    {
        var off = new VoicevoxSettings();
        Assert.False(off.MoraEditingOn);
        var on = VoicevoxSettings.FromJson(new JsonObject { ["mora_editing"] = "on" }, off);
        Assert.True(on.MoraEditingOn);
        Assert.True(on.NeedsRestartFrom(off));
        Assert.Equal("on", (string?)on.ToJson()["mora_editing"]);
        Assert.Throws<ArgumentException>(() => VoicevoxSettings.FromJson(new JsonObject { ["mora_editing"] = "yes" }));
    }
}
