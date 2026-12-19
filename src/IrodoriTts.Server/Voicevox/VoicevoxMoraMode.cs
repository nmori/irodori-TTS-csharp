using System.Text.Json;
using System.Text.Json.Nodes;
using IrodoriTts.Audio;

namespace IrodoriTts.Server.Voicevox;

/// <summary>
/// What the sentences the editor asked about read as: which text a query's morae were read from (so that the model
/// says the sentence again, kanji and all, and not its kana), and the accent each phrase was reported with (a phrase
/// whose accent differs has been changed by the user). Kept in a file next to the settings (the editor asks again
/// after the engine restarts), the most recently used first kept.
/// </summary>
public sealed class VoicevoxReadings
{
    public const int MaxSentences = 3000, MaxSegments = 10000, MaxAccents = 20000;

    private readonly object _gate = new();
    private readonly OrderedDictionary<string, string> _sentences = new();
    private readonly OrderedDictionary<string, string> _segments = new();
    private readonly OrderedDictionary<string, int> _accents = new();
    private bool _saving, _dirty;

    /// <summary>The file (null: kept in memory only).</summary>
    public string? FilePath { get; }

    /// <summary>A problem reading the file at start-up (null: none).</summary>
    public string? LoadError { get; }

    public VoicevoxReadings(string? filePath)
    {
        FilePath = filePath;
        if (filePath is null || !File.Exists(filePath)) return;
        try
        {
            if (JsonNode.Parse(File.ReadAllText(filePath)) is not JsonObject json) return;
            foreach (var (k, v) in json["sentences"] as JsonObject ?? []) if (v is JsonValue s && s.TryGetValue<string>(out var t)) _sentences[k] = t;
            foreach (var (k, v) in json["segments"] as JsonObject ?? []) if (v is JsonValue s && s.TryGetValue<string>(out var t)) _segments[k] = t;
            foreach (var (k, v) in json["accents"] as JsonObject ?? []) if (v is JsonValue s && s.TryGetValue<int>(out var a)) _accents[k] = a;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            LoadError = $"{filePath} を読めませんでした（{ex.Message}）。";
        }
    }

    private static void Put<T>(OrderedDictionary<string, T> map, string key, T value, int max)
    {
        map.Remove(key);
        map.Add(key, value);
        while (map.Count > max) map.RemoveAt(0);
    }

    private static bool Use<T>(OrderedDictionary<string, T> map, string key, out T value)
    {
        if (!map.TryGetValue(key, out value!)) return false;
        map.Remove(key);
        map.Add(key, value);
        return true;
    }

    /// <summary>
    /// The text the morae of <paramref name="query"/> say: the sentence they were read from, else each segment's
    /// (the kana of a segment the user retyped).
    /// </summary>
    internal string TextOf(VoicevoxMoraQuery query)
    {
        lock (_gate)
        {
            if (Use(_sentences, query.Key, out var sentence)) return sentence;
            return string.Concat(Enumerable.Range(0, query.Segments.Count).Select(s =>
                Use(_segments, query.SegmentKey(s), out var text) ? text : query.SegmentText(s)));
        }
    }

    /// <summary>Remember that <paramref name="query"/> was read from <paramref name="sentence"/> (its segments from <paramref name="segments"/>).</summary>
    internal void Remember(VoicevoxMoraQuery query, string sentence, IReadOnlyList<string> segments)
    {
        lock (_gate)
        {
            Put(_sentences, query.Key, sentence, MaxSentences);
            for (int s = 0; s < query.Segments.Count && s < segments.Count; s++) Put(_segments, query.SegmentKey(s), segments[s], MaxSegments);
            for (int p = 0; p < query.Phrases.Count; p++) Put(_accents, query.AccentKey(p), query.Phrases[p].Accent, MaxAccents);
        }
        Changed();
    }

    /// <summary>
    /// The accent phrase <paramref name="phrase"/> of <paramref name="query"/> was reported with; a phrase not seen
    /// before (one the editor split off, or retyped) is taken to have the accent it has now.
    /// </summary>
    internal int AccentOf(VoicevoxMoraQuery query, int phrase)
    {
        string key = query.AccentKey(phrase);
        lock (_gate)
        {
            if (Use(_accents, key, out int accent)) return accent;
            Put(_accents, key, query.Phrases[phrase].Accent, MaxAccents);
        }
        Changed();
        return query.Phrases[phrase].Accent;
    }

    private void Changed()
    {
        if (FilePath is null) return;
        lock (_gate)
        {
            _dirty = true;
            if (_saving) return;
            _saving = true;
        }
        // Written a moment later, once for a burst of changes.
        _ = Task.Run(async () =>
        {
            await Task.Delay(1000);
            Save();
        });
    }

    /// <summary>Write the file now (when it has changed).</summary>
    public void Save()
    {
        string json;
        lock (_gate)
        {
            _saving = false;
            if (!_dirty || FilePath is null) return;
            _dirty = false;
            var o = new JsonObject
            {
                ["sentences"] = new JsonObject(_sentences.Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)kv.Value))),
                ["segments"] = new JsonObject(_segments.Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)kv.Value))),
                ["accents"] = new JsonObject(_accents.Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)kv.Value))),
            };
            json = o.ToJsonString();
        }
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(FilePath))!);
            string temp = FilePath + ".tmp";
            File.WriteAllText(temp, json);
            File.Move(temp, FilePath, overwrite: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Console.WriteLine($"[voicevox] the readings could not be saved: {ex.Message}");
        }
    }
}

/// <summary>Speech as the model said a text, with what the phoneme recognizer and the F0 estimate make of it.</summary>
internal sealed class MoraSpeech(float[] audio, int rate, IReadOnlyList<int> joins)
{
    private PhonemeLattice? _lattice;
    private F0Track? _f0;

    public float[] Audio { get; } = audio;
    public int Rate { get; } = rate;
    public IReadOnlyList<int> Joins { get; } = joins;

    public PhonemeLattice Lattice(IPhonemeRecognizer recognizer)
    {
        lock (this) return _lattice ??= recognizer.Recognize(Audio, Rate);
    }

    public F0Track F0
    {
        get
        {
            lock (this) return _f0 ??= Prosody.EstimateF0(Audio, Rate);
        }
    }
}

/// <summary>
/// Editing morae (the engine setting mora_editing; manifest: adjust_mora_pitch, adjust_phoneme_length). The model has
/// no morae, so they are read from what it said: /audio_query synthesizes the sentence (kept for /synthesis), reads
/// its morae with the phoneme recognizer and reports their lengths and pitch as measured (see
/// <see cref="MoraAlignment"/>). /mora_data measures the sentence again for the morae it is given, and /synthesis
/// takes what differs from the measure as the user's edits and applies them to the speech
/// (<see cref="VoicevoxProsody.ApplyMoras"/>).
/// </summary>
internal sealed class VoicevoxMoraMode(Task<IPhonemeRecognizer?> recognizer, VoicevoxReadings readings)
{
    /// <summary>Speech kept for /synthesis (several lines of the editor; about 2 MB for 10 s each).</summary>
    public const int MaxSpeeches = 24;

    private readonly object _gate = new();
    private readonly OrderedDictionary<string, Task<MoraSpeech>> _speeches = new();

    public VoicevoxReadings Readings => readings;

    /// <summary>The recognizer, waiting a little for it while it loads (null: none).</summary>
    public async Task<IPhonemeRecognizer?> RecognizerAsync()
    {
        if (!recognizer.IsCompleted) await Task.WhenAny(recognizer, Task.Delay(TimeSpan.FromSeconds(10)));
        return recognizer.IsCompletedSuccessfully ? recognizer.Result : null;
    }

    /// <summary>The speech for <paramref name="key"/>: kept, or made by <paramref name="make"/> (once for requests at the same time).</summary>
    public async Task<MoraSpeech> SpeechAsync(string key, Func<Task<MoraSpeech>> make)
    {
        Task<MoraSpeech> task;
        lock (_gate)
        {
            if (_speeches.Remove(key, out var kept)) task = kept;
            else task = make();
            _speeches.Add(key, task);
            while (_speeches.Count > MaxSpeeches) _speeches.RemoveAt(0);
        }
        try
        {
            return await task;
        }
        catch
        {
            lock (_gate)
            {
                if (_speeches.TryGetValue(key, out var t) && t == task) _speeches.Remove(key);
            }
            throw;
        }
    }

    /// <summary>Where the morae of <paramref name="query"/> are in <paramref name="speech"/>, and what they measure.</summary>
    public static (SegmentSpan[] Spans, (MoraMeasure[][] Moras, double[] Pauses) Measured) Measure(MoraSpeech speech, VoicevoxMoraQuery query, IPhonemeRecognizer recognizer)
    {
        var targets = query.Targets();
        var spans = MoraAlignment.Align(speech.Lattice(recognizer), speech.Audio, speech.Rate, targets);
        return (spans, MoraAlignment.Measure(targets, spans, speech.F0, speech.Rate));
    }

    /// <summary>
    /// The accent phrases of <paramref name="reading"/> as said in <paramref name="speech"/>: a phrase per piece of
    /// the text up to punctuation, its morae as the recognizer read them (the piece's characters when it read none),
    /// with no values yet. Also each piece's text.
    /// </summary>
    public static (JsonArray Phrases, List<string> Segments) Read(MoraSpeech speech, string reading, IPhonemeRecognizer recognizer)
    {
        var plain = VoicevoxText.ToAccentPhrases(reading);
        var pieces = plain.OfType<JsonObject>().ToList();
        var texts = pieces.Select(p => VoicevoxText.FromAccentPhrases(new JsonArray(p.DeepClone()))).ToList();

        var lattice = speech.Lattice(recognizer);
        var decoded = MoraAlignment.Moras(MoraAlignment.Decode(lattice));
        var phrases = VoicevoxProsody.Phrases(plain);
        var cuts = Partition(decoded, phrases.Select(p => p.Weight).ToList(), lattice, Prosody.FindSilences(speech.Audio, speech.Rate), speech.Rate);
        var heard = new List<DecodedMora>[pieces.Count];
        for (int i = 0; i < heard.Length; i++) heard[i] = decoded.GetRange(cuts[i], cuts[i + 1] - cuts[i]);

        var result = new JsonArray();
        for (int i = 0; i < pieces.Count; i++)
        {
            var phrase = (JsonObject)pieces[i].DeepClone();
            if (heard[i].Count > 0)
            {
                string? previous = null;
                var moras = new JsonArray();
                foreach (var m in heard[i])
                {
                    moras.Add(new JsonObject
                    {
                        ["text"] = VoicevoxMoras.Text(m.Consonant, m.Vowel, previous),
                        ["consonant"] = m.Consonant,
                        ["consonant_length"] = m.Consonant is null ? null : VoicevoxMoraQuery.DefaultConsonantLength,
                        ["vowel"] = m.Vowel,
                        ["vowel_length"] = VoicevoxMoraQuery.DefaultVowelLength,
                        ["pitch"] = 0.0,
                    });
                    previous = m.Vowel;
                }
                phrase["moras"] = moras;
                phrase["accent"] = moras.Count;
            }
            result.Add(phrase);
        }
        return (result, texts);
    }

    /// <summary>
    /// Which of the morae heard belong to which piece of the text: cuts [0 = c0 ≤ c1 ≤ … ≤ cK = morae) chosen
    /// (dynamic programming) to fall where the speech is silent, the longer the better, and near where the pieces'
    /// lengths (<paramref name="weights"/>) put them.
    /// </summary>
    internal static int[] Partition(IReadOnlyList<DecodedMora> moras, IReadOnlyList<double> weights, PhonemeLattice lattice,
        IReadOnlyList<(int Start, int End)> silences, int rate)
    {
        int k = weights.Count, n = moras.Count;
        var cuts = new int[k + 1];
        cuts[k] = n;
        if (k <= 1 || n == 0) return cuts;
        // The silence (seconds) between mora c - 1 and mora c.
        var silence = new double[n + 1];
        for (int c = 1; c < n; c++)
        {
            int a = (int)(lattice.TimeOf(moras[c - 1].LastFrame + 0.5) * rate), b = (int)(lattice.TimeOf(moras[c].Frame - 0.5) * rate);
            foreach (var (start, end) in silences) silence[c] += Math.Max(0, Math.Min(end, b) - Math.Max(start, a)) / (double)rate;
        }
        double total = weights.Sum(), done = 0;
        // Seconds of silence a cut as far off its place as the whole sentence is worth: a silence between sentences
        // (about 0.6 s and more) outweighs the text's lengths, which are rough for kanji.
        const double Misplaced = 0.5;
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
                    // A silence counts once (two cuts at one place leave a piece with no morae).
                    double v = best[i - 1, p] + (p == c ? 0 : silence[c]) - Misplaced * Math.Abs(c / (double)n - expected);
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
}
