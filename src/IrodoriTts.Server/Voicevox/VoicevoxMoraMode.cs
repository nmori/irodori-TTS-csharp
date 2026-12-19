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

    /// <summary>Sentences kept for one reading (雨 and 飴 both read アメ).</summary>
    public const int MaxSentencesPerReading = 8;

    /// <summary>
    /// A sentence a query's morae were read from, and the values (each mora's vowel length and pitch) they were
    /// reported with: of sentences that read the same, the one whose speech a query's values were measured from.
    /// Also each segment's key and text (none when not known), to say the segments a user left as they were when
    /// another is retyped.
    /// </summary>
    private sealed record Sentence(string Text, double[] Values, (string Key, string Text)[] Segments);

    private readonly object _gate = new();
    private readonly object _fileGate = new();
    private readonly OrderedDictionary<string, List<Sentence>> _sentences = new();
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
            foreach (var (k, v) in json["sentences"] as JsonObject ?? [])
            {
                var list = (v as JsonArray ?? []).OfType<JsonObject>()
                    .Where(o => o["text"] is JsonValue t && t.TryGetValue<string>(out _) && o["values"] is JsonArray)
                    .Select(o => new Sentence((string)o["text"]!, ((JsonArray)o["values"]!).Select(n => n is JsonValue x && x.TryGetValue<double>(out var d) ? d : double.NaN).ToArray(),
                        (o["segments"] as JsonArray ?? []).OfType<JsonArray>()
                            .Select(p => p is [JsonValue a, JsonValue b] && a.TryGetValue<string>(out var key) && b.TryGetValue<string>(out var text) ? (key, text) : default)
                            .Where(p => p.key is not null).ToArray()))
                    .ToList();
                if (list.Count > 0) _sentences[k] = list;
            }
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

    /// <summary>Each mora's vowel length and pitch, as reported (rounded as they are).</summary>
    private static double[] Values(VoicevoxMoraQuery query) =>
        query.Phrases.SelectMany(p => p.Moras).SelectMany(m => new[] { m.VowelLength, m.Pitch }).Select(v => Math.Round(v, MoraAlignment.Decimals)).ToArray();

    /// <summary>
    /// The text the morae of <paramref name="query"/> say: the sentence they were read from, else each segment's
    /// (the kana of a segment the user retyped). Of sentences that read the same, the one most of the query's values
    /// were measured from (the user edits a few), else the most recent. A segment left as it was is said as in the
    /// sentence of as many segments with the most of them in place (雨、 and 飴、 read the same), else as last read.
    /// </summary>
    internal string TextOf(VoicevoxMoraQuery query)
    {
        lock (_gate)
        {
            if (Use(_sentences, query.Key, out var sentences))
            {
                var values = Values(query);
                int Matches(Sentence s) => s.Values.Length != values.Length ? -1 : s.Values.Where((v, i) => v == values[i]).Count();
                var best = sentences[^1];
                for (int i = sentences.Count - 2; i >= 0; i--) if (Matches(sentences[i]) > Matches(best)) best = sentences[i];
                sentences.Remove(best);
                sentences.Add(best);
                return best.Text;
            }
            var keys = Enumerable.Range(0, query.Segments.Count).Select(query.SegmentKey).ToArray();
            int InPlace(Sentence s) => s.Segments.Length != keys.Length ? 0 : s.Segments.Where((p, i) => p.Key == keys[i]).Count();
            Sentence? context = null;
            int most = 0;
            // The most recent first of equals.
            for (int i = _sentences.Count - 1; i >= 0; i--)
            {
                var list = _sentences.GetAt(i).Value;
                for (int j = list.Count - 1; j >= 0; j--)
                {
                    int n = InPlace(list[j]);
                    if (n > most) (context, most) = (list[j], n);
                }
            }
            return string.Concat(keys.Select((key, s) =>
                context is not null && context.Segments[s].Key == key ? context.Segments[s].Text
                : Use(_segments, key, out var text) ? text : query.SegmentText(s)));
        }
    }

    /// <summary>
    /// Remember <paramref name="query"/>'s values as said of <paramref name="sentence"/>, its segments as
    /// <paramref name="segments"/> (null: as when that sentence was read so before) (whether anything changed).
    /// </summary>
    private bool Add(VoicevoxMoraQuery query, string sentence, IReadOnlyList<string>? segments)
    {
        var sentences = _sentences.TryGetValue(query.Key, out var kept) ? kept : [];
        var parts = segments is null
            ? sentences.LastOrDefault(s => s.Text == sentence)?.Segments ?? []
            : segments.Count == query.Segments.Count ? segments.Select((text, s) => (query.SegmentKey(s), text)).ToArray() : [];
        var heard = new Sentence(sentence, Values(query), parts);
        bool same = sentences.Count > 0 && sentences[^1].Text == sentence && sentences[^1].Values.SequenceEqual(heard.Values)
            && sentences[^1].Segments.SequenceEqual(heard.Segments);
        sentences.RemoveAll(s => s.Values.SequenceEqual(heard.Values));
        sentences.Add(heard);
        while (sentences.Count > MaxSentencesPerReading) sentences.RemoveAt(0);
        Put(_sentences, query.Key, sentences, MaxSentences);
        return !same;
    }

    /// <summary>
    /// Remember that <paramref name="query"/> was read from <paramref name="sentence"/> (its segments from
    /// <paramref name="segments"/>), its accents as reported for <paramref name="speech"/> (what was said, by which
    /// voice).
    /// </summary>
    internal void Remember(VoicevoxMoraQuery query, string sentence, IReadOnlyList<string> segments, string speech)
    {
        lock (_gate)
        {
            Add(query, sentence, segments);
            for (int s = 0; s < query.Segments.Count && s < segments.Count; s++) Put(_segments, query.SegmentKey(s), segments[s], MaxSegments);
            for (int p = 0; p < query.Phrases.Count; p++) Put(_accents, AccentKey(query, p, speech), query.Phrases[p].Accent, MaxAccents);
        }
        Changed();
    }

    /// <summary>Remember that <paramref name="sentence"/> measures <paramref name="query"/>'s values (as /mora_data reports them).</summary>
    internal void Heard(VoicevoxMoraQuery query, string sentence)
    {
        bool changed;
        lock (_gate) changed = Add(query, sentence, null);
        if (changed) Changed();
    }

    private static string AccentKey(VoicevoxMoraQuery query, int phrase, string speech) => speech + "\u0002" + query.AccentKey(phrase);

    /// <summary>
    /// The accent phrase <paramref name="phrase"/> of <paramref name="query"/> was reported with in
    /// <paramref name="speech"/>; a phrase not seen before (one the editor split off, or retyped) is taken to have the
    /// accent it has now.
    /// </summary>
    internal int AccentOf(VoicevoxMoraQuery query, int phrase, string speech)
    {
        string key = AccentKey(query, phrase, speech);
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
        // One write at a time, in the order of their snapshots: a later save never loses to an earlier one.
        lock (_fileGate)
        {
            string json;
            lock (_gate)
            {
                _saving = false;
                if (!_dirty || FilePath is null) return;
                _dirty = false;
                var o = new JsonObject
                {
                    ["sentences"] = new JsonObject(_sentences.Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)new JsonArray(kv.Value.Select(s => (JsonNode)new JsonObject
                    {
                        ["text"] = s.Text,
                        ["values"] = new JsonArray(s.Values.Select(v => (JsonNode)v).ToArray()),
                        ["segments"] = new JsonArray(s.Segments.Select(p => (JsonNode)new JsonArray(p.Key, p.Text)).ToArray()),
                    }).ToArray())))),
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
                // Still to be written: by the next save.
                lock (_gate) _dirty = true;
                Console.WriteLine($"[voicevox] the readings could not be saved: {ex.Message}");
            }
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
            if (heard[i].Count == 0)
            {
                result.Add(pieces[i].DeepClone());
                continue;
            }
            string? previous = null;
            var moras = new List<JsonObject>();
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
            // A phrase per word of the piece; the last keeps the piece's pause and question.
            var words = WordCuts(texts[i], heard[i]);
            words.Add(moras.Count);
            int start = 0;
            foreach (int end in words)
            {
                bool last = end == moras.Count;
                // A phrase does not begin with ー: its first mora is written by its vowel.
                if ((string?)moras[start]["text"] == "ー") moras[start]["text"] = VoicevoxMoras.Text(null, (string)moras[start]["vowel"]!);
                result.Add(new JsonObject
                {
                    ["moras"] = new JsonArray(moras.GetRange(start, end - start).Select(m => (JsonNode)m).ToArray()),
                    ["accent"] = end - start,
                    ["pause_mora"] = last ? pieces[i]["pause_mora"]?.DeepClone() : null,
                    ["is_interrogative"] = last && (bool?)pieces[i]["is_interrogative"] == true,
                });
                start = end;
            }
        }
        return (result, texts);
    }

    /// <summary>The most text units × morae <see cref="WordCuts"/> lines up (16 bytes each: 64 MB).</summary>
    internal const long MaxWordCells = 4L << 20;

    /// <summary>
    /// Where the words of <paramref name="text"/> begin in <paramref name="heard"/> (mora indices, ascending, none at
    /// either end). A word begins where kanji, katakana or other letters follow hiragana (明日の｜会議は｜午後三時から｜
    /// 始まります); its place among the morae comes from lining the text up with them (dynamic programming): kana
    /// match the morae heard, at a cost where they differ, and a run of other characters takes any number of morae,
    /// at a cost the further it is from about two a character.
    /// </summary>
    internal static List<int> WordCuts(string text, IReadOnlyList<DecodedMora> heard)
    {
        // The text as units: a kana mora (its phonemes; は and へ may be read ワ and エ) or a run of other letters.
        var units = new List<(string? Consonant, string? Vowel, string? Alternative, int Letters, bool WordStart)>();
        var chars = new List<string>();
        var elements = System.Globalization.StringInfo.GetTextElementEnumerator(text);
        while (elements.MoveNext()) chars.Add((string)elements.Current);
        // 0 hiragana, 1 katakana (and ー), 2 other letters and digits, 3 not said (punctuation, spaces, symbols).
        static int Script(string c) => c.Length == 1 && c[0] is >= 'ぁ' and <= 'ゖ' ? 0
            : c.Length == 1 && c[0] is >= 'ァ' and <= 'ヶ' or 'ー' ? 1
            : c.Any(char.IsLetterOrDigit) ? 2 : 3;
        int previousScript = 3;
        for (int i = 0; i < chars.Count;)
        {
            int script = Script(chars[i]), end = i + 1;
            if (script == 3) { i = end; continue; }
            while (end < chars.Count && Script(chars[end]) == script) end++;
            bool start = script != 0 && previousScript == 0;
            if (script == 2) units.Add((null, null, null, end - i, start));
            else if (VoicevoxMoras.Split(string.Concat(chars.GetRange(i, end - i))) is { } split)
            {
                foreach (var m in split)
                {
                    string? alternative = script != 0 ? null : m.Text == "ハ" ? "w" : m.Text == "ヘ" ? "" : null;
                    units.Add((m.Consonant, m.Vowel, alternative, 0, start));
                    start = false;
                }
            }
            previousScript = script;
            i = end;
        }
        int u = units.Count, n = heard.Count;
        var cuts = new List<int>();
        if (u == 0 || n == 0 || !units.Skip(1).Any(x => x.WordStart)) return cuts;
        // A piece too long to line up (thousands of characters without punctuation) is one phrase.
        if ((long)(u + 1) * (n + 1) > MaxWordCells) return cuts;

        const double Missing = 1, Extra = 1, Different = 1, PerMora = 0.25, Silent = 2;
        bool Same((string? Consonant, string? Vowel, string? Alternative, int, bool) unit, DecodedMora m)
        {
            if (!string.Equals(unit.Vowel, m.Vowel, StringComparison.OrdinalIgnoreCase)) return false;
            return unit.Consonant == m.Consonant || unit.Alternative is { } alt && (alt.Length == 0 ? null : alt) == m.Consonant;
        }
        var cost = new double[u + 1, n + 1];
        var back = new (int U, int J)[u + 1, n + 1];
        for (int a = 0; a <= u; a++)
        {
            for (int j = 0; j <= n; j++)
            {
                if (a == 0 && j == 0) continue;
                double best = double.PositiveInfinity;
                (int, int) from = default;
                void Try(int pa, int pj, double step)
                {
                    if (pa < 0 || pj < 0 || double.IsPositiveInfinity(cost[pa, pj])) return;
                    if (cost[pa, pj] + step < best) { best = cost[pa, pj] + step; from = (pa, pj); }
                }
                if (j > 0) Try(a, j - 1, Extra);
                if (a > 0)
                {
                    var unit = units[a - 1];
                    if (unit.Letters == 0)
                    {
                        Try(a - 1, j, Missing);
                        if (j > 0) Try(a - 1, j - 1, Same(unit, heard[j - 1]) ? 0 : Different);
                    }
                    else
                    {
                        double expected = 2.0 * unit.Letters;
                        for (int k = 0; k <= Math.Min(j, 4 * unit.Letters + 2); k++) Try(a - 1, j - k, k == 0 ? Silent : PerMora * Math.Abs(k - expected));
                    }
                }
                cost[a, j] = best;
                back[a, j] = from;
            }
        }
        // Each unit's first mora on the best path.
        var startOf = new int[u];
        for (int a = u, j = n; a > 0 || j > 0;)
        {
            var (pa, pj) = back[a, j];
            if (pa == a - 1) startOf[a - 1] = pj;
            (a, j) = (pa, pj);
        }
        for (int a = 1; a < u; a++)
        {
            int c = startOf[a];
            if (units[a].WordStart && c > 0 && c < n && (cuts.Count == 0 || c > cuts[^1])) cuts.Add(c);
        }
        return cuts;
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
            // The best previous cut before c (the first of equals), kept as c moves on: linear in the morae.
            double earlier = double.NegativeInfinity;
            int earliest = 0;
            for (int c = 0; c <= n; c++)
            {
                double misplaced = Misplaced * Math.Abs(c / (double)n - expected);
                best[i, c] = double.NegativeInfinity;
                // A silence counts once (two cuts at one place leave a piece with no morae).
                if (!double.IsNegativeInfinity(earlier))
                {
                    best[i, c] = earlier + silence[c] - misplaced;
                    from[i, c] = earliest;
                }
                if (best[i - 1, c] - misplaced > best[i, c])
                {
                    best[i, c] = best[i - 1, c] - misplaced;
                    from[i, c] = c;
                }
                if (best[i - 1, c] > earlier)
                {
                    earlier = best[i - 1, c];
                    earliest = c;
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
