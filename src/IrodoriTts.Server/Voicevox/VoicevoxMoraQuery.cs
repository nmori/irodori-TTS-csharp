using System.Text;
using System.Text.Json.Nodes;

namespace IrodoriTts.Server.Voicevox;

/// <summary>A mora of a query as the editor sends it.</summary>
internal sealed record QueryMora(string Text, string? Consonant, string Vowel, double? ConsonantLength, double VowelLength, double Pitch);

/// <summary>An accent phrase of a query: its morae, accent, pause mora (text and length) and question mark.</summary>
internal sealed record QueryPhrase(List<QueryMora> Moras, int Accent, string? PauseText, double PauseLength, bool IsInterrogative);

/// <summary>
/// The accent phrases of a query, as the mora editing reads them (see <see cref="VoicevoxMoraMode"/>). A segment is
/// the phrases up to a pause mora: punctuation, where the editor cannot merge or split phrases across. Its key (the
/// morae's text and the pause's) names what is said in it, so the sentence it was read from can be found again
/// after the editor has merged or split its phrases.
/// </summary>
internal sealed class VoicevoxMoraQuery
{
    /// <summary>Default lengths and pitch of a mora whose values are not measured yet (kana typed by the user).</summary>
    public const double DefaultConsonantLength = 0.06, DefaultVowelLength = 0.1, DefaultPitch = 5.6, DefaultPauseLength = 0.3;

    /// <summary>Smallest change of a length (seconds) or pitch (log F0) taken for an edit.</summary>
    public const double LengthTolerance = 0.0005, PitchTolerance = 0.005;

    public List<QueryPhrase> Phrases { get; }

    /// <summary>Each segment's phrases [First, First + Count).</summary>
    public List<(int First, int Count)> Segments { get; } = new();

    /// <summary>
    /// Whether the query was made with mora editing off (see <see cref="VoicevoxText.ToAccentPhrases"/>): every mora a
    /// character with the placeholder phonemes (a), length and pitch. あ, ア and ー, kana of that vowel, are spelt
    /// with it as far as <see cref="Targets"/> can tell, but their values were never measured: none is an edit.
    /// </summary>
    public bool IsUnmeasured { get; }

    public VoicevoxMoraQuery(List<QueryPhrase> phrases)
    {
        Phrases = phrases;
        int first = 0;
        for (int i = 0; i < phrases.Count; i++)
        {
            if (phrases[i].PauseText is not null || i == phrases.Count - 1)
            {
                Segments.Add((first, i - first + 1));
                first = i + 1;
            }
        }
        var all = phrases.SelectMany(p => p.Moras).ToList();
        IsUnmeasured = all.Count > 0 && all.All(m => m.Consonant is null && m.Vowel == "a" && m.ConsonantLength is null
            && m.VowelLength == VoicevoxText.MoraSeconds && m.Pitch == VoicevoxText.MoraPitch);
    }

    public static VoicevoxMoraQuery Parse(JsonNode? accentPhrases)
    {
        static double Num(JsonNode? n, double fallback) => Number(n) is double d && double.IsFinite(d) ? d : fallback;
        static string? Str(JsonNode? n) => n is JsonValue v && v.TryGetValue<string>(out var s) ? s : null;
        var phrases = new List<QueryPhrase>();
        if (accentPhrases is JsonArray array)
        {
            foreach (var phrase in array.OfType<JsonObject>())
            {
                var moras = new List<QueryMora>();
                if (phrase["moras"] is JsonArray ms)
                {
                    foreach (var m in ms.OfType<JsonObject>())
                    {
                        double? consonantLength = Number(m["consonant_length"]) is double cl && double.IsFinite(cl) ? cl : null;
                        moras.Add(new QueryMora(Str(m["text"]) ?? "", Str(m["consonant"]), Str(m["vowel"]) ?? "a", consonantLength,
                            Num(m["vowel_length"], DefaultVowelLength), Num(m["pitch"], 0)));
                    }
                }
                var pause = phrase["pause_mora"] as JsonObject;
                int accent = (int)Math.Clamp(Num(phrase["accent"], moras.Count), 1, Math.Max(1, moras.Count));
                phrases.Add(new QueryPhrase(moras, accent, pause is null ? null : Str(pause["text"]) ?? "、",
                    pause is null ? 0 : Num(pause["vowel_length"], DefaultPauseLength),
                    phrase["is_interrogative"] is JsonValue q && q.TryGetValue<bool>(out var b) && b));
            }
        }
        return new VoicevoxMoraQuery(phrases);
    }

    /// <summary>A number of a node, read from JSON or put in as any numeric type.</summary>
    private static double? Number(JsonNode? n) => n is not JsonValue v ? null
        : v.TryGetValue<double>(out var d) ? d : v.TryGetValue<int>(out var i) ? i : v.TryGetValue<long>(out var l) ? l
        : v.TryGetValue<float>(out var f) ? f : null;

    /// <summary>The morae of segment <paramref name="segment"/>, in order.</summary>
    public IEnumerable<QueryMora> MorasOf(int segment)
    {
        var (first, count) = Segments[segment];
        return Phrases.Skip(first).Take(count).SelectMany(p => p.Moras);
    }

    /// <summary>The pause after segment <paramref name="segment"/> (its last phrase's), or null.</summary>
    public QueryPhrase? PauseOf(int segment)
    {
        var last = Phrases[Segments[segment].First + Segments[segment].Count - 1];
        return last.PauseText is null ? null : last;
    }

    public string SegmentKey(int segment) => string.Concat(MorasOf(segment).Select(m => m.Text)) + (PauseOf(segment)?.PauseText ?? "");

    /// <summary>What the whole query says (its segments' keys).</summary>
    public string Key => string.Concat(Enumerable.Range(0, Segments.Count).Select(SegmentKey));

    /// <summary>
    /// The key of a phrase's accent: the segment's key and place, where in it the phrase begins (in morae: the same
    /// when the editor merges or splits other phrases) and the phrase's morae. A phrase said twice has two.
    /// </summary>
    public string AccentKey(int phrase)
    {
        int segment = Segments.FindIndex(s => phrase >= s.First && phrase < s.First + s.Count);
        int offset = Phrases.Skip(Segments[segment].First).Take(phrase - Segments[segment].First).Sum(p => p.Moras.Count);
        return string.Join("\u0001", SegmentKey(segment), segment, offset, string.Concat(Phrases[phrase].Moras.Select(m => m.Text)));
    }

    /// <summary>The text a segment says when no sentence it was read from is known: its kana, as the model reads it too.</summary>
    public string SegmentText(int segment) => SegmentKey(segment);

    /// <summary>
    /// What to find in the speech: each segment's morae by their phonemes. A mora whose text is not one mora of kana
    /// spelt with its phonemes (a character of a sentence the recognizer did not read, or a query made with mora
    /// editing off, whose morae are the characters) is any sound, and its values are not edits.
    /// </summary>
    public List<SegmentTarget> Targets()
    {
        var list = new List<SegmentTarget>();
        for (int s = 0; s < Segments.Count; s++)
        {
            var moras = MorasOf(s).Select(m => IsSpelt(m) ? new MoraTarget(m.Consonant, m.Vowel) : new MoraTarget(null, null)).ToList();
            list.Add(new SegmentTarget(moras, PauseOf(s) is not null));
        }
        return list;
    }

    /// <summary>Whether the mora's text is one mora of kana with the mora's phonemes (ー: any vowel; devoicing aside).</summary>
    private static bool IsSpelt(QueryMora m)
    {
        if (!VoicevoxMoras.IsVowel(m.Vowel)) return false;
        if (m.Text == "ー") return m.Consonant is null;
        var split = VoicevoxMoras.Split(m.Text);
        if (split is not [var (_, consonant, vowel)]) return false;
        if (consonant != m.Consonant) return false;
        return vowel.Equals(m.Vowel, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// The edits of the query against <paramref name="baseline"/> (what the speech its values were taken from
    /// measures), placed on the speech at <paramref name="spans"/>; none in a query made with mora editing off
    /// (<see cref="IsUnmeasured"/>).
    /// </summary>
    public MoraEdits Edits((MoraMeasure[][] Moras, double[] Pauses) baseline, SegmentSpan[] spans)
    {
        int n = Segments.Count;
        var consonant = new double[n][];
        var vowel = new double[n][];
        var pitch = new double[n][];
        var pauses = new double?[n];
        static double Ratio(double? q, double? b) =>
            q is double qv && b is double bv && bv > 0 && Math.Abs(qv - bv) >= LengthTolerance ? Math.Max(0, qv) / bv : 1;
        var targets = Targets();
        for (int s = 0; s < n; s++)
        {
            var moras = MorasOf(s).ToList();
            consonant[s] = new double[moras.Count];
            vowel[s] = new double[moras.Count];
            pitch[s] = new double[moras.Count];
            for (int m = 0; m < moras.Count; m++)
            {
                consonant[s][m] = vowel[s][m] = 1;
                if (IsUnmeasured || targets[s].Moras[m].IsOpaque) continue;
                var q = moras[m];
                var b = baseline.Moras[s][m];
                consonant[s][m] = Ratio(q.ConsonantLength, b.ConsonantLength);
                vowel[s][m] = Ratio(q.VowelLength, b.VowelLength);
                pitch[s][m] = q.Pitch > 0 && b.Pitch > 0 && Math.Abs(q.Pitch - b.Pitch) >= PitchTolerance ? q.Pitch - b.Pitch : 0;
            }
            // The pause of a segment of characters only (a query made with mora editing off) is not measured either.
            if (PauseOf(s) is { } p && !IsUnmeasured && targets[s].Moras.Any(t => !t.IsOpaque) && Math.Abs(p.PauseLength - baseline.Pauses[s]) >= LengthTolerance)
                pauses[s] = Math.Max(0, p.PauseLength);
        }
        var questions = new List<int>();
        for (int s = 0; s < n; s++)
        {
            var (first, count) = Segments[s];
            int at = 0;
            for (int i = first; i < first + count; i++)
            {
                at += Phrases[i].Moras.Count;
                if (Phrases[i].IsInterrogative && at > 0) questions.Add(spans[s].Moras[at - 1].End);
            }
        }
        return new MoraEdits
        {
            Spans = spans,
            ConsonantRatio = consonant,
            VowelRatio = vowel,
            PitchDelta = pitch,
            PauseSeconds = pauses,
            QuestionEnds = questions,
        };
    }

    /// <summary>
    /// <paramref name="accentPhrases"/> with the measured lengths (<paramref name="lengths"/>) and pitch
    /// (<paramref name="pitch"/>) written in; a phrase whose accent is not <paramref name="accents"/>' (the one the
    /// speech was reported with) gets its pitch moved to its accent (see <see cref="AccentPitches"/>).
    /// </summary>
    public JsonArray WithValues(JsonArray accentPhrases, (MoraMeasure[][] Moras, double[] Pauses) measured, bool lengths, bool pitch,
        Func<int, int?>? accents = null)
    {
        var result = (JsonArray)accentPhrases.DeepClone();
        var phrases = result.OfType<JsonObject>().ToList();
        for (int s = 0; s < Segments.Count; s++)
        {
            var (first, count) = Segments[s];
            int m = 0;
            for (int i = first; i < first + count; i++)
            {
                var moras = (phrases[i]["moras"] as JsonArray)?.OfType<JsonObject>().ToList() ?? [];
                var values = measured.Moras[s].Skip(m).Take(moras.Count).ToArray();
                m += moras.Count;
                double[] pitches = values.Select(v => v.Pitch).ToArray();
                if (pitch && accents?.Invoke(i) is int reported && reported != Phrases[i].Accent) pitches = AccentPitches(pitches, reported, Phrases[i].Accent);
                for (int k = 0; k < moras.Count; k++)
                {
                    if (lengths)
                    {
                        moras[k]["consonant_length"] = moras[k]["consonant"] is null ? null : values[k].ConsonantLength ?? DefaultConsonantLength;
                        moras[k]["vowel_length"] = values[k].VowelLength;
                    }
                    if (pitch) moras[k]["pitch"] = pitches[k];
                }
                if (lengths && phrases[i]["pause_mora"] is JsonObject pause && i == first + count - 1) pause["vowel_length"] = measured.Pauses[s];
            }
        }
        return result;
    }

    /// <summary>
    /// Where the pitch falls in a phrase (1-based: the mora after which it falls; the phrase's length when it does not
    /// fall), from its morae's pitch: the largest fall between voiced morae, if it is a clear one.
    /// </summary>
    public static int EstimateAccent(IReadOnlyList<double> pitches)
    {
        int n = pitches.Count;
        if (n < 2) return Math.Max(1, n);
        var filled = Filled(pitches);
        if (filled is null) return n;
        int accent = n;
        double best = 0.08;
        for (int i = 0; i + 1 < n; i++)
        {
            double drop = filled[i] - filled[i + 1];
            if (drop > best)
            {
                best = drop;
                accent = i + 1;
            }
        }
        return accent;
    }

    /// <summary>Unvoiced morae given the pitch of their voiced neighbours (null: fewer than two voiced).</summary>
    private static double[]? Filled(IReadOnlyList<double> pitches)
    {
        var voiced = Enumerable.Range(0, pitches.Count).Where(i => pitches[i] > 0).ToList();
        if (voiced.Count < 2) return null;
        var filled = new double[pitches.Count];
        for (int i = 0; i < filled.Length; i++)
        {
            int before = voiced.LastOrDefault(v => v <= i, -1), after = voiced.FirstOrDefault(v => v >= i, -1);
            filled[i] = before < 0 ? pitches[after] : after < 0 ? pitches[before]
                : before == after ? pitches[i] : pitches[before] + (pitches[after] - pitches[before]) * (i - before) / (after - before);
        }
        return filled;
    }

    /// <summary>
    /// The pitch of a phrase said with its accent at <paramref name="from"/> (<paramref name="pitches"/>, as measured)
    /// moved to its accent at <paramref name="to"/>: only the morae whose height differs between the two (Tokyo
    /// Japanese: the first mora low unless it is the accented one, high up to the accented mora, low after it) go up or
    /// down, by the step between the phrase's high and low morae (0.1 to 0.25; 0.2 when it cannot be told). The rest
    /// of the contour is the speech's own, and moving back gives the measured pitch again. Unvoiced morae stay unvoiced.
    /// </summary>
    public static double[] AccentPitches(IReadOnlyList<double> pitches, int from, int to)
    {
        int n = pitches.Count;
        var result = pitches.ToArray();
        if (from == to || n == 0) return result;
        bool High(int accent, int i) => accent <= 1 ? i == 0 : i >= 1 && i < accent;
        var high = Enumerable.Range(0, n).Where(i => pitches[i] > 0 && High(from, i)).Select(i => pitches[i]).ToList();
        var low = Enumerable.Range(0, n).Where(i => pitches[i] > 0 && !High(from, i)).Select(i => pitches[i]).ToList();
        double step = high.Count > 0 && low.Count > 0 ? Math.Clamp(high.Average() - low.Average(), 0.1, 0.25) : 0.2;
        for (int i = 0; i < n; i++)
        {
            if (pitches[i] <= 0) continue;
            int change = (High(to, i) ? 1 : 0) - (High(from, i) ? 1 : 0);
            result[i] = Math.Round(pitches[i] + change * step, MoraAlignment.Decimals);
        }
        return result;
    }

    /// <summary>VOICEVOX's AquesTalk-like kana of accent phrases (the AudioQuery's kana): ' after the accent, / or 、 between phrases.</summary>
    public static string Kana(JsonArray accentPhrases)
    {
        var sb = new StringBuilder();
        var phrases = Parse(accentPhrases).Phrases;
        for (int i = 0; i < phrases.Count; i++)
        {
            var p = phrases[i];
            for (int k = 0; k < p.Moras.Count; k++)
            {
                var m = p.Moras[k];
                if (m.Vowel is "A" or "I" or "U" or "E" or "O") sb.Append('_');
                sb.Append(m.Text);
                if (k + 1 == p.Accent) sb.Append('\'');
            }
            if (p.IsInterrogative) sb.Append('？');
            if (i + 1 < phrases.Count) sb.Append(p.PauseText is not null ? "、" : "/");
        }
        return sb.ToString();
    }

    /// <summary>
    /// Accent phrases from VOICEVOX's AquesTalk-like kana (POST /accent_phrases?is_kana=true): phrases split by / and
    /// 、 (a pause), ' after the accented mora, _ before a devoiced one, ？ at the end of a question. The morae get
    /// default lengths and pitch (the editor asks /mora_data for the sentence's next). Null when it is not such kana.
    /// </summary>
    public static JsonArray? FromKana(string kana)
    {
        kana = VoicevoxMoras.ToKatakana(kana.Trim());
        var phrases = new JsonArray();
        var moras = new List<(string Text, string? Consonant, string Vowel)>();
        int? accent = null;
        bool devoice = false, question = false;

        bool Close(bool pause)
        {
            if (moras.Count == 0 || devoice) return false;
            phrases.Add(new JsonObject
            {
                ["moras"] = new JsonArray(moras.Select(m => (JsonNode)new JsonObject
                {
                    ["text"] = m.Text,
                    ["consonant"] = m.Consonant,
                    ["consonant_length"] = m.Consonant is null ? null : DefaultConsonantLength,
                    ["vowel"] = m.Vowel,
                    ["vowel_length"] = DefaultVowelLength,
                    ["pitch"] = m.Vowel is "A" or "I" or "U" or "E" or "O" or "cl" ? 0.0 : DefaultPitch,
                }).ToArray()),
                ["accent"] = Math.Clamp(accent ?? moras.Count, 1, moras.Count),
                ["pause_mora"] = pause ? new JsonObject
                {
                    ["text"] = "、",
                    ["consonant"] = null,
                    ["consonant_length"] = null,
                    ["vowel"] = "pau",
                    ["vowel_length"] = DefaultPauseLength,
                    ["pitch"] = 0.0,
                } : null,
                ["is_interrogative"] = question,
            });
            moras.Clear();
            accent = null;
            question = false;
            return true;
        }

        for (int i = 0; i < kana.Length;)
        {
            char ch = kana[i];
            if (ch is '/' or '、' or ',')
            {
                if (!Close(ch != '/')) return null;
                i++;
            }
            else if (ch == '\'')
            {
                if (moras.Count == 0 || accent is not null) return null;
                accent = moras.Count;
                i++;
            }
            else if (ch is '？' or '?')
            {
                if (moras.Count == 0) return null;
                question = true;
                i++;
            }
            else if (ch == '_')
            {
                devoice = true;
                i++;
            }
            else
            {
                if (question) return null;   // ？ ends a phrase
                int read = VoicevoxMoras.Read(kana, i, moras.Count > 0 ? moras[^1].Vowel : null, out var mora);
                if (read == 0) return null;
                if (devoice && mora.Vowel is "a" or "i" or "u" or "e" or "o") mora = mora with { Vowel = mora.Vowel.ToUpperInvariant() };
                devoice = false;
                moras.Add(mora);
                i += read;
            }
        }
        if (moras.Count > 0 && !Close(false)) return null;
        return phrases.Count > 0 && !devoice ? phrases : null;
    }
}
