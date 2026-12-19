using System.Text.Json.Nodes;
using IrodoriTts.Audio;

namespace IrodoriTts.Server.Voicevox;

/// <summary>A note of a VOICEVOX score: its id (echoed as given), MIDI key (null: a rest), length in frames and lyric (one mora; "" for a rest).</summary>
internal sealed record SongNote(JsonNode? Id, int? Key, int Frames, string Lyric)
{
    public bool IsRest => Key is null;
}

/// <summary>A phoneme of a FrameAudioQuery: its name, its length in frames and its note's index in the score.</summary>
internal readonly record struct SongPhoneme(string Phoneme, int Frames, int Note);

/// <summary>A sung mora: its consonant's (-1: none) and vowel's phoneme index, whether it is said long, and whether it starts a run.</summary>
internal readonly record struct SongMora(int Consonant, int Vowel, bool Long, bool First);

/// <summary>The lyrics as said: the text, its runs of morae to find in the speech, and the sung morae.</summary>
internal sealed record SongLyrics(string Text, List<SegmentTarget> Segments, List<SongMora> Moras);

/// <summary>
/// Singing for the VOICEVOX editor's song mode (setting song; manifest: sing). The model cannot sing: the lyrics are
/// said (a phrase's morae as kana, a rest as a pause), the morae found in the speech (forced alignment, as for mora
/// editing), and the speech fitted to the notes:
/// <list type="bullet">
/// <item>/sing_frame_audio_query: the phonemes laid out as VOICEVOX does (a consonant before its note, its vowel from
///   the note's start to the next consonant), each consonant as long as it was said; the pitch the notes' (eased from
///   one to the next, with vibrato on long ones); the volume 1 (as said) where the lyrics are, 0 in rests;</item>
/// <item>/frame_synthesis: each consonant and vowel of the speech stretched to its frames (a vowel's start and end
///   kept at their pace, its middle held), the pitch moved to the query's (TD-PSOLA) and the volume applied.</item>
/// </list>
/// </summary>
internal static class VoicevoxSong
{
    /// <summary>Frames per second (VOICEVOX's: 24000 Hz ÷ 256; the manifest's frame_rate).</summary>
    public const double FrameRate = 93.75;

    /// <summary>Most frames in a score (about 5 minutes).</summary>
    public const int MaxFrames = 30000;

    /// <summary>The phonemes VOICEVOX knows.</summary>
    public static readonly HashSet<string> PhonemeNames =
    [
        "pau", "A", "E", "I", "N", "O", "U", "a", "b", "by", "ch", "cl", "d", "dy", "e", "f", "g", "gw", "gy", "h", "hy",
        "i", "j", "k", "kw", "ky", "m", "my", "n", "ny", "o", "p", "py", "r", "ry", "s", "sh", "t", "ts", "ty", "u", "v",
        "w", "y", "z",
    ];

    /// <summary>Consonants said without voice: no pitch over them.</summary>
    private static readonly HashSet<string> Unvoiced = ["k", "ky", "kw", "s", "sh", "t", "ts", "ty", "ch", "p", "py", "h", "hy", "f", "cl", "pau"];

    /// <summary>The notes of a score (<c>{"notes": [...]}</c>). <see cref="ArgumentException"/> when it is not one.</summary>
    public static List<SongNote> ParseScore(JsonNode? score)
    {
        if (score is not JsonObject s || s["notes"] is not JsonArray notes) throw new ArgumentException("楽譜（notes）を送ってください。");
        var result = new List<SongNote>();
        long total = 0;
        foreach (var n in notes)
        {
            if (n is not JsonObject o) throw new ArgumentException("notes の要素は音符のオブジェクトにしてください。");
            int? key = o["key"] is JsonValue kv && kv.TryGetValue<int>(out var k) ? k : o["key"] is null ? null : throw new ArgumentException("key は整数か null にしてください。");
            if (key is < 0 or > 127) throw new ArgumentException("key は 0〜127 にしてください。");
            if (o["frame_length"] is not JsonValue fv || !fv.TryGetValue<int>(out int frames) || frames < 0) throw new ArgumentException("frame_length は 0 以上の整数にしてください。");
            string lyric = o["lyric"] is JsonValue lv && lv.TryGetValue<string>(out var l) ? l : throw new ArgumentException("lyric を文字列で指定してください。");
            if (lyric.Length == 0 && key is not null) throw new ArgumentException("lyricが空文字列の場合、keyはnullである必要があります。");
            if (lyric.Length > 0 && key is null) throw new ArgumentException("keyがnullの場合、lyricは空文字列である必要があります。");
            total += frames;
            if (total > MaxFrames) throw new ArgumentException($"楽譜が長すぎます（{MaxFrames} フレームまで）。");
            result.Add(new SongNote(o["id"]?.DeepClone(), key, frames, lyric));
        }
        if (result.Count == 0 || !result[0].IsRest) throw new ArgumentException("楽譜は休符から始めてください。");
        return result;
    }

    /// <summary>Each note's mora (null for a rest). <see cref="ArgumentException"/> for a lyric that is not one mora of kana.</summary>
    public static List<(string? Consonant, string Vowel)?> Moras(IReadOnlyList<SongNote> notes)
    {
        var moras = new List<(string? Consonant, string Vowel)?>();
        string? previous = null;
        foreach (var note in notes)
        {
            if (note.IsRest)
            {
                moras.Add(null);
                previous = null;
                continue;
            }
            string kana = VoicevoxMoras.ToKatakana(note.Lyric.Trim());
            if (VoicevoxMoras.Read(kana, 0, previous, out var mora) != kana.Length || kana.Length == 0 || mora.Vowel is "A" or "I" or "U" or "E" or "O")
                throw new ArgumentException($"lyricが不正です: {note.Lyric}");
            moras.Add((mora.Consonant, mora.Vowel));
            previous = mora.Vowel;
        }
        return moras;
    }

    /// <summary>The phonemes of the notes in order, each with its note (what a query of them must have).</summary>
    public static List<(string Phoneme, int Note)> Sequence(IReadOnlyList<SongNote> notes)
    {
        var moras = Moras(notes);
        var list = new List<(string, int)>();
        for (int i = 0; i < notes.Count; i++)
        {
            if (moras[i] is not { } m)
            {
                list.Add(("pau", i));
                continue;
            }
            if (m.Consonant is not null) list.Add((m.Consonant, i));
            list.Add((m.Vowel, i));
        }
        return list;
    }

    /// <summary>
    /// The phonemes laid out as VOICEVOX does: a note's consonant (<paramref name="consonantFrames"/> long, at least 1)
    /// at the end of the note before it, taking at most half of it (all of a rest); the vowel (or a rest's pause) from
    /// the note's start to there.
    /// </summary>
    public static List<SongPhoneme> Phonemes(IReadOnlyList<SongNote> notes, IReadOnlyList<int> consonantFrames)
    {
        var moras = Moras(notes);
        var next = new int[notes.Count];
        for (int i = 1; i < notes.Count; i++)
        {
            if (moras[i] is not { Consonant: not null }) continue;
            int before = notes[i - 1].Frames;
            next[i] = Math.Clamp(consonantFrames[i], 1, Math.Max(1, notes[i - 1].IsRest ? before : before / 2));
            if (next[i] > before) next[i] = before;   // a note of 0 frames before: nowhere to put it
        }
        var list = new List<SongPhoneme>();
        for (int i = 0; i < notes.Count; i++)
        {
            int tail = i + 1 < notes.Count ? next[i + 1] : 0;
            list.Add(new SongPhoneme(moras[i]?.Vowel ?? "pau", notes[i].Frames - tail, i));
            if (i + 1 < notes.Count && moras[i + 1] is { Consonant: { } c }) list.Add(new SongPhoneme(c, tail, i + 1));
        }
        return list;
    }

    /// <summary>
    /// The phonemes of a query (<c>[{"phoneme", "frame_length", "note_id"}]</c>) matched to the notes' phonemes, in
    /// order. <see cref="ArgumentException"/> when they are not the same.
    /// </summary>
    public static List<SongPhoneme> PhonemesOf(JsonNode? phonemes, IReadOnlyList<SongNote> notes)
    {
        var parsed = ParsePhonemes(phonemes);
        var sequence = Sequence(notes);
        if (parsed.Count != sequence.Count || parsed.Where((p, i) => p.Phoneme != sequence[i].Phoneme).Any())
            throw new ArgumentException("Scoreから抽出した音素列とFrameAudioQueryから抽出した音素列が一致しません。");
        return parsed.Select((p, i) => p with { Note = sequence[i].Note }).ToList();
    }

    /// <summary>The phonemes of a query, their notes unknown (-1).</summary>
    public static List<SongPhoneme> ParsePhonemes(JsonNode? phonemes)
    {
        if (phonemes is not JsonArray array) throw new ArgumentException("phonemes を送ってください。");
        var list = new List<SongPhoneme>();
        long total = 0;
        foreach (var node in array)
        {
            if (node is not JsonObject p) throw new ArgumentException("phonemes の要素は音素のオブジェクトにしてください。");
            string name = p["phoneme"] is JsonValue nv && nv.TryGetValue<string>(out var s) ? s : "";
            if (!PhonemeNames.Contains(name)) throw new ArgumentException($"phoneme {name} is not valid");
            if (p["frame_length"] is not JsonValue fv || !fv.TryGetValue<int>(out int frames) || frames < 0) throw new ArgumentException("frame_length は 0 以上の整数にしてください。");
            total += frames;
            if (total > MaxFrames) throw new ArgumentException($"音声が長すぎます（{MaxFrames} フレームまで）。");
            list.Add(new SongPhoneme(name, frames, -1));
        }
        return list;
    }

    /// <summary>
    /// The pitch (Hz per frame, 0 where nothing is voiced): each voiced phoneme at its note's key, eased from note to
    /// note over about 80 ms, with vibrato (5.5 Hz, ±0.3 semitone, coming in after 0.25 s) on vowels of 0.45 s and more.
    /// </summary>
    public static double[] F0(IReadOnlyList<SongNote> notes, IReadOnlyList<SongPhoneme> phonemes)
    {
        int total = phonemes.Sum(p => p.Frames);
        var log = new double[total];
        var voiced = new bool[total];
        var vibrato = new double[total];
        int at = 0;
        foreach (var p in phonemes)
        {
            bool isVoiced = !Unvoiced.Contains(p.Phoneme) && notes[p.Note].Key is not null;
            double value = isVoiced ? Math.Log(440 * Math.Pow(2, (notes[p.Note].Key!.Value - 69) / 12.0)) : 0;
            bool isVowel = VoicevoxMoras.IsVowel(p.Phoneme);
            for (int f = 0; f < p.Frames; f++)
            {
                log[at + f] = value;
                voiced[at + f] = isVoiced;
                double t = f / FrameRate;
                if (isVoiced && isVowel && p.Frames / FrameRate >= 0.45 && t >= 0.25)
                {
                    double depth = 0.3 / 12 * Math.Log(2) * Math.Min(1, (t - 0.25) / 0.2);
                    vibrato[at + f] = depth * Math.Sin(2 * Math.PI * 5.5 * (t - 0.25));
                }
            }
            at += p.Frames;
        }
        const int half = 4;   // ±4 frames: about 85 ms
        var f0 = new double[total];
        for (int i = 0; i < total; i++)
        {
            if (!voiced[i]) continue;
            double sum = 0;
            int n = 0;
            for (int k = Math.Max(0, i - half); k <= Math.Min(total - 1, i + half); k++)
            {
                if (!voiced[k]) continue;
                sum += log[k];
                n++;
            }
            f0[i] = Math.Round(Math.Exp(sum / n + vibrato[i]), 4);
        }
        return f0;
    }

    /// <summary>The volume (per frame): 1 (the speech as said) where the lyrics are, 0 in rests.</summary>
    public static double[] Volume(IReadOnlyList<SongPhoneme> phonemes) =>
        phonemes.SelectMany(p => Enumerable.Repeat(p.Phoneme == "pau" ? 0.0 : 1.0, p.Frames)).ToArray();

    /// <summary>
    /// The lyrics are said with every vowel long (アーサーノー…): the vowels come out about twice as long, steadier and
    /// voiced (a plain reading devoices some, as in ヒカリ), so there is more of them to hold. Sung so, the lyrics were
    /// heard better (ASR character errors 0.53 against 0.57, 3 voices × 4 phrases) and the notes' pitch was met better
    /// (within ±31 cents, against misses of up to a semitone where a plain vowel was too short or devoiced).
    /// </summary>
    private const bool Lengthen = true;

    /// <summary>Longest consonant at the start of a run (the model's lead-in silence is not part of it).</summary>
    private const double MaxLeadConsonantSeconds = 0.15;

    /// <summary>
    /// What the model says for the phonemes: each run of morae between rests as kana, the runs joined by 、. Also the
    /// runs as morae to find, and for each mora the indices of its consonant (-1: none) and vowel phoneme.
    /// </summary>
    public static SongLyrics Lyrics(IReadOnlyList<SongPhoneme> phonemes)
    {
        var segments = new List<SegmentTarget>();
        var moras = new List<SongMora>();
        var texts = new List<string>();
        var current = new List<MoraTarget>();
        var text = new System.Text.StringBuilder();
        string? previous = null;
        int consonant = -1;
        void Close()
        {
            if (current.Count == 0) return;
            segments.Add(new SegmentTarget(current.ToList(), true));
            texts.Add(text.ToString());
            current.Clear();
            text.Clear();
            previous = null;
        }
        for (int i = 0; i < phonemes.Count; i++)
        {
            string name = phonemes[i].Phoneme;
            if (name == "pau")
            {
                Close();
                consonant = -1;
            }
            else if (VoicevoxMoras.IsVowel(name))
            {
                string? c = consonant >= 0 ? phonemes[consonant].Phoneme : null;
                bool first = current.Count == 0;
                current.Add(new MoraTarget(c, name));
                text.Append(VoicevoxMoras.Text(c, name, previous));
                bool lengthen = Lengthen && name is not ("N" or "cl");
                if (lengthen)
                {
                    current.Add(new MoraTarget(null, name));
                    text.Append('ー');
                }
                moras.Add(new SongMora(consonant, i, lengthen, first));
                previous = name;
                consonant = -1;
            }
            else consonant = i;
        }
        Close();
        if (segments.Count > 0) segments[^1] = segments[^1] with { PauseAfter = false };
        return new SongLyrics(string.Join("、", texts), segments, moras);
    }

    /// <summary>
    /// Where each mora of <paramref name="lyrics"/> is in the speech (its long vowel included), from the spans of its
    /// segments; a run's first consonant is at most <see cref="MaxLeadConsonantSeconds"/> long.
    /// </summary>
    public static List<MoraSpan> Spans(IReadOnlyList<SegmentSpan> spans, SongLyrics lyrics, int rate)
    {
        var flat = spans.SelectMany(s => s.Moras).ToList();
        var result = new List<MoraSpan>();
        int t = 0;
        foreach (var mora in lyrics.Moras)
        {
            if (t >= flat.Count) break;
            var span = flat[t];
            if (mora.Long && t + 1 < flat.Count) span = span with { End = flat[t + 1].End };
            t += mora.Long ? 2 : 1;
            int cap = (int)(MaxLeadConsonantSeconds * rate);
            if (mora.First && span.VowelStart - span.Start > cap) span = span with { Start = span.VowelStart - cap };
            result.Add(span);
        }
        return result;
    }

    /// <summary>
    /// The speech fitted to the query: each phoneme's stretch of <paramref name="speech"/> (from
    /// <paramref name="spans"/>, the morae of <see cref="Lyrics"/>) made as long as its frames and the pitch moved to
    /// <paramref name="f0"/> where both are voiced, in one TD-PSOLA pass over the speech's pitch marks
    /// (<paramref name="speechF0"/>), then <paramref name="volume"/> applied. Exactly the frames' length.
    /// </summary>
    public static float[] Render(float[] speech, int rate, F0Track speechF0, IReadOnlyList<MoraSpan> spans, IReadOnlyList<SongPhoneme> phonemes,
        IReadOnlyList<SongMora> moras, double[] f0, double[] volume)
    {
        double perFrame = rate / FrameRate;
        var startFrame = new int[phonemes.Count + 1];
        for (int i = 0; i < phonemes.Count; i++) startFrame[i + 1] = startFrame[i] + phonemes[i].Frames;
        int Sample(int frame) => (int)Math.Round(frame * perFrame);
        int Length(int first, int last) => Sample(startFrame[last + 1]) - Sample(startFrame[first]);   // phonemes first..last
        int outLength = Sample(startFrame[^1]);

        // The source of each phoneme, in order: the morae's consonants and vowels, and the gaps around them for the rests.
        var flat = spans;
        var pieces = new List<StretchPiece>();
        int source = 0, phoneme = 0;
        void Gap(int until, int sourceEnd)
        {
            // The phonemes before `until` not yet placed (the rests): the speech up to sourceEnd.
            int length = until > phoneme ? Length(phoneme, until - 1) : 0;
            if (sourceEnd > source || length > 0) pieces.Add(new StretchPiece(source, Math.Max(source, sourceEnd), length));
            source = Math.Max(source, sourceEnd);
            phoneme = Math.Max(phoneme, until);
        }
        for (int m = 0; m < moras.Count && m < flat.Count; m++)
        {
            var (c, v) = (moras[m].Consonant, moras[m].Vowel);
            var span = flat[m];
            int first = c >= 0 ? c : v;
            Gap(first, span.Start);
            if (c >= 0)
            {
                pieces.Add(new StretchPiece(source, Math.Max(source, span.VowelStart), Length(c, c)));
                source = Math.Max(source, span.VowelStart);
            }
            else if (span.VowelStart > source)
            {
                pieces.Add(new StretchPiece(source, span.VowelStart, 0));   // a consonant the query does not have
                source = span.VowelStart;
            }
            int end = Math.Max(source, span.End);
            pieces.AddRange(Vowel(source, end, Length(v, v), rate));
            source = end;
            phoneme = v + 1;
        }
        Gap(phonemes.Count, speech.Length);

        // A stretch said in no time (a phoneme set to 0 frames, or a consonant the query does not have) is taken out
        // of the speech first: PSOLA's pulses reach a period past where they are read, so a stretch only skipped in
        // the time map would still be heard at its edges.
        var track = Voiced(speechF0, spans, moras, phonemes);
        if (pieces.Any(p => p.Length == 0 && p.End > p.Start))
        {
            var kept = pieces.Where(p => p.Length > 0).ToList();
            (speech, pieces) = TimeStretch.WithoutCuts(speech, rate, pieces);
            track = Cut(track, speech.Length, kept, pieces);
        }

        // Time and pitch in one pass (TD-PSOLA on the speech's own pitch marks): the output's sample t comes from the
        // speech where the pieces put it, at the query's pitch where both are voiced.
        var outStart = new long[pieces.Count + 1];
        for (int i = 0; i < pieces.Count; i++) outStart[i + 1] = outStart[i] + pieces[i].Length;
        int piece = 0;
        double SourceAt(double t)
        {
            while (piece + 1 < pieces.Count && t >= outStart[piece + 1]) piece++;
            if (pieces.Count == 0) return 0;
            var p = pieces[piece];
            return p.Length == 0 ? p.End : p.Start + (t - outStart[piece]) * (p.End - p.Start) / p.Length;
        }
        double TargetAt(double t)
        {
            int frame = (int)(t / perFrame);
            return frame >= 0 && frame < f0.Length ? f0[frame] : 0;
        }
        var sung = Prosody.Resynthesize(speech, track, outLength, SourceAt, TargetAt);

        // Volume, from frame to frame in a straight line.
        for (int i = 0; i < sung.Length; i++)
        {
            double frame = i / perFrame - 0.5;
            int a = (int)Math.Floor(frame);
            double w = frame - a;
            double va = volume.Length == 0 ? 0 : volume[Math.Clamp(a, 0, volume.Length - 1)];
            double vb = volume.Length == 0 ? 0 : volume[Math.Clamp(a + 1, 0, volume.Length - 1)];
            sung[i] = (float)(sung[i] * (va + (vb - va) * w));
        }
        return sung;
    }

    /// <summary>
    /// <paramref name="f0"/> on the speech with its cuts taken out (<paramref name="length"/> samples): the pieces
    /// <paramref name="before"/> are now at <paramref name="after"/>.
    /// </summary>
    private static F0Track Cut(F0Track f0, int length, IReadOnlyList<StretchPiece> before, IReadOnlyList<StretchPiece> after)
    {
        var hz = new double[length / f0.Hop + 1];
        int i = 0;
        for (int f = 0; f < hz.Length; f++)
        {
            int at = f * f0.Hop;
            while (i + 1 < after.Count && at >= after[i].End) i++;
            if (after.Count == 0) break;
            var (b, a) = (before[i], after[i]);
            double old = a.End > a.Start ? b.Start + (at - a.Start) * (double)(b.End - b.Start) / (a.End - a.Start) : b.Start;
            hz[f] = f0.Hz[Math.Clamp((int)Math.Round(old / f0.Hop), 0, f0.Hz.Length - 1)];
        }
        return f0 with { Hz = hz };
    }

    /// <summary>
    /// The speech's F0 with its vowels voiced throughout: a frame the tracker missed inside a vowel gets the pitch
    /// around it, and a vowel said without voice (devoiced) the phrase's (so that it is sung in periods, not noise).
    /// </summary>
    private static F0Track Voiced(F0Track f0, IReadOnlyList<MoraSpan> spans, IReadOnlyList<SongMora> moras, IReadOnlyList<SongPhoneme> phonemes)
    {
        var hz = (double[])f0.Hz.Clone();
        var voiced = hz.Where(h => h > 0).ToList();
        double typical = voiced.Count > 0 ? voiced.OrderBy(h => h).ElementAt(voiced.Count / 2) : 0;
        if (typical <= 0) return f0;
        for (int m = 0; m < spans.Count && m < moras.Count; m++)
        {
            if (phonemes[moras[m].Vowel].Phoneme == "cl") continue;
            int a = Math.Max(0, (int)Math.Ceiling(spans[m].VowelStart / (double)f0.Hop)), b = Math.Min(hz.Length, spans[m].End / f0.Hop + 1);
            for (int f = a; f < b; f++)
            {
                if (hz[f] > 0) continue;
                int before = f - 1, after = f + 1;
                while (before >= a && hz[before] <= 0) before--;
                while (after < b && hz[after] <= 0) after++;
                hz[f] = before >= a && after < b ? (hz[before] + hz[after]) / 2 : before >= a ? hz[before] : after < b ? hz[after] : typical;
            }
        }
        return f0 with { Hz = hz };
    }

    /// <summary>
    /// A vowel [start, end) said in <paramref name="length"/> samples: shorter, all of it faster; longer, its first
    /// and last parts (up to 60 and 50 ms) at their pace and the middle held for the rest.
    /// </summary>
    private static IEnumerable<StretchPiece> Vowel(int start, int end, int length, int rate)
    {
        int l = end - start;
        if (length <= l || l < 0.03 * rate) return [new StretchPiece(start, end, length)];
        int head = (int)Math.Min(0.3 * l, 0.06 * rate), tail = (int)Math.Min(0.25 * l, 0.05 * rate);
        return
        [
            new StretchPiece(start, start + head, head),
            new StretchPiece(start + head, end - tail, length - head - tail),
            new StretchPiece(end - tail, end, tail),
        ];
    }
}
