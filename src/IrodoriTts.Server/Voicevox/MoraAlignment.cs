using IrodoriTts.Audio;

namespace IrodoriTts.Server.Voicevox;

/// <summary>A mora to find in speech: its phonemes, or none (<see cref="Vowel"/> null: not kana, any sound).</summary>
internal readonly record struct MoraTarget(string? Consonant, string? Vowel)
{
    public bool IsOpaque => Vowel is null;
}

/// <summary>Morae said without a break, and whether a pause (punctuation) follows them.</summary>
internal sealed record SegmentTarget(IReadOnlyList<MoraTarget> Moras, bool PauseAfter);

/// <summary>Where a mora is in the speech, in samples: its consonant [Start, VowelStart), its vowel [VowelStart, End).</summary>
internal readonly record struct MoraSpan(int Start, int VowelStart, int End);

/// <summary>The morae of a segment in the speech, and the silence after it (empty where none was heard).</summary>
internal sealed record SegmentSpan(MoraSpan[] Moras, (int Start, int End) Pause);

/// <summary>A phoneme read by greedy CTC decoding, over frames [First, Last].</summary>
internal readonly record struct DecodedPhoneme(string Token, int First, int Last);

/// <summary>A mora as read from the speech (greedy decoding): from the frame its first phoneme starts to its vowel's last.</summary>
internal readonly record struct DecodedMora(string? Consonant, string Vowel, int Frame, int LastFrame);

/// <summary>What a mora measures in speech: VOICEVOX's lengths (seconds) and pitch (log Hz; 0 = unvoiced).</summary>
internal readonly record struct MoraMeasure(double? ConsonantLength, double VowelLength, double Pitch);

/// <summary>
/// Finding morae in speech from a phoneme recognizer's CTC output: what was said (greedy decoding) and where given
/// morae are (forced alignment, Viterbi over the CTC graph of their phonemes), then each mora's lengths and pitch.
/// The same morae in the same speech always give the same answer, so what /audio_query reports, /synthesis measures
/// again: a value that differs from it is the user's edit.
/// </summary>
internal static class MoraAlignment
{
    /// <summary>Tokens that are not phonemes of a mora.</summary>
    private static readonly HashSet<string> NotPhonemes = ["PAD", "UNK", "SOS", "EOS", "pau", "sil"];

    /// <summary>The cost per frame of a sound no mora names (a non-kana mora): it keeps to what the others leave.</summary>
    private const float WildPenalty = 0.1f;

    /// <summary>Lengths are reported to this many decimals (and compared at it).</summary>
    public const int Decimals = 4;

    /// <summary>
    /// The most frames × states the alignment keeps a back-pointer (a byte) for: 64 MB, some 1,700 morae (about 4
    /// minutes of speech: 50 frames a second, some 7 morae a second, 3.5 states a mora); past it the morae share the speech evenly.
    /// </summary>
    public const long MaxCells = 64L << 20;

    public static List<DecodedPhoneme> Decode(PhonemeLattice lattice)
    {
        var list = new List<DecodedPhoneme>();
        int previous = 0;
        for (int f = 0; f < lattice.Frames; f++)
        {
            int best = 0;
            float bestLp = lattice[f, 0];
            for (int c = 1; c < lattice.Classes; c++)
            {
                if (lattice[f, c] > bestLp)
                {
                    bestLp = lattice[f, c];
                    best = c;
                }
            }
            if (best != 0 && best == previous) list[^1] = list[^1] with { Last = f };
            else if (best != 0) list.Add(new DecodedPhoneme(lattice.Tokens[best], f, f));
            previous = best;
        }
        return list;
    }

    /// <summary>The morae of decoded phonemes: a consonant with the vowel after it; a consonant with none is dropped.</summary>
    public static List<DecodedMora> Moras(IReadOnlyList<DecodedPhoneme> phonemes)
    {
        var moras = new List<DecodedMora>();
        DecodedPhoneme? consonant = null;
        foreach (var p in phonemes)
        {
            if (NotPhonemes.Contains(p.Token))
            {
                consonant = null;
            }
            else if (VoicevoxMoras.IsVowel(p.Token))
            {
                moras.Add(new DecodedMora(consonant?.Token, p.Token, consonant?.First ?? p.First, p.Last));
                consonant = null;
            }
            else
            {
                consonant = p;
            }
        }
        return moras;
    }

    private enum Kind { Token, Wild, Pause }

    private sealed record Unit(Kind Kind, int[] Classes, bool Optional);

    /// <summary>
    /// Where the morae of <paramref name="segments"/> are in <paramref name="audio"/>. A pause between segments may or
    /// may not be heard; any silence there is the pause. When the morae cannot be placed (fewer frames than phonemes,
    /// or more frames × phonemes than <see cref="MaxCells"/>) they share the speech evenly.
    /// </summary>
    public static SegmentSpan[] Align(PhonemeLattice lattice, float[] audio, int rate, IReadOnlyList<SegmentTarget> segments)
    {
        // The units to place, in order, and for each mora the units it is made of.
        var units = new List<Unit>();
        var moraUnits = segments.Select(s => new (int Consonant, int Vowel, int Wild, int WildIndex, int WildCount)[s.Moras.Count]).ToArray();
        int pau = lattice.IndexOf("pau"), sil = lattice.IndexOf("sil");
        int[] Classes(params string?[] tokens) => tokens.Where(t => t is not null).Select(t => lattice.IndexOf(t!)).Where(i => i > 0).Distinct().ToArray();
        // A vowel voiced or devoiced (a / A); ン and ッ as they are (n is a consonant).
        int[] VowelClasses(MoraTarget t) => t.IsOpaque ? [] : t.Vowel is "N" or "cl" ? Classes(t.Vowel) : Classes(t.Vowel, t.Vowel!.ToLowerInvariant(), t.Vowel.ToUpperInvariant());
        for (int s = 0; s < segments.Count; s++)
        {
            var moras = segments[s].Moras;
            for (int m = 0; m < moras.Count;)
            {
                var target = moras[m];
                int[] vowel = VowelClasses(target);
                if (vowel.Length == 0)
                {
                    // A run of morae with no phonemes (or none the recognizer knows): one unit, shared evenly.
                    int end = m;
                    while (end < moras.Count && VowelClasses(moras[end]).Length == 0) end++;
                    units.Add(new Unit(Kind.Wild, [], false));
                    for (int k = m; k < end; k++) moraUnits[s][k] = (-1, -1, units.Count - 1, k - m, end - m);
                    m = end;
                    continue;
                }
                int consonant = -1;
                if (target.Consonant is not null && Classes(target.Consonant) is { Length: > 0 } c)
                {
                    units.Add(new Unit(Kind.Token, c, false));
                    consonant = units.Count - 1;
                }
                units.Add(new Unit(Kind.Token, vowel, false));
                moraUnits[s][m] = (consonant, units.Count - 1, -1, 0, 0);
                m++;
            }
            if (segments[s].PauseAfter && s < segments.Count - 1 && Classes("pau", "sil") is { Length: > 0 } p) units.Add(new Unit(Kind.Pause, p, true));
        }

        var span = Prosody.SpeechSpan(audio, rate);
        int[]? firstFrame = units.Count == 0 ? null : Viterbi(lattice, units);
        if (firstFrame is null) return Even(segments, span);

        int Edge(int frame) => Math.Clamp((int)Math.Round(lattice.TimeOf(frame - 0.5) * rate), 0, audio.Length);
        // The start of the first unit placed after unit u (or -1).
        int NextStart(int u)
        {
            for (int k = u + 1; k < units.Count; k++) if (firstFrame[k] >= 0) return Edge(firstFrame[k]);
            return -1;
        }

        var result = new SegmentSpan[segments.Count];
        var silences = Prosody.FindSilences(audio, rate);
        int speechEnd = Math.Max(span.End, 0);
        for (int s = 0; s < segments.Count; s++)
        {
            var spans = new MoraSpan[segments[s].Moras.Count];
            for (int m = 0; m < spans.Length; m++)
            {
                var (c, v, w, wi, wc) = moraUnits[s][m];
                if (w >= 0)
                {
                    int a = Edge(firstFrame[w]);
                    int b = NextStart(w) is int next and >= 0 ? next : speechEnd;
                    b = Math.Max(a, b);
                    int start = a + (int)((long)(b - a) * wi / wc);
                    spans[m] = new MoraSpan(start, start, 0);
                }
                else
                {
                    int vs = Edge(firstFrame[v]);
                    spans[m] = new MoraSpan(c >= 0 ? Math.Min(Edge(firstFrame[c]), vs) : vs, vs, 0);
                }
            }
            result[s] = new SegmentSpan(spans, (0, 0));
        }

        // Each mora ends where the next starts; between segments, a silence there is the pause.
        for (int s = 0; s < result.Length; s++)
        {
            var moras = result[s].Moras;
            for (int m = 0; m + 1 < moras.Length; m++) moras[m] = moras[m] with { End = Math.Max(moras[m].VowelStart, moras[m + 1].Start) };
            if (moras.Length == 0) continue;
            var last = moras[^1];
            int nextStart = s + 1 < result.Length && result[s + 1].Moras.Length > 0 ? result[s + 1].Moras[0].Start : -1;
            if (nextStart < 0)
            {
                // The end of the speech (the last mora's vowel runs on to it).
                int end = Math.Max(last.VowelStart + 1, s + 1 == result.Length ? speechEnd : last.VowelStart + 1);
                moras[^1] = last with { End = Math.Min(audio.Length, end) };
                result[s] = result[s] with { Pause = (moras[^1].End, moras[^1].End) };
                continue;
            }
            (int Start, int End)? gap = null;
            int bestOverlap = 0;
            foreach (var g in silences)
            {
                int a = Math.Max(g.Start, last.VowelStart + 1), b = Math.Min(g.End, nextStart);
                if (b - a > bestOverlap)
                {
                    bestOverlap = b - a;
                    gap = (a, b);
                }
            }
            if (gap is { } found)
            {
                moras[^1] = last with { End = found.Start };
                result[s] = result[s] with { Pause = found };
                var next = result[s + 1].Moras[0];
                result[s + 1].Moras[0] = next with { Start = Math.Min(next.Start, found.End) };
            }
            else
            {
                moras[^1] = last with { End = Math.Max(last.VowelStart, nextStart) };
                result[s] = result[s] with { Pause = (moras[^1].End, moras[^1].End) };
            }
        }
        // The first mora starts with the speech (the recognizer marks a phoneme a little after it starts).
        if (result.FirstOrDefault(r => r.Moras.Length > 0) is { } first)
        {
            var m0 = first.Moras[0];
            if (span.Start < m0.Start && m0.Start - span.Start < rate * 3 / 10) first.Moras[0] = m0 with { Start = span.Start };
        }
        return result;
    }

    /// <summary>Viterbi over the CTC graph of the units: the first frame of each unit (-1: an optional unit not heard), or null.</summary>
    private static int[]? Viterbi(PhonemeLattice lattice, List<Unit> units)
    {
        int frames = lattice.Frames, classes = lattice.Classes, count = units.Count;
        int states = 2 * count + 1;   // blank, unit 0, blank, unit 1, …, blank
        if (frames == 0 || (long)frames * states > MaxCells) return null;
        var emit = new float[states];
        var score = new double[states];
        var next = new double[states];
        var back = new byte[frames * states];   // how many states back each came from (0 to 4)
        Array.Fill(score, double.NegativeInfinity);

        bool SameLabel(int a, int b) =>
            units[a].Kind != Kind.Wild && units[b].Kind != Kind.Wild && units[a].Classes[0] == units[b].Classes[0];

        void Emissions(int f)
        {
            emit[0] = lattice[f, 0];
            float wild = float.NegativeInfinity;
            for (int c = 0; c < classes; c++) wild = Math.Max(wild, lattice[f, c]);
            for (int k = 0; k < count; k++)
            {
                emit[2 * k + 2] = lattice[f, 0];
                var u = units[k];
                if (u.Kind == Kind.Wild)
                {
                    emit[2 * k + 1] = wild - WildPenalty;
                    continue;
                }
                float best = float.NegativeInfinity;
                foreach (int c in u.Classes) best = Math.Max(best, lattice[f, c]);
                emit[2 * k + 1] = best;
            }
        }

        Emissions(0);
        score[0] = emit[0];
        score[1] = emit[1];
        for (int f = 1; f < frames; f++)
        {
            Emissions(f);
            for (int s = 0; s < states; s++)
            {
                double best = score[s];
                int from = s;
                void Try(int p)
                {
                    if (p >= 0 && score[p] > best)
                    {
                        best = score[p];
                        from = p;
                    }
                }
                if (s % 2 == 0)
                {
                    if (s > 0) Try(s - 1);
                }
                else
                {
                    int k = (s - 1) / 2;
                    Try(s - 1);
                    if (k > 0 && !SameLabel(k - 1, k)) Try(s - 2);
                    if (k > 1 && units[k - 1].Optional)
                    {
                        Try(s - 3);
                        if (!SameLabel(k - 2, k)) Try(s - 4);
                    }
                }
                next[s] = best + emit[s];
                back[f * states + s] = (byte)(s - from);
            }
            (score, next) = (next, score);
        }
        int state = score[states - 1] >= score[states - 2] ? states - 1 : states - 2;
        if (double.IsNegativeInfinity(score[state])) return null;

        var firstFrame = new int[count];
        Array.Fill(firstFrame, -1);
        for (int f = frames - 1; f >= 0; f--)
        {
            if (state % 2 == 1) firstFrame[(state - 1) / 2] = f;
            if (f > 0) state -= back[f * states + state];
        }
        for (int k = 0; k < count; k++) if (firstFrame[k] < 0 && !units[k].Optional) return null;
        return firstFrame;
    }

    /// <summary>The morae sharing the speech evenly (no pauses heard): when they cannot be placed.</summary>
    private static SegmentSpan[] Even(IReadOnlyList<SegmentTarget> segments, (int Start, int End) span)
    {
        int total = segments.Sum(s => s.Moras.Count);
        int length = Math.Max(0, span.End - span.Start), i = 0;
        int At(int k) => span.Start + (int)((long)length * k / Math.Max(1, total));
        return segments.Select(s =>
        {
            var moras = s.Moras.Select(_ =>
            {
                int a = At(i), b = At(++i);
                return new MoraSpan(a, a, b);
            }).ToArray();
            int end = moras.Length > 0 ? moras[^1].End : At(i);
            return new SegmentSpan(moras, (end, end));
        }).ToArray();
    }

    /// <summary>
    /// The lengths and pitch of each mora (pitch: the mean log F0 of its vowel's voiced frames; 0 for ッ, a devoiced
    /// vowel, or a vowel with no voiced frame), and the length of each pause.
    /// </summary>
    public static (MoraMeasure[][] Moras, double[] Pauses) Measure(IReadOnlyList<SegmentTarget> targets, IReadOnlyList<SegmentSpan> spans, F0Track f0, int rate)
    {
        var moras = new MoraMeasure[targets.Count][];
        var pauses = new double[targets.Count];
        for (int s = 0; s < targets.Count; s++)
        {
            moras[s] = new MoraMeasure[targets[s].Moras.Count];
            for (int m = 0; m < moras[s].Length; m++)
            {
                var t = targets[s].Moras[m];
                var span = spans[s].Moras[m];
                double? consonant = t.Consonant is null || t.IsOpaque ? null : Seconds(span.VowelStart - span.Start, rate);
                double vowel = Seconds(span.End - span.VowelStart, rate);
                bool silent = t.Vowel is "cl" || t.Vowel is { } v && v != "N" && v.Length == 1 && char.IsUpper(v[0]);
                moras[s][m] = new MoraMeasure(consonant, vowel, silent ? 0 : Pitch(f0, span.VowelStart, span.End));
            }
            pauses[s] = Seconds(spans[s].Pause.End - spans[s].Pause.Start, rate);
        }
        return (moras, pauses);
    }

    public static double Seconds(int samples, int rate) => Math.Round(samples / (double)rate, Decimals);

    /// <summary>The mean log F0 of the voiced frames centred in [start, end) (0 if none).</summary>
    public static double Pitch(F0Track f0, int start, int end)
    {
        double sum = 0;
        int n = 0;
        int first = Math.Max(0, (int)Math.Ceiling(start / (double)f0.Hop)), last = Math.Min(f0.Hz.Length - 1, (end - 1) / f0.Hop);
        for (int f = first; f <= last; f++)
        {
            if (f0.Hz[f] <= 0) continue;
            sum += Math.Log(f0.Hz[f]);
            n++;
        }
        return n == 0 ? 0 : Math.Round(sum / n, Decimals);
    }
}
