using System.Text.Json.Nodes;
using IrodoriTts.Audio;

namespace IrodoriTts.Server.Voicevox;

/// <summary>An accent phrase as far as timing goes: how long it is to say, and what follows it.</summary>
/// <param name="Weight">Rough length to say it (about one per mora).</param>
/// <param name="HasPause">It ends in punctuation (a pause mora).</param>
/// <param name="IsInterrogative">It ends in a question mark.</param>
internal sealed record VoicevoxPhrase(double Weight, bool HasPause, bool IsInterrogative);

/// <summary>The AudioQuery settings applied to finished speech (see <see cref="VoicevoxProsody.Apply"/>).</summary>
internal sealed record VoicevoxProsodySettings
{
    public double PitchScale { get; init; }
    public double IntonationScale { get; init; } = 1;
    public bool InterrogativeUpspeak { get; init; }
    public double? PauseLength { get; init; }
    public double PauseLengthScale { get; init; } = 1;
    public double SpeedScale { get; init; } = 1;
}

/// <summary>
/// VOICEVOX's pitch, intonation, question rise, pause and speed settings on speech Irodori-TTS has already made at
/// its own pace (the model has no control over the first four, and garbles the speech when asked for another pace).
/// VOICEVOX applies them to each mora's log F0 and length before it synthesizes; here the same formulas run on the
/// speech's F0 contour (resynthesized by PSOLA, timing kept), on the silences the model left at the punctuation,
/// and on the whole (time-stretched by WSOLA, pitch kept):
/// <list type="bullet">
/// <item>question rise: the end of a phrase ending in "？" rises to log F0 + 0.3 (at most 6.5);</item>
/// <item>pitch: log F0 × 2^pitchScale;</item>
/// <item>intonation: log F0 − mean, × intonationScale, + mean (mean of the voiced frames);</item>
/// <item>pauses: (pauseLength, or the length the model gave) × pauseLengthScale;</item>
/// <item>speed: every length ÷ speedScale (the pauses and the question rise included, as in VOICEVOX).</item>
/// </list>
/// Settings left at their defaults leave the audio untouched.
/// </summary>
internal static class VoicevoxProsody
{
    /// <summary>VOICEVOX's question rise (tts_engine.py UPSPEAK_PITCH_ADD / UPSPEAK_PITCH_MAX / UPSPEAK_LENGTH).</summary>
    public const double UpspeakAdd = 0.3, UpspeakMax = 6.5, UpspeakSeconds = 0.15;

    /// <summary>Longest audio the pause settings may make (they can lengthen every pause).</summary>
    public const double MaxOutputSeconds = 600;

    /// <summary>The phrases of an AudioQuery's accent_phrases.</summary>
    public static List<VoicevoxPhrase> Phrases(JsonNode? accentPhrases)
    {
        var list = new List<VoicevoxPhrase>();
        if (accentPhrases is not JsonArray phrases) return list;
        foreach (var phrase in phrases.OfType<JsonObject>())
        {
            double weight = 0;
            if (phrase["moras"] is JsonArray moras)
            {
                foreach (var mora in moras.OfType<JsonObject>())
                {
                    if (mora["text"] is JsonValue v && v.TryGetValue<string>(out var text)) weight += Weight(text);
                }
            }
            bool hasPause = phrase["pause_mora"] is JsonObject;
            bool question = phrase["is_interrogative"] is JsonValue q && q.TryGetValue<bool>(out var b) && b;
            list.Add(new VoicevoxPhrase(weight, hasPause, question));
        }
        return list;
    }

    /// <summary>About how many morae <paramref name="text"/> takes to say.</summary>
    public static double Weight(string text)
    {
        double w = 0;
        foreach (var rune in text.EnumerateRunes())
        {
            int c = rune.Value;
            w += c switch
            {
                _ when "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ".Contains((char)c) && c < 0x10000 => 0,
                >= 0x3041 and <= 0x30FF => 1,                                   // kana, ー
                >= 0x3400 and <= 0x9FFF or >= 0xF900 and <= 0xFAFF or >= 0x20000 and <= 0x2FA1F => 2,   // kanji
                >= '0' and <= '9' or >= 0xFF10 and <= 0xFF19 => 1.5,
                >= 'A' and <= 'Z' or >= 'a' and <= 'z' or >= 0xFF21 and <= 0xFF3A or >= 0xFF41 and <= 0xFF5A => 0.5,
                _ when System.Text.Rune.IsWhiteSpace(rune) => 0,
                _ => 0.3,
            };
        }
        return w;
    }

    /// <summary>Whether <paramref name="s"/> changes anything (<see cref="Apply"/> returns the audio as it is otherwise).</summary>
    public static bool Changes(VoicevoxProsodySettings s, IReadOnlyList<VoicevoxPhrase> phrases) =>
        ChangesPitch(s, phrases) || ChangesPauses(s) || s.SpeedScale != 1;

    private static bool ChangesPitch(VoicevoxProsodySettings s, IReadOnlyList<VoicevoxPhrase> phrases) =>
        s.PitchScale != 0 || s.IntonationScale != 1 || (s.InterrogativeUpspeak && phrases.Any(p => p.IsInterrogative));

    private static bool ChangesPauses(VoicevoxProsodySettings s) => s.PauseLength is not null || s.PauseLengthScale != 1;

    /// <summary>
    /// <paramref name="audio"/> with the settings applied. <paramref name="joins"/> are the samples where separately
    /// synthesized pieces of the text were joined (each at punctuation): pauses even when no silence is heard there.
    /// </summary>
    /// <exception cref="ArgumentException">The pauses and the speed would make the audio longer than <see cref="MaxOutputSeconds"/>.</exception>
    public static float[] Apply(float[] audio, int rate, IReadOnlyList<VoicevoxPhrase> phrases, IReadOnlyList<int> joins, VoicevoxProsodySettings s)
    {
        bool pitch = ChangesPitch(s, phrases), pauses = ChangesPauses(s);
        if (!pitch && !pauses && s.SpeedScale == 1 || audio.Length == 0) return audio;

        if (pitch || pauses)
        {
            var span = Prosody.SpeechSpan(audio, rate);
            if (span.End > span.Start)
            {
                var gaps = Candidates(audio, rate, joins, span);
                var matched = MatchPauses(phrases, gaps, span, rate);
                if (pitch) audio = ApplyPitch(audio, rate, phrases, matched, span, s);
                if (pauses) audio = ApplyPauses(audio, rate, matched, s);
            }
        }
        if (s.SpeedScale != 1)
        {
            if (audio.Length / s.SpeedScale > MaxOutputSeconds * rate) throw TooLong();
            audio = TimeStretch.Apply(audio, rate, s.SpeedScale);
        }
        return audio;
    }

    private static ArgumentException TooLong() =>
        new($"音声が {MaxOutputSeconds} 秒を超えます。pauseLength・pauseLengthScale を小さくするか、speedScale を大きくしてください。");

    /// <summary>The silences between phrases, and each join that is not inside one (as an empty gap).</summary>
    internal static List<(int Start, int End)> Candidates(float[] audio, int rate, IReadOnlyList<int> joins, (int Start, int End) span)
    {
        var gaps = Prosody.FindSilences(audio, rate);
        foreach (int join in joins)
        {
            if (join <= span.Start || join >= span.End) continue;
            if (!gaps.Any(g => g.Start <= join && join <= g.End)) gaps.Add((join, join));
        }
        gaps.Sort((a, b) => a.Start.CompareTo(b.Start));
        return gaps;
    }

    /// <summary>
    /// For each phrase, the gap its pause is heard in (null: it has none, or none fits). The pauses inside the speech
    /// (every phrase's but the last's) are expected where the text before them would take proportionally as long to
    /// say; they are paired with the gaps in order (dynamic programming) at the least total distance, a pause or a
    /// gap (a breath) being left unpaired at a cost.
    /// </summary>
    internal static (int Start, int End)?[] MatchPauses(IReadOnlyList<VoicevoxPhrase> phrases, IReadOnlyList<(int Start, int End)> gaps, (int Start, int End) span, int rate)
    {
        var result = new (int Start, int End)?[phrases.Count];
        var pauses = new List<(int Phrase, double Expected)>();
        double total = phrases.Sum(p => p.Weight), done = 0;
        if (total <= 0) return result;
        for (int i = 0; i < phrases.Count; i++)
        {
            done += phrases[i].Weight;
            if (phrases[i].HasPause && i < phrases.Count - 1) pauses.Add((i, span.Start + done / total * (span.End - span.Start)));
        }
        int n = pauses.Count, m = gaps.Count;
        if (n == 0 || m == 0) return result;
        double length = span.End - span.Start;
        const double skipPause = 0.2, maxDistance = 0.3;
        // Leaving a long silence unpaired costs more than a short one (a breath or a stop consonant).
        double SkipGap(int j) => 0.02 + 0.1 * Math.Min(1, (gaps[j].End - gaps[j].Start) / (0.25 * rate));
        double Pair(int i, int j)
        {
            double d = Math.Abs(pauses[i].Expected - (gaps[j].Start + gaps[j].End) / 2.0) / length;
            return d > maxDistance ? double.PositiveInfinity : d;
        }

        // cost[i, j]: best for the first i pauses and the first j gaps; move 0 = pair, 1 = skip pause, 2 = skip gap.
        var cost = new double[n + 1, m + 1];
        var move = new byte[n + 1, m + 1];
        for (int i = 0; i <= n; i++)
        {
            for (int j = 0; j <= m; j++)
            {
                if (i == 0 && j == 0) continue;
                double best = double.PositiveInfinity;
                byte how = 0;
                if (i > 0 && j > 0 && cost[i - 1, j - 1] + Pair(i - 1, j - 1) is var p && p < best) { best = p; how = 0; }
                if (i > 0 && cost[i - 1, j] + skipPause is var sp && sp < best) { best = sp; how = 1; }
                if (j > 0 && cost[i, j - 1] + SkipGap(j - 1) is var sg && sg < best) { best = sg; how = 2; }
                cost[i, j] = best;
                move[i, j] = how;
            }
        }
        for (int i = n, j = m; i > 0 || j > 0;)
        {
            switch (move[i, j])
            {
                case 0:
                    result[pauses[i - 1].Phrase] = gaps[j - 1];
                    i--;
                    j--;
                    break;
                case 1:
                    i--;
                    break;
                default:
                    j--;
                    break;
            }
        }
        return result;
    }

    private static float[] ApplyPitch(float[] audio, int rate, IReadOnlyList<VoicevoxPhrase> phrases, (int Start, int End)?[] matched,
        (int Start, int End) span, VoicevoxProsodySettings s)
    {
        var f0 = Prosody.EstimateF0(audio, rate);
        var log = f0.Hz.Select(h => h > 0 ? Math.Log(h) : 0).ToArray();
        if (!log.Any(v => v > 0)) return audio;

        // Question rise: over the phrase's last voiced 0.15 s (at the speech's pace), up to + 0.3 at its end.
        if (s.InterrogativeUpspeak)
        {
            for (int i = 0; i < phrases.Count; i++)
            {
                if (!phrases[i].IsInterrogative) continue;
                int? end = matched[i]?.Start ?? (i == phrases.Count - 1 ? span.End : null);
                if (end is not int stop) continue;
                // The last voiced frame within 0.1 s before the end (a phrase may end unvoiced, as in "～ですか？").
                int lastFrame = Math.Min(log.Length - 1, stop / f0.Hop);
                int earliest = Math.Max(0, lastFrame - (int)(0.1 * rate / f0.Hop));
                while (lastFrame > earliest && log[lastFrame] == 0) lastFrame--;
                if (log[lastFrame] == 0) continue;
                // 0.15 s of the speech as it will be heard: at the model's pace, 0.15 × speedScale (then ÷ speedScale).
                int frames = Math.Max(1, (int)Math.Round(UpspeakSeconds * s.SpeedScale * rate / f0.Hop));
                for (int k = 0; k < frames && lastFrame - k >= 0; k++)
                {
                    int f = lastFrame - k;
                    if (log[f] == 0) break;
                    double rise = UpspeakAdd * (frames - k) / frames;
                    log[f] = Math.Max(log[f], Math.Min(log[f] + rise, UpspeakMax));
                }
            }
        }

        double scale = Math.Pow(2, s.PitchScale);
        for (int f = 0; f < log.Length; f++) if (log[f] > 0) log[f] *= scale;
        if (s.IntonationScale != 1)
        {
            double mean = log.Where(v => v > 0).Average();
            for (int f = 0; f < log.Length; f++) if (log[f] > 0) log[f] = (log[f] - mean) * s.IntonationScale + mean;
        }
        var target = log.Select(v => v > 0 ? Math.Exp(v) : 0).ToArray();
        return Prosody.Resynthesize(audio, f0, target);
    }

    private static float[] ApplyPauses(float[] audio, int rate, (int Start, int End)?[] matched, VoicevoxProsodySettings s)
    {
        var edits = matched.Where(g => g is not null).Select(g => g!.Value).Distinct().OrderBy(g => g.Start).ToList();
        if (edits.Count == 0) return audio;
        var targets = edits.Select(g =>
        {
            // ÷ speedScale comes with the speed (Apply); a pause is kept to the silence cap as heard.
            double seconds = s.PauseLength ?? (g.End - g.Start) / (double)rate;
            double cap = VoicevoxApi.MaxSilenceSeconds * s.SpeedScale;
            return (int)Math.Round(Math.Min(seconds * s.PauseLengthScale, cap) * rate);
        }).ToList();
        long length = audio.Length + targets.Sum(t => (long)t) - edits.Sum(g => (long)(g.End - g.Start));
        if (length / s.SpeedScale > MaxOutputSeconds * rate) throw TooLong();

        var output = new float[length];
        int read = 0, written = 0;
        int fade = Math.Max(1, rate / 200);   // 5 ms
        for (int e = 0; e < edits.Count; e++)
        {
            var (start, end) = edits[e];
            Array.Copy(audio, read, output, written, start - read);
            written += start - read;
            int gap = end - start, target = targets[e];
            int head = Math.Min(gap / 2, target / 2), tail = Math.Min(gap - gap / 2, target - target / 2);
            // The gap's own start and end (its room tone), silence between them; faded where they meet the silence.
            for (int i = 0; i < head; i++) output[written + i] = audio[start + i] * Ramp(head - 1 - i);
            for (int i = 0; i < tail; i++) output[written + target - tail + i] += audio[end - tail + i] * Ramp(i);
            written += target;
            read = end;
        }
        Array.Copy(audio, read, output, written, audio.Length - read);
        return output;

        float Ramp(int distance) => distance >= fade ? 1f : (float)distance / fade;
    }
}
