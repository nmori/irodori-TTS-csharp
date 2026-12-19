using System.Numerics.Tensors;

namespace IrodoriTts.Audio;

/// <summary>A pitch track: F0 in Hz per frame (0 = unvoiced), one frame every <see cref="Hop"/> samples.</summary>
/// <param name="Hz">F0 of each frame; frame i is centred on sample i × <see cref="Hop"/>.</param>
/// <param name="Hop">Samples between frames, at <see cref="SampleRate"/>.</param>
public sealed record F0Track(double[] Hz, int Hop, int SampleRate)
{
    /// <summary>F0 at sample <paramref name="t"/>: the nearest frame's (0 where unvoiced).</summary>
    public double At(double t)
    {
        if (Hz.Length == 0) return 0;
        int i = (int)Math.Round(t / Hop);
        return Hz[Math.Clamp(i, 0, Hz.Length - 1)];
    }
}

/// <summary>
/// Editing the pitch of finished speech without changing its timing: F0 estimation (YIN), TD-PSOLA resynthesis to a
/// new F0 contour, and finding the silences between phrases. Used where the model itself has no control over the
/// pitch (the VOICEVOX-compatible API's pitch, intonation and question rise).
/// </summary>
public static class Prosody
{
    /// <summary>Rate the F0 is estimated at (the speech is resampled to it first).</summary>
    public const int AnalysisRate = 16000;

    public const double MinF0 = 55;
    public const double MaxF0 = 1000;

    /// <summary>Largest change PSOLA is asked for, up or down (an octave): beyond it the result is mostly artefacts.</summary>
    public const double MaxRatio = 2.0;

    /// <summary>
    /// The F0 of <paramref name="mono"/> every 10 ms (YIN, de Cheveigné and Kawahara 2002): cumulative-mean-normalized
    /// difference, absolute threshold, parabolic interpolation; frames quieter than 45 dB below the loudest, or not
    /// periodic enough, are unvoiced. Voiced runs shorter than 30 ms are dropped and the rest median-filtered.
    /// </summary>
    public static F0Track EstimateF0(float[] mono, int sampleRate)
    {
        float[] x = sampleRate == AnalysisRate ? mono : AudioDsp.Resample(mono, sampleRate, AnalysisRate);
        const int hop = AnalysisRate / 100;
        const int window = AnalysisRate / 50;                       // 20 ms
        int tauMin = (int)Math.Floor(AnalysisRate / MaxF0);
        int tauMax = (int)Math.Ceiling(AnalysisRate / MinF0);
        int frames = x.Length / hop + 1;
        var f0 = new double[frames];
        if (x.Length < window + tauMax + 1) return Scale(f0);

        // Prefix sums of x² for the energy terms of the difference function.
        var energy = new double[x.Length + 1];
        for (int i = 0; i < x.Length; i++) energy[i + 1] = energy[i] + (double)x[i] * x[i];
        double Energy(int start, int length) => energy[start + length] - energy[start];

        var rms = new double[frames];
        double peakRms = 0;
        for (int f = 0; f < frames; f++)
        {
            int start = Math.Clamp(f * hop - window / 2, 0, x.Length - window);
            rms[f] = Math.Sqrt(Energy(start, window) / window);
            peakRms = Math.Max(peakRms, rms[f]);
        }
        double floor = peakRms * Math.Pow(10, -45 / 20.0);

        var d = new double[tauMax + 2];
        var cmnd = new double[tauMax + 2];
        for (int f = 0; f < frames; f++)
        {
            if (rms[f] < floor || peakRms == 0) continue;
            int start = Math.Clamp(f * hop - window / 2, 0, x.Length - window - tauMax - 1);
            var a = x.AsSpan(start, window);
            double e0 = Energy(start, window);
            double running = 0;
            cmnd[0] = 1;
            for (int tau = 1; tau <= tauMax; tau++)
            {
                double corr = TensorPrimitives.Dot(a, x.AsSpan(start + tau, window));
                d[tau] = Math.Max(0, e0 + Energy(start + tau, window) - 2 * corr);
                running += d[tau];
                cmnd[tau] = running > 0 ? d[tau] * tau / running : 1;
            }
            int best = -1;
            for (int tau = tauMin; tau < tauMax; tau++)
            {
                if (cmnd[tau] < 0.15)
                {
                    while (tau + 1 < tauMax && cmnd[tau + 1] < cmnd[tau]) tau++;
                    best = tau;
                    break;
                }
            }
            if (best < 0)
            {
                best = tauMin;
                for (int tau = tauMin + 1; tau < tauMax; tau++) if (cmnd[tau] < cmnd[best]) best = tau;
                if (cmnd[best] > 0.3) continue;   // not periodic: unvoiced
            }
            double shift = 0;
            if (best > tauMin && best < tauMax - 1)
            {
                double l = cmnd[best - 1], c = cmnd[best], r = cmnd[best + 1];
                double denom = l - 2 * c + r;
                if (denom > 1e-12) shift = Math.Clamp(0.5 * (l - r) / denom, -0.5, 0.5);
            }
            f0[f] = AnalysisRate / (best + shift);
        }

        // Drop voiced runs shorter than 3 frames, then a median of 5 over voiced neighbours (octave slips).
        for (int f = 0; f < frames;)
        {
            if (f0[f] == 0) { f++; continue; }
            int end = f;
            while (end < frames && f0[end] > 0) end++;
            if (end - f < 3) Array.Clear(f0, f, end - f);
            f = end;
        }
        var smoothed = (double[])f0.Clone();
        var window5 = new List<double>(5);
        for (int f = 0; f < frames; f++)
        {
            if (f0[f] == 0) continue;
            window5.Clear();
            for (int k = Math.Max(0, f - 2); k <= Math.Min(frames - 1, f + 2); k++) if (f0[k] > 0) window5.Add(f0[k]);
            window5.Sort();
            smoothed[f] = window5[window5.Count / 2];
        }
        return Scale(smoothed);

        F0Track Scale(double[] hz) => new(hz, hop * sampleRate / AnalysisRate, sampleRate);
    }

    /// <summary>
    /// <paramref name="mono"/> resynthesized by TD-PSOLA with the F0 of each frame of <paramref name="f0"/> moved to
    /// <paramref name="targetHz"/> (same frames; 0 or an unvoiced frame keeps the original), timing unchanged. Pitch
    /// marks are placed a period apart on the waveform's peaks in voiced parts and every 5 ms elsewhere; each output
    /// pulse is the nearest input pulse under an asymmetric Hann window reaching its neighbouring marks, so with an
    /// unchanged F0 the input comes back exactly.
    /// </summary>
    public static float[] Resynthesize(float[] mono, F0Track f0, double[] targetHz)
    {
        if (targetHz.Length != f0.Hz.Length) throw new ArgumentException("targetHz must have a value per frame of f0.");
        int n = mono.Length;
        if (n == 0) return [];

        var marks = PitchMarks(mono, f0);
        var output = new double[n];
        var weight = new double[n];

        // Output marks: start at the first input mark and step by the target period (voiced) or the input spacing.
        double t = marks[0];
        int k = 0;
        while (t < n)
        {
            while (k + 1 < marks.Count && Math.Abs(marks[k + 1] - t) <= Math.Abs(marks[k] - t)) k++;
            int m = marks[k];
            // The first and last marks reach the ends of the signal with a flat window (nothing overlaps them there).
            bool first = k == 0, last = k + 1 == marks.Count;
            int left = Math.Max(1, first ? m + 1 : m - marks[k - 1]);
            int right = Math.Max(1, last ? n - m : marks[k + 1] - m);
            int frame = Math.Clamp((int)Math.Round(t / f0.Hop), 0, f0.Hz.Length - 1);
            double source = f0.Hz[frame], target = targetHz[frame];
            // The input's own spacing shortened by the ratio: with ratio 1 the output marks are the input marks.
            double ratio = source > 0 && target > 0 ? Math.Clamp(target / source, 1 / MaxRatio, MaxRatio) : 1;
            double step = right / ratio;
            int at = (int)Math.Round(t);
            for (int j = -left; j <= right; j++)
            {
                int src = m + j, dst = at + j;
                if (src < 0 || src >= n || dst < 0 || dst >= n) continue;
                double w = j <= 0
                    ? (first ? 1 : 0.5 * (1 + Math.Cos(Math.PI * j / left)))
                    : (last ? 1 : 0.5 * (1 + Math.Cos(Math.PI * j / right)));
                output[dst] += w * mono[src];
                weight[dst] += w;
            }
            t += Math.Max(1, step);
        }
        // Raising the pitch overlaps more windows than one: scale back down. Where they cover less than one (a lowered
        // pitch leaves gaps between pulses) the signal is left as it is, gaps included.
        var result = new float[n];
        for (int i = 0; i < n; i++) result[i] = (float)(output[i] / Math.Max(1, weight[i]));
        return result;
    }

    /// <summary>
    /// TD-PSOLA with the timing changed as well: <paramref name="outLength"/> samples, the output at sample t made of
    /// the input's pulses around sample <paramref name="sourceAt"/>(t) (asked in increasing t), spaced for the F0
    /// <paramref name="targetHzAt"/>(t) (0: the input's own spacing) where the input is voiced. A held stretch repeats
    /// a pitch period at a time, so a long sustain stays periodic; held unvoiced sound takes its pulses at random
    /// within 10 ms (repeating one would buzz).
    /// </summary>
    public static float[] Resynthesize(float[] mono, F0Track f0, int outLength, Func<double, double> sourceAt, Func<double, double> targetHzAt)
    {
        if (outLength <= 0) return [];
        int n = mono.Length;
        if (n == 0) return new float[outLength];
        var marks = PitchMarks(mono, f0);
        var output = new double[outLength];
        var weight = new double[outLength];
        var random = new Random(20260101);
        int jitter = f0.SampleRate / 100;
        int Nearest(double s)
        {
            int i = marks.BinarySearch((int)Math.Round(s));
            if (i >= 0) return i;
            i = ~i;
            if (i == 0) return 0;
            if (i == marks.Count) return marks.Count - 1;
            return s - marks[i - 1] <= marks[i] - s ? i - 1 : i;
        }
        // The pulse at mark k, weighted by amount, put at output sample `at`; its window reaches the neighbouring
        // marks (the one side's spacing at the ends). Returns the spacing to the next mark.
        int Add(int k, double amount, int at)
        {
            int m = marks[k];
            int left = k > 0 ? m - marks[k - 1] : k + 1 < marks.Count ? marks[k + 1] - m : n;
            int right = k + 1 < marks.Count ? marks[k + 1] - m : left;
            left = Math.Max(1, left);
            right = Math.Max(1, right);
            for (int j = -left; j <= right; j++)
            {
                int src = m + j, dst = at + j;
                if (src < 0 || src >= n || dst < 0 || dst >= outLength) continue;
                double w = amount * (j <= 0 ? 0.5 * (1 + Math.Cos(Math.PI * j / left)) : 0.5 * (1 + Math.Cos(Math.PI * j / right)));
                output[dst] += w * mono[src];
                weight[dst] += w;
            }
            return right;
        }
        double t = 0;
        int previous = -1;
        while (t < outLength)
        {
            double s = Math.Clamp(sourceAt(t), 0, n - 1);
            int k = Nearest(s);
            int at = (int)Math.Round(t);
            double source = f0.At(marks[k]), target = targetHzAt(t);
            int spacing;
            if (source > 0)
            {
                // Voiced: the two pulses either side of s, mixed by where s is between them (a held vowel changes
                // smoothly instead of jumping from one period to the next).
                int a = marks[k] <= s ? k : Math.Max(0, k - 1), b = Math.Min(marks.Count - 1, a + 1);
                double w = b > a && f0.At(marks[b]) > 0 ? Math.Clamp((s - marks[a]) / (marks[b] - marks[a]), 0, 1) : 0;
                spacing = Add(a, 1 - w, at);
                if (w > 0) spacing = (int)Math.Round((1 - w) * spacing + w * Add(b, w, at));
            }
            else
            {
                if (k == previous)
                {
                    int lo = Nearest(s - jitter), hi = Nearest(s + jitter);
                    if (hi > lo) k = random.Next(lo, hi + 1);
                }
                spacing = Add(k, 1, at);
            }
            previous = k;
            double ratio = source > 0 && target > 0 ? Math.Clamp(target / source, 1 / MaxRatio, MaxRatio) : 1;
            t += Math.Max(1, spacing / ratio);
        }
        var result = new float[outLength];
        for (int i = 0; i < outLength; i++) result[i] = (float)(output[i] / Math.Max(1, weight[i]));
        return result;
    }

    /// <summary>
    /// Analysis marks: in a voiced run, the strongest peak of its first period, then one period on at a time, each
    /// moved to the peak (of the run's polarity) within ±20 % of a period; elsewhere every 5 ms.
    /// </summary>
    internal static List<int> PitchMarks(float[] x, F0Track f0)
    {
        int n = x.Length;
        int step = Math.Max(1, f0.SampleRate / 200);
        var marks = new List<int>();
        int t = 0;
        while (t < n)
        {
            double hz = f0.At(t);
            if (hz <= 0)
            {
                marks.Add(t);
                t += step;
                continue;
            }
            // Voiced run starting at t: its end, its polarity, its first peak.
            int end = t;
            while (end < n && f0.At(end) > 0) end++;
            double period = f0.SampleRate / hz;
            int first = t;
            double sumPos = 0, sumNeg = 0;
            for (int i = t; i < end; i++)
            {
                if (x[i] > sumPos) sumPos = x[i];
                if (-x[i] > sumNeg) sumNeg = -x[i];
            }
            int sign = sumPos >= sumNeg ? 1 : -1;
            for (int i = t, stop = Math.Min(end, t + (int)Math.Ceiling(period)); i < stop; i++)
            {
                if (sign * x[i] > sign * x[first]) first = i;
            }
            if (first > t && marks.Count > 0 && first - marks[^1] > step) marks.Add(t);   // keep the unvoiced spacing up to the run
            int mark = first;
            while (mark < end)
            {
                marks.Add(mark);
                double p = f0.SampleRate / Math.Max(MinF0, f0.At(mark) > 0 ? f0.At(mark) : hz);
                int expected = mark + (int)Math.Round(p);
                if (expected >= end) break;
                int lo = Math.Max(mark + 1, expected - (int)(0.2 * p)), hi = Math.Min(n - 1, expected + (int)(0.2 * p));
                int next = expected;
                for (int i = lo; i <= hi; i++) if (sign * x[i] > sign * x[next]) next = i;
                mark = next;
            }
            t = Math.Max(end, marks[^1] + 1);
        }
        if (marks.Count == 0) marks.Add(0);
        return marks;
    }

    /// <summary>
    /// [start, end) of the speech in <paramref name="mono"/>: from the first to the last 10 ms that reaches
    /// <paramref name="belowPeakDb"/> under the loudest (an empty range when it is all silence).
    /// </summary>
    public static (int Start, int End) SpeechSpan(float[] mono, int sampleRate, double belowPeakDb = 40)
    {
        var level = FrameLevels(mono, sampleRate, out int frame, out double peak);
        if (peak == 0) return (0, 0);
        double threshold = peak * Math.Pow(10, -belowPeakDb / 20);
        int first = Array.FindIndex(level, l => l >= threshold), last = Array.FindLastIndex(level, l => l >= threshold);
        return (first * frame, Math.Min(mono.Length, (last + 1) * frame));
    }

    private static double[] FrameLevels(float[] mono, int sampleRate, out int frame, out double peak)
    {
        frame = Math.Max(1, sampleRate / 100);
        int frames = mono.Length / frame;
        var level = new double[frames];
        peak = 0;
        for (int f = 0; f < frames; f++)
        {
            double sum = TensorPrimitives.SumOfSquares(mono.AsSpan(f * frame, frame));
            level[f] = Math.Sqrt(sum / frame);
            peak = Math.Max(peak, level[f]);
        }
        return level;
    }

    /// <summary>
    /// Stretches of <paramref name="mono"/> quieter than <paramref name="belowPeakDb"/> under its loudest 10 ms that
    /// last at least <paramref name="minSeconds"/>, as [start, end) sample ranges in order. Leading and trailing
    /// silence is left out (it is not between phrases).
    /// </summary>
    public static List<(int Start, int End)> FindSilences(float[] mono, int sampleRate, double minSeconds = 0.05, double belowPeakDb = 40)
    {
        var level = FrameLevels(mono, sampleRate, out int frame, out double peak);
        var silences = new List<(int, int)>();
        if (peak == 0) return silences;
        double threshold = peak * Math.Pow(10, -belowPeakDb / 20);
        int firstLoud = Array.FindIndex(level, l => l >= threshold);
        int lastLoud = Array.FindLastIndex(level, l => l >= threshold);
        int minFrames = Math.Max(1, (int)Math.Ceiling(minSeconds * 100));
        for (int f = firstLoud + 1; f < lastLoud;)
        {
            if (level[f] >= threshold) { f++; continue; }
            int end = f;
            while (end < lastLoud && level[end] < threshold) end++;
            if (end - f >= minFrames) silences.Add((f * frame, end * frame));
            f = end;
        }
        return silences;
    }
}
