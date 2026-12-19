using System.Numerics.Tensors;

namespace IrodoriTts.Audio;

/// <summary>
/// Changing the pace of speech without changing its pitch: WSOLA (waveform-similarity overlap-add, Verhelst and
/// Roelands 1993). The output is built from Hann-windowed frames at a fixed hop; each frame is read from the input near
/// where the pace puts it, at the offset whose waveform best continues the frame before it, so that the overlapping
/// halves add up in phase.
/// </summary>
public static class TimeStretch
{
    /// <summary>Frame length (30 ms: a few pitch periods even of a low voice) and how far a frame may move (12 ms).</summary>
    private const double WindowSeconds = 0.030, ToleranceSeconds = 0.012;

    /// <summary>
    /// <paramref name="mono"/> said <paramref name="speed"/> times as fast: round(length ÷ speed) samples (speed 1
    /// returns the input itself).
    /// </summary>
    public static float[] Apply(float[] mono, int sampleRate, double speed)
    {
        if (!double.IsFinite(speed) || speed <= 0) throw new ArgumentOutOfRangeException(nameof(speed), "The speed must be positive.");
        if (speed == 1 || mono.Length == 0) return mono;
        int outLength = (int)Math.Round(mono.Length / speed);
        if (outLength == 0) return [];
        return Stretch(mono, sampleRate, outLength, t => t * speed);
    }

    /// <summary>
    /// <paramref name="mono"/> with each piece [Start, End) said in <see cref="StretchPiece.Length"/> samples (0
    /// leaves it out); the rest keeps its pace. The pieces are in order and do not overlap.
    /// </summary>
    public static float[] Apply(float[] mono, int sampleRate, IReadOnlyList<StretchPiece> pieces)
    {
        // The whole input as pieces: those given, and the stretches between them at their own length.
        var all = new List<StretchPiece>();
        int at = 0;
        foreach (var p in pieces)
        {
            if (p.Start < at || p.End < p.Start || p.End > mono.Length || p.Length < 0)
                throw new ArgumentException("The pieces must be in order, inside the input, and not overlap.", nameof(pieces));
            if (p.Start > at) all.Add(new StretchPiece(at, p.Start, p.Start - at));
            all.Add(p);
            at = p.End;
        }
        if (at < mono.Length) all.Add(new StretchPiece(at, mono.Length, mono.Length - at));
        if (all.All(p => p.Length == p.End - p.Start) || mono.Length == 0) return mono;

        var outStart = new long[all.Count + 1];
        for (int i = 0; i < all.Count; i++) outStart[i + 1] = outStart[i] + all[i].Length;
        if (outStart[^1] > int.MaxValue) throw new ArgumentException("The output would be too long.", nameof(pieces));
        int outLength = (int)outStart[^1];
        if (outLength == 0) return [];
        int piece = 0;
        // Output positions are asked for in increasing order: the piece only moves forward.
        double SourceAt(double t)
        {
            while (piece + 1 < all.Count && t >= outStart[piece + 1]) piece++;
            var p = all[piece];
            return p.Length == 0 ? p.End : p.Start + (t - outStart[piece]) * (p.End - p.Start) / p.Length;
        }
        return Stretch(mono, sampleRate, outLength, SourceAt);
    }

    /// <summary>
    /// WSOLA: <paramref name="outLength"/> samples, the output's frame at time t read near input position
    /// <paramref name="sourceAt"/>(t) (asked in increasing t).
    /// </summary>
    private static float[] Stretch(float[] mono, int sampleRate, int outLength, Func<double, double> sourceAt)
    {
        int n = Math.Max(4, (int)(sampleRate * WindowSeconds) / 2 * 2);
        int hs = n / 2;
        int tol = Math.Max(1, (int)(sampleRate * ToleranceSeconds));
        var window = new float[n];
        for (int i = 0; i < n; i++) window[i] = (float)(0.5 - 0.5 * Math.Cos(2 * Math.PI * i / n));   // periodic: halves sum to 1

        // Zeros around the input, so that every frame and every search stays inside.
        int pad = n + tol + hs;
        var x = new float[mono.Length + 2 * pad + n];
        Array.Copy(mono, 0, x, pad, mono.Length);

        var output = new float[outLength + n];
        var weight = new float[outLength + n];
        int previous = 0;
        for (int k = 0; k * hs < outLength; k++)
        {
            int nominal = (int)Math.Round(sourceAt(k * (double)hs));
            int position = nominal;
            if (k > 0)
            {
                // The input right after the previous frame's first half: what the output's next frame should look like.
                var natural = new ReadOnlySpan<float>(x, pad + previous + hs, n);
                double best = double.NegativeInfinity;
                int lo = Math.Max(-pad + hs, nominal - tol), hi = nominal + tol;
                for (int p = lo; p <= hi; p++)
                {
                    double c = TensorPrimitives.Dot(new ReadOnlySpan<float>(x, pad + p, n), natural);
                    if (c > best)
                    {
                        best = c;
                        position = p;
                    }
                }
            }
            int at = k * hs;
            for (int i = 0; i < n; i++)
            {
                output[at + i] += x[pad + position + i] * window[i];
                weight[at + i] += window[i];
            }
            previous = position;
        }
        var result = new float[outLength];
        for (int i = 0; i < outLength; i++) result[i] = weight[i] > 1e-3f ? output[i] / weight[i] : output[i];
        return result;
    }
}

/// <summary>A piece [Start, End) of the input of <see cref="TimeStretch.Apply(float[], int, IReadOnlyList{StretchPiece})"/>, said in Length samples.</summary>
public readonly record struct StretchPiece(int Start, int End, int Length);
