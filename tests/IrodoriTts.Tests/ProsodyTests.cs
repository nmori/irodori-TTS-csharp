using IrodoriTts.Audio;

namespace IrodoriTts.Tests;

public class ProsodyTests
{
    private const int Rate = 48000;

    /// <summary>A voice-like tone: harmonics falling off with frequency, F0 gliding from <paramref name="f0Start"/> to <paramref name="f0End"/>.</summary>
    private static float[] Voice(double seconds, double f0Start, double f0End, double amp = 0.3)
    {
        var x = new float[(int)(seconds * Rate)];
        double phase = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double f0 = f0Start + (f0End - f0Start) * i / x.Length;
            phase += 2 * Math.PI * f0 / Rate;
            double s = 0;
            for (int h = 1; h * f0 < 6000; h++) s += Math.Sin(h * phase) / h;
            x[i] = (float)(amp * 0.6 * s);
        }
        return x;
    }

    private static double MedianVoiced(F0Track t, int from, int to)
    {
        var v = t.Hz[from..to].Where(h => h > 0).OrderBy(h => h).ToList();
        return v.Count == 0 ? 0 : v[v.Count / 2];
    }

    [Theory]
    [InlineData(110.0)]
    [InlineData(220.0)]
    [InlineData(440.0)]
    public void EstimateF0_FindsThePitch_AndSilenceIsUnvoiced(double hz)
    {
        var x = Voice(0.5, hz, hz).Concat(new float[Rate / 2]).ToArray();
        var track = Prosody.EstimateF0(x, Rate);
        Assert.Equal(Rate / 100, track.Hop);
        Assert.InRange(MedianVoiced(track, 5, 45), hz * 0.98, hz * 1.02);
        Assert.True(track.Hz[60..95].All(h => h == 0));
    }

    [Fact]
    public void Resynthesize_WithTheSamePitch_GivesTheInputBack()
    {
        var x = Voice(0.4, 180, 260).Concat(new float[Rate / 10]).Concat(Voice(0.3, 150, 140)).ToArray();
        var track = Prosody.EstimateF0(x, Rate);
        var y = Prosody.Resynthesize(x, track, (double[])track.Hz.Clone());
        Assert.Equal(x.Length, y.Length);
        double maxDiff = x.Zip(y, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(maxDiff < 1e-4, $"max difference {maxDiff}");
    }

    [Theory]
    [InlineData(1.25)]
    [InlineData(0.8)]
    public void Resynthesize_MovesThePitch_AndKeepsTheLength(double ratio)
    {
        var x = Voice(0.6, 200, 200);
        var track = Prosody.EstimateF0(x, Rate);
        var y = Prosody.Resynthesize(x, track, track.Hz.Select(h => h * ratio).ToArray());
        Assert.Equal(x.Length, y.Length);
        var after = Prosody.EstimateF0(y, Rate);
        Assert.InRange(MedianVoiced(after, 10, 50), 200 * ratio * 0.97, 200 * ratio * 1.03);
        // Loudness stays about the same.
        double Rms(float[] s) => Math.Sqrt(s.Skip(Rate / 10).Take(Rate * 4 / 10).Average(v => (double)v * v));
        Assert.InRange(Rms(y) / Rms(x), 0.7, 1.3);
    }

    [Theory]
    [InlineData(4.0, 300.0)]
    [InlineData(10.0, 150.0)]
    public void Resynthesize_HoldsAndMovesThePitch_InOnePass(double stretch, double targetHz)
    {
        // A sung note from 0.3 s of speech-like tone: held `stretch` times as long, at targetHz throughout.
        var x = Voice(0.3, 200, 210);
        var track = Prosody.EstimateF0(x, Rate);
        int outLength = (int)(x.Length * stretch);
        var y = Prosody.Resynthesize(x, track, outLength, t => t / stretch, _ => targetHz);
        Assert.Equal(outLength, y.Length);
        var after = Prosody.EstimateF0(y, Rate);
        int frames = after.Hz.Length;
        Assert.InRange(MedianVoiced(after, frames / 10, frames * 9 / 10), targetHz * 0.97, targetHz * 1.03);
        // Voiced and about as loud all through the hold (no gaps, no noise).
        Assert.True(after.Hz[(frames / 10)..(frames * 9 / 10)].Count(h => h > 0) > 0.95 * (frames * 8 / 10));
        double Rms(IEnumerable<float> s) => Math.Sqrt(s.Average(v => (double)v * v));
        double whole = Rms(y.Skip(outLength / 10).Take(outLength * 8 / 10));
        for (int k = 1; k < 9; k++) Assert.InRange(Rms(y.Skip(k * outLength / 10).Take(outLength / 10)) / whole, 0.8, 1.2);
    }

    [Fact]
    public void FindSilences_FindsTheGapsBetweenPhrases_NotTheEnds()
    {
        var x = new float[Rate / 5].Concat(Voice(0.3, 200, 200)).Concat(new float[Rate / 4])
            .Concat(Voice(0.3, 200, 200)).Concat(new float[Rate / 50]).Concat(Voice(0.2, 200, 200)).Concat(new float[Rate / 5]).ToArray();
        var gaps = Prosody.FindSilences(x, Rate);
        var gap = Assert.Single(gaps);   // the 20 ms gap is too short, the ends are not between phrases
        Assert.InRange(gap.Start, Rate / 5 + Rate * 3 / 10 - Rate / 100, Rate / 5 + Rate * 3 / 10 + Rate / 100);
        Assert.InRange(gap.End - gap.Start, Rate / 4 - Rate / 50, Rate / 4 + Rate / 50);
    }
}
