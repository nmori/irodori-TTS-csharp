using IrodoriTts.Audio;

namespace IrodoriTts.Tests;

public class TimeStretchTests
{
    private const int Rate = 24000;

    private static float[] Tone(double hz, double seconds, double phase = 0) =>
        Enumerable.Range(0, (int)(seconds * Rate)).Select(i => (float)(0.5 * Math.Sin(2 * Math.PI * hz * i / Rate + phase))).ToArray();

    /// <summary>The power of <paramref name="y"/> at <paramref name="hz"/> (Goertzel).</summary>
    private static double Power(float[] y, double hz)
    {
        double w = 2 * Math.Cos(2 * Math.PI * hz / Rate), s1 = 0, s2 = 0;
        foreach (var v in y)
        {
            double s = v + w * s1 - s2;
            s2 = s1;
            s1 = s;
        }
        return (s1 * s1 + s2 * s2 - w * s1 * s2) / y.Length;
    }

    [Theory]
    [InlineData(0.5)]
    [InlineData(0.8)]
    [InlineData(1.25)]
    [InlineData(2.0)]
    public void KeepsThePitchAndChangesTheLength(double speed)
    {
        var x = Tone(180, 1.0);
        var y = TimeStretch.Apply(x, Rate, speed);
        Assert.Equal((int)Math.Round(x.Length / speed), y.Length);

        var f0 = Prosody.EstimateF0(y, Rate);
        var voiced = f0.Hz.Skip(5).SkipLast(5).Where(h => h > 0).ToList();
        Assert.NotEmpty(voiced);
        Assert.InRange(voiced.Average(), 178, 182);
        // No dips where the frames overlap: the frames are joined in phase.
        double rms = Math.Sqrt(y.Skip(Rate / 10).SkipLast(Rate / 10).Average(v => (double)v * v));
        Assert.InRange(rms, 0.5 / Math.Sqrt(2) * 0.95, 0.5 / Math.Sqrt(2) * 1.05);
    }

    [Fact]
    public void SpeedOneIsTheInput()
    {
        var x = Tone(200, 0.3);
        Assert.Same(x, TimeStretch.Apply(x, Rate, 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => TimeStretch.Apply(x, Rate, 0));
    }

    [Fact]
    public void Pieces_StretchOnlyThemselves()
    {
        // A 180 Hz tone, then 220 Hz: the first half said twice as long, the second as it is.
        var x = Tone(180, 0.5).Concat(Tone(220, 0.5)).ToArray();
        int half = x.Length / 2;
        var y = TimeStretch.Apply(x, Rate, [new StretchPiece(0, half, 2 * half)]);
        Assert.Equal(3 * half, y.Length);
        var f0 = Prosody.EstimateF0(y, Rate);
        double Mean(double from, double to) => f0.Hz.Where((h, i) => h > 0 && i * f0.Hop >= from * Rate && i * f0.Hop < to * Rate).Average();
        Assert.InRange(Mean(0.1, 0.9), 178, 182);
        Assert.InRange(Mean(1.1, 1.45), 218, 222);
        double rms = Math.Sqrt(y.Skip(Rate / 10).SkipLast(Rate / 10).Average(v => (double)v * v));
        Assert.InRange(rms, 0.5 / Math.Sqrt(2) * 0.95, 0.5 / Math.Sqrt(2) * 1.05);
    }

    [Fact]
    public void Pieces_OfZeroLengthAreLeftOut_AndNoChangeIsTheInput()
    {
        var x = Tone(200, 1.0);
        Assert.Equal(x.Length - Rate / 4, TimeStretch.Apply(x, Rate, [new StretchPiece(Rate / 4, Rate / 2, 0)]).Length);
        Assert.Same(x, TimeStretch.Apply(x, Rate, [new StretchPiece(0, 100, 100)]));
        Assert.Throws<ArgumentException>(() => TimeStretch.Apply(x, Rate, [new StretchPiece(100, 200, 50), new StretchPiece(150, 300, 50)]));
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(0.5)]
    [InlineData(2.0)]
    public void Pieces_OfZeroLengthAreNotHeard(double speed)
    {
        // Silence, an 80 ms burst set to length 0 (a phoneme deleted in the editor), silence. WSOLA's frames reach
        // past where they are read: skipped only in the time map, 10 ms of the burst was left at full level (31 ms
        // at speed 0.5).
        int around = (int)(0.3 * Rate), cut = around + (int)(0.08 * Rate);
        var x = new float[around].Concat(Tone(1000, 0.08)).Concat(new float[around]).ToArray();
        int side = (int)Math.Round(around / speed);
        var y = TimeStretch.Apply(x, Rate, [new StretchPiece(0, around, side), new StretchPiece(around, cut, 0), new StretchPiece(cut, x.Length, side)]);
        Assert.Equal(2 * side, y.Length);
        Assert.True(y.Max(Math.Abs) < 1e-3, $"peak {y.Max(Math.Abs)}");
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(0.8)]
    [InlineData(1.25)]
    public void Pieces_OfZeroLengthJoinTheirNeighboursWithoutAClick(double speed)
    {
        // 180 Hz, a 1 kHz burst taken out, 220 Hz at another phase.
        var a = Tone(180, 0.5);
        var b = Tone(1000, 0.08);
        var c = Tone(220, 0.5, 2.0);
        var x = a.Concat(b).Concat(c).ToArray();
        int cut = a.Length + b.Length;
        var y = TimeStretch.Apply(x, Rate,
            [new StretchPiece(0, a.Length, (int)Math.Round(a.Length / speed)), new StretchPiece(a.Length, cut, 0), new StretchPiece(cut, x.Length, (int)Math.Round(c.Length / speed))]);
        Assert.Equal((int)Math.Round(a.Length / speed) + (int)Math.Round(c.Length / speed), y.Length);
        // Nothing of the burst (it was 1e-2 to 0.9 before the cut was taken out of the signal) ...
        Assert.True(Power(y, 1000) < 1e-3 && Power(y, 180) > 100, $"1 kHz {Power(y, 1000)}, 180 Hz {Power(y, 180)}");
        // ... and no step at the join larger than the tones' own (0.5 × 2π × 220 / 24000 = 0.029; 0.095 to 0.34 before).
        double step = 0;
        for (int i = Rate / 20; i < y.Length - Rate / 20; i++) step = Math.Max(step, Math.Abs(y[i] - y[i - 1]));
        Assert.InRange(step, 0, 0.035);
    }
}
