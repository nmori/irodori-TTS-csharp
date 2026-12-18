using IrodoriTts.Audio;

namespace IrodoriTts.Tests;

public class TimeStretchTests
{
    private const int Rate = 24000;

    private static float[] Tone(double hz, double seconds) =>
        Enumerable.Range(0, (int)(seconds * Rate)).Select(i => (float)(0.5 * Math.Sin(2 * Math.PI * hz * i / Rate))).ToArray();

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
}
