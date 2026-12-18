using IrodoriTts.Model;
using TorchSharp;
using static TorchSharp.torch;

namespace IrodoriTts.Tests;

/// <summary>The speaker blend of VOICEVOX's morphing, on tensors (torch runtimes) and on arrays (ONNX).</summary>
public class SpeakerMorphingTests
{
    private const int Dim = 6;

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.3)]
    [InlineData(0.5)]
    [InlineData(1.0)]
    public void TheArrayBlendIsTheTensorBlend(double rate)
    {
        using var scope = NewDisposeScope();
        var gen = new Generator(5);
        var stateA = rand(1, 9, Dim, generator: gen);
        var stateB = rand(1, 14, Dim, generator: gen);
        // A ends in two masked tokens, which neither blend reads.
        var maskA = tensor(Enumerable.Range(0, 9).Select(i => i < 7).ToArray()).reshape(1, 9);
        var maskB = ones(1, 14, dtype: ScalarType.Bool);

        var (state, mask) = SpeakerMorphing.Blend(stateA, maskA, stateB, maskB, rate, batch: 2);
        var (array, tokens) = SpeakerMorphing.Blend(Floats(stateA), Bools(maskA), Floats(stateB), Bools(maskB), Dim, rate);

        int expected = 1 + (int)Math.Round((1 - rate) * 6 + rate * 13);
        Assert.Equal(new long[] { 2, expected, Dim }, state.shape);
        Assert.True(mask.all().item<bool>());
        Assert.Equal(expected, tokens);
        var first = state[0].data<float>().ToArray();
        for (int i = 0; i < array.Length; i++) Assert.Equal(first[i], array[i], 1e-5f);
    }

    [Fact]
    public void TheEndsAreTheTwoSpeakers()
    {
        using var scope = NewDisposeScope();
        var gen = new Generator(7);
        var a = rand(1, 5, Dim, generator: gen);
        var b = rand(1, 8, Dim, generator: gen);
        var all5 = ones(1, 5, dtype: ScalarType.Bool);
        var all8 = ones(1, 8, dtype: ScalarType.Bool);
        Assert.True(SpeakerMorphing.Blend(a, all5, b, all8, 0, 1).State.equal(a).all().item<bool>());
        Assert.True(SpeakerMorphing.Blend(a, all5, b, all8, 1, 1).State.equal(b).all().item<bool>());
        Assert.Throws<ArgumentException>(() => SpeakerMorphing.Blend(a, all5, b, all8, 1.5, 1));
    }

    private static float[] Floats(Tensor t) => t.contiguous().data<float>().ToArray();

    private static bool[] Bools(Tensor t) => t.contiguous().data<bool>().ToArray();
}
