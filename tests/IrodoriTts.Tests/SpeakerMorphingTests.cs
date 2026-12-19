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

    [Theory]
    [InlineData(1, 8, 0.0)]
    [InlineData(1, 8, 0.05)]
    [InlineData(1, 8, 0.5)]
    [InlineData(1, 8, 1.0)]
    [InlineData(8, 1, 0.5)]
    [InlineData(1, 1, 0.0)]
    [InlineData(1, 1, 0.4)]
    [InlineData(1, 1, 1.0)]
    public void OneTokenConditions_Morph(int tokensA, int tokensB, double rate)
    {
        // A one-token speaker embedding is the mean alone, which stands in for its patches.
        using var scope = NewDisposeScope();
        var gen = new Generator(11);
        var a = rand(1, tokensA, Dim, generator: gen);
        var b = rand(1, tokensB, Dim, generator: gen);
        var maskA = ones(1, tokensA, dtype: ScalarType.Bool);
        var maskB = ones(1, tokensB, dtype: ScalarType.Bool);

        var (state, _) = SpeakerMorphing.Blend(a, maskA, b, maskB, rate, batch: 1);
        var (array, tokens) = SpeakerMorphing.Blend(Floats(a), Bools(maskA), Floats(b), Bools(maskB), Dim, rate);

        int expected = 1 + (int)Math.Round((1 - rate) * (tokensA - 1) + rate * (tokensB - 1));
        Assert.Equal(new long[] { 1, expected, Dim }, state.shape);
        Assert.Equal(expected, tokens);
        var first = state[0].data<float>().ToArray();
        for (int i = 0; i < array.Length; i++) Assert.Equal(first[i], array[i], 1e-5f);
        // The means mix as ever.
        for (int k = 0; k < Dim; k++)
            Assert.Equal((1 - rate) * a[0, 0, k].item<float>() + rate * b[0, 0, k].item<float>(), array[k], 1e-5);
        if (rate == 0) Assert.True(state.equal(a).all().item<bool>());
        if (rate == 1) Assert.True(state.equal(b).all().item<bool>());
        if (tokensA == 1 && tokensB > 1 && expected > 1)
        {
            // A's patches are its mean: the blend's patches are between it and B's (stretched).
            var stretched = SpeakerMorphing.Blend(a, maskA, b, maskB, 1, 1).State[0, TensorIndex.Slice(1)];
            var meanA = a[0, 0];
            Assert.True(state[0, 1].allclose(meanA * (1 - rate) + stretched[0] * rate, atol: 1e-5));
        }
    }

    [Fact]
    public void AnEmptyCondition_IsRefused()
    {
        using var scope = NewDisposeScope();
        var a = rand(1, 3, Dim);
        var none = zeros(1, 3, dtype: ScalarType.Bool);
        var all = ones(1, 3, dtype: ScalarType.Bool);
        Assert.Throws<ArgumentException>(() => SpeakerMorphing.Blend(a, none, a, all, 0.5, 1));
        Assert.Throws<ArgumentException>(() => SpeakerMorphing.Blend(Floats(a), Bools(all), Floats(a), Bools(none), Dim, 0.5));
    }

    private static float[] Floats(Tensor t) => t.contiguous().data<float>().ToArray();

    private static bool[] Bools(Tensor t) => t.contiguous().data<bool>().ToArray();
}
