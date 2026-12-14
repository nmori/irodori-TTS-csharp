using System.Text.RegularExpressions;
using IrodoriTts.Model;
using TorchSharp;
using static TorchSharp.torch;

namespace IrodoriTts.Tests;

/// <summary><see cref="Linear.UseCpuInt8(bool)"/>: the int8 path against the float32 one.</summary>
public class Int8LinearTests
{
    private static Linear Layer(long inF, long outF, bool bias, int seed)
    {
        torch.manual_seed(seed);
        return new Linear(inF, outF, hasBias: bias);
    }

    private static double Snr(Tensor reference, Tensor got)
    {
        double signal = reference.square().sum().item<float>();
        double error = (reference - got).square().sum().item<float>();
        return 10 * Math.Log10(signal / error);
    }

    [Theory]
    [InlineData(false, 30)]
    [InlineData(true, 36)]  // the weights' rounding is then most of the error
    public void StaysCloseToTheFloatLayer(bool twoPlanes, double minSnr)
    {
        Assert.SkipUnless(Linear.CpuInt8Supported, "This CPU has no AVX-VNNI.");
        using var _ = torch.NewDisposeScope();
        var layer = Layer(256, 96, bias: true, seed: 1);
        torch.manual_seed(2);
        // (batch, frames, features) with a few large values per row, as the activations of a transformer have.
        var x = torch.randn(2, 37, 256);
        x[TensorIndex.Colon, TensorIndex.Colon, 5] *= 8;
        Tensor expected;
        using (torch.no_grad()) expected = layer.forward(x).clone();
        Assert.True(layer.UseCpuInt8(twoPlanes));
        Assert.True(layer.CpuInt8);
        Assert.Null(layer.Weight);
        Tensor got;
        using (torch.no_grad()) got = layer.forward(x);
        Assert.Equal(expected.shape, got.shape);
        Assert.True(Snr(expected, got) > minSnr, $"SNR {Snr(expected, got):F1} dB");
    }

    [Fact]
    public void TakesAnInt8CheckpointsValuesAsTheyAre()
    {
        Assert.SkipUnless(Linear.CpuInt8Supported, "This CPU has no AVX-VNNI.");
        using var _ = torch.NewDisposeScope();
        var layer = Layer(128, 48, bias: false, seed: 3);
        torch.manual_seed(4);
        var q = torch.randint(-127, 128, new long[] { 48, 128 }).to(ScalarType.Int8);
        var scale = (torch.rand(48, 1) * 0.01 + 0.001).to(ScalarType.Float32);
        layer.SetQuantizedWeight(WeightFormat.Int8, q, scale);
        var x = torch.randn(10, 128);
        Tensor expected;
        using (torch.no_grad()) expected = layer.forward(x).clone();
        Assert.True(layer.UseCpuInt8(twoPlanes: true));
        Tensor got;
        using (torch.no_grad()) got = layer.forward(x);
        // Only the inputs are rounded (to about 16 bits with two planes): the weights are the checkpoint's own.
        Assert.True(Snr(expected, got) > 60, $"SNR {Snr(expected, got):F1} dB");
    }

    [Fact]
    public void KeepsBiasAndLora()
    {
        Assert.SkipUnless(Linear.CpuInt8Supported, "This CPU has no AVX-VNNI.");
        using var _ = torch.NewDisposeScope();
        var layer = Layer(64, 32, bias: true, seed: 5);
        torch.manual_seed(6);
        var a = torch.randn(4, 64) * 0.1;
        var b = torch.randn(32, 4) * 0.1;
        layer.SetLora(a, b, 2.0);
        // A non-contiguous input: every other frame.
        var x = torch.randn(9, 64)[TensorIndex.Slice(0, null, 2)];
        Tensor expected;
        using (torch.no_grad()) expected = layer.forward(x).clone();
        layer.UseCpuInt8();
        Tensor got;
        using (torch.no_grad()) got = layer.forward(x);
        Assert.True(Snr(expected, got) > 30, $"SNR {Snr(expected, got):F1} dB");
    }

    [Fact]
    public void RejectsInputsThatAreNotRowsOfItsInputSize()
    {
        Assert.SkipUnless(Linear.CpuInt8Supported, "This CPU has no AVX2.");
        using var _ = torch.NewDisposeScope();
        var layer = Layer(64, 32, bias: false, seed: 8);
        Assert.True(layer.UseCpuInt8());
        using var g = torch.no_grad();
        Assert.Throws<ArgumentException>(() => layer.forward(torch.randn(5, 63)));
        Assert.Throws<ArgumentException>(() => layer.forward(torch.randn(64, 5)));
        Assert.Throws<ArgumentException>(() => layer.forward(torch.tensor(1f)));
        Assert.Equal(new long[] { 5, 32 }, layer.forward(torch.randn(5, 64)).shape);
    }

    [Fact]
    public void LeavesSizesTheKernelDoesNotTakeInFloat()
    {
        using var _ = torch.NewDisposeScope();
        var layer = Layer(40, 32, bias: false, seed: 7);  // 40 inputs: not a multiple of 32
        Assert.False(layer.UseCpuInt8());
        Assert.False(layer.CpuInt8);
        Assert.NotNull(layer.Weight);
    }

    [Fact]
    public void PicksTheDiffusionBlocksLayersByName()
    {
        string[] taken = ["blocks.0.attention.wq", "blocks.11.attention.gate", "blocks.3.mlp.w2"];
        string[] left = ["blocks.0.attention.wk_text", "blocks.0.attention_adaln.shift_down", "speaker_encoder.blocks.0.mlp.w1", "in_proj"];
        foreach (var name in taken) Assert.Matches(InferenceRuntime.Int8Layers, name);
        foreach (var name in left) Assert.DoesNotMatch(InferenceRuntime.Int8Layers, name);
        Assert.Matches(InferenceRuntime.Int8TwoPlaneLayers, "blocks.3.mlp.w2");
        Assert.DoesNotMatch(InferenceRuntime.Int8TwoPlaneLayers, "blocks.3.mlp.w1");
    }
}
