using IrodoriTts.Codec;
using TorchSharp;

namespace IrodoriTts.Tests;

/// <summary>The int8 decoder's kernels and its distance from the float32 decoder.</summary>
[Collection(HeavyModelCollection.Name)]
public class Int8CodecTests
{
    private static float[] Random(int n, int seed, float scale = 1f)
    {
        var rng = new System.Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();
    }

    private static QuantizedRows Rows(float[] x, int channels, int length, int planes = 1)
    {
        var q = new QuantizedRows();
        q.Reset(channels, length, planes);
        var residual = new float[channels];
        for (int t = 0; t < length; t++)
        {
            var row = x.AsSpan(t * channels, channels);
            q.SetRow(t, row, row.ToArray().Max(MathF.Abs), residual);
        }
        return q;
    }

    // 50 output rows: 8 tiles of 6 and 2 rows left for the one-row tile.
    [Theory]
    [InlineData(Int8Kernel.AvxVnni, false, 1)]
    [InlineData(Int8Kernel.AvxVnni, true, 1)]
    [InlineData(Int8Kernel.AvxVnni, true, 2)]
    [InlineData(Int8Kernel.Avx2, false, 1)]
    [InlineData(Int8Kernel.Avx2, true, 1)]
    [InlineData(Int8Kernel.Avx2, true, 2)]
    public void VectorTilesMatchThePlainKernelBitForBit(Int8Kernel kernel, bool accumulate, int planes)
    {
        Assert.SkipUnless(Int8Conv1d.IsSupported(kernel), $"This CPU has no {kernel}.");
        int ci = 64, co = 32, k = 7, dil = 3, len = 50;
        var conv = new Int8Conv1d(Random(co * ci * k, 1, 0.1f), Random(co, 2), co, ci, k, dil, 3 * dil, 3 * dil);
        var x = Rows(Random(len * ci, 3), ci, len, planes);
        var start = Random(len * co, 4);
        var simd = (float[])start.Clone();
        var plain = (float[])start.Clone();
        conv.Run(x, simd, 0, accumulate, kernel);
        conv.Run(x, plain, 0, accumulate, Int8Kernel.Plain);
        Assert.Equal(plain, simd);
    }

    // The AVX2 kernel's 16-bit pair sums are at their largest with weights of -128 (int8 checkpoints) and inputs
    // of ±127; a layer as wide as the DiT's (1280 inputs) sums many of them.
    [Theory]
    [InlineData(Int8Kernel.AvxVnni)]
    [InlineData(Int8Kernel.Avx2)]
    public void VectorTilesMatchThePlainKernelAtTheExtremes(Int8Kernel kernel)
    {
        Assert.SkipUnless(Int8Conv1d.IsSupported(kernel), $"This CPU has no {kernel}.");
        int ci = 1280, co = 48, len = 20;
        var w = new sbyte[co * ci];
        var rng = new System.Random(9);
        for (int i = 0; i < w.Length; i++) w[i] = (sbyte)(i % 3 == 0 ? -128 : i % 3 == 1 ? 127 : rng.Next(-128, 128));
        var conv = new Int8Conv1d(w, Random(co, 10, 0.01f), Random(co, 11), co, ci);
        var xf = new float[len * ci];
        for (int i = 0; i < xf.Length; i++) xf[i] = (i / ci) % 2 == 0 ? (i % 2 == 0 ? 1 : -1) : (i % 5 == 0 ? -1 : 1);
        var x = Rows(xf, ci, len);
        var simd = new float[len * co];
        var plain = new float[len * co];
        conv.Run(x, simd, 0, accumulate: false, kernel);
        conv.Run(x, plain, 0, accumulate: false, Int8Kernel.Plain);
        Assert.Equal(plain, simd);
    }

    [Fact]
    public void KernelSelectionPicksTheFastestKernelThatPassesItsSelfTest()
    {
        foreach (var kernel in new[] { Int8Kernel.AvxVnni, Int8Kernel.Avx2 })
        {
            Assert.Equal(Int8Conv1d.IsSupported(kernel), Int8Conv1d.SelfTest(kernel));
        }
        var expected = Environment.GetEnvironmentVariable("IRODORI_INT8_KERNEL") is { Length: > 0 } ? Int8Conv1d.SimdKernel
            : Int8Conv1d.IsSupported(Int8Kernel.AvxVnni) ? Int8Kernel.AvxVnni
            : Int8Conv1d.IsSupported(Int8Kernel.Avx2) ? Int8Kernel.Avx2 : Int8Kernel.Plain;
        Assert.Equal(expected, Int8Conv1d.SimdKernel);
    }

    [Fact]
    public void SinSquaredStaysCloseToTheDoublePrecisionValue()
    {
        var rng = new System.Random(12);
        foreach (var (limit, tolerance) in new[] { (1e4, 5e-7), (1e5, 1e-4) })
        {
            for (int i = 0; i < 200_000; i++)
            {
                float t = (float)((rng.NextDouble() * 2 - 1) * limit);
                float got = Int8Decoder.SinSquared(System.Runtime.Intrinsics.Vector256.Create(t))[3];
                double want = Math.Sin(t) * Math.Sin(t);
                Assert.True(Math.Abs(got - want) < tolerance, $"t={t}: {got} against {want}");
            }
        }
        foreach (float t in new[] { 1e7f, -3e9f, float.MaxValue })
        {
            float got = Int8Decoder.SinSquared(System.Runtime.Intrinsics.Vector256.Create(t))[0];
            Assert.InRange(got, 0f, 1f);
        }
    }

    [Theory]
    [InlineData(1, 35)]
    [InlineData(2, 40)]  // the weights' rounding is then most of the error
    public void PlainKernelStaysCloseToTheFloatConvolution(int planes, double minSnr)
    {
        int ci = 64, co = 32, k = 7, dil = 2, len = 40, pad = 3 * dil;
        var w = Random(co * ci * k, 5, 0.1f);
        var bias = Random(co, 6, 0.1f);
        var xf = Random(len * ci, 7);
        var conv = new Int8Conv1d(w, bias, co, ci, k, dil, pad, pad);
        var got = new float[len * co];
        conv.Run(Rows(xf, ci, len, planes), got, 0, accumulate: false, plain: true);
        double signal = 0, error = 0;
        for (int t = 0; t < len; t++)
        {
            for (int o = 0; o < co; o++)
            {
                double r = bias[o];
                for (int tap = 0; tap < k; tap++)
                {
                    int s = t - pad + tap * dil;
                    if (s < 0 || s >= len) continue;
                    for (int c = 0; c < ci; c++) r += w[(o * ci + c) * k + tap] * xf[s * ci + c];
                }
                signal += r * r;
                error += (r - got[t * co + o]) * (r - got[t * co + o]);
            }
        }
        double snr = 10 * Math.Log10(signal / error);
        Assert.True(snr > minSnr, $"SNR {snr:F1} dB");
    }

    [Fact]
    public unsafe void VectorQuantizationMatchesTheScalarRounding()
    {
        // 32 values through the vector path, 8 through the scalar tail; halves land on ties (round to even).
        var v = Random(40, 8, 3f);
        v[0] = 0.5f * 3f / 127f;
        v[1] = 1.5f * 3f / 127f;
        float max = v.Max(MathF.Abs);
        var got = new byte[40];
        float scale;
        fixed (byte* p = got) QuantizedRows.QuantizeRow(v, max, p, out scale);
        Assert.Equal(max / 127f, scale);
        var want = v.Select(x => (byte)((int)MathF.Round(x * (127f / max)) + 128)).ToArray();
        Assert.Equal(want, got);
    }

    [Fact]
    public void Int8DecoderFindsTheLayersByTheirNames()
    {
        Assert.SkipUnless(Int8Conv1d.Accelerated, "This CPU has no AVX2.");
        using var _ = torch.NewDisposeScope();
        // A small DACVAE with random weights: two upsampling blocks of stride 2 (hop 4).
        var model = new DacVaeModel(new DacVaeConfig
        {
            EncoderDim = 8, EncoderRates = [2, 2], LatentDim = 64, DecoderDim = 128, DecoderRates = [2, 2], CodebookDim = 32,
        });
        torch.manual_seed(9);
        using (torch.no_grad())
        {
            foreach (var (name, p) in model.named_parameters())
            {
                if (name.EndsWith("weight_v")) p.copy_(torch.randn(p.shape));
                else if (name.EndsWith("bias")) p.copy_(torch.randn(p.shape) * 0.1);
                else if (name.EndsWith("alpha")) p.copy_(torch.rand(p.shape) + 0.5);
            }
        }
        var decoder = Int8Decoder.FromModel(model);
        Assert.Equal(4, decoder.HopLength);
        Assert.Equal(32, decoder.LatentDim);
        int frames = 30;
        var latent = torch.randn(1, frames, 32);
        torch.Tensor reference;
        using (torch.no_grad()) reference = model.Decode(latent.transpose(1, 2)).reshape(-1);
        var got = torch.tensor(decoder.Decode(latent.contiguous().data<float>().ToArray(), frames));
        Assert.Equal(reference.shape, got.shape);
        double snr = 10 * Math.Log10(reference.pow(2).sum().item<float>() / (reference - got).pow(2).sum().item<float>());
        // 19 dB: random weights pass the 8-bit rounding on with less margin than trained ones. A layer taken from the
        // wrong place, or in the wrong layout, leaves nothing in common (about 0 dB).
        Assert.True(snr > 15, $"SNR {snr:F1} dB");
        // A thread limit (ONNX Runtime's intra-op count) changes how the work is cut, not the result.
        decoder.MaxThreads = 1;
        Assert.Equal(got.data<float>().ToArray(), decoder.Decode(latent.contiguous().data<float>().ToArray(), frames));
    }

    [Theory]
    [InlineData("decoder.model.1.block.0.alpha")]
    [InlineData("decoder.model.2.block.4.block.2.alpha")]
    [InlineData("decoder.wm_model.encoder_block.pre.0.alpha")]
    public void Int8DecoderRejectsAlphasThatDoNotMatchTheChannels(string key)
    {
        using var _ = torch.NewDisposeScope();
        var model = new DacVaeModel(new DacVaeConfig
        {
            EncoderDim = 8, EncoderRates = [2, 2], LatentDim = 64, DecoderDim = 128, DecoderRates = [2, 2], CodebookDim = 32,
        });
        var weights = new Dictionary<string, (float[] Data, long[] Shape)>(StringComparer.Ordinal);
        foreach (var (name, module) in model.named_modules())
        {
            switch (module)
            {
                case NormConvBase conv:
                    var w = conv.WeightCpu(out var shape);
                    weights[name + ".weight"] = (w, shape);
                    weights[name + ".bias"] = (conv.BiasCpu(), [shape[0]]);
                    break;
                case Snake1d snake:
                    var a = snake.AlphaCpu();
                    weights[name + ".alpha"] = (a, [a.Length]);
                    break;
            }
        }
        Int8Decoder.WeightSource source = (string k, out long[] shape) =>
        {
            var (data, s) = weights[k];
            shape = s;
            return data;
        };
        Assert.Equal(4, new Int8Decoder(source).HopLength);  // the weights as they are load
        weights[key] = ([1f], [1]);   // one α for a layer of many channels
        var e = Assert.Throws<InvalidDataException>(() => new Int8Decoder(source));
        Assert.Contains(key, e.Message);
    }

    [Fact]
    public void Int8DecoderStaysCloseToTheFloatDecoder()
    {
        var weights = Environment.GetEnvironmentVariable("IRODORI_TEST_CODEC");
        Assert.SkipWhen(string.IsNullOrEmpty(weights) || !File.Exists(weights), "Set IRODORI_TEST_CODEC to a DACVAE weights.pth.");
        Assert.SkipUnless(Int8Conv1d.Accelerated, "This CPU has no AVX2.");

        using var codec = DacVaeCodec.Load(weights!, torch.CPU);
        codec.DecodeChunkFrames = 0;
        // A latent of speech-like statistics: a tone encoded by the codec itself.
        var tone = Enumerable.Range(0, 48000 * 3).Select(i => 0.3f * MathF.Sin(2 * MathF.PI * 220 * i / 48000f)
            * (1 + 0.5f * MathF.Sin(2 * MathF.PI * 3 * i / 48000f))).ToArray();
        using var latent = codec.EncodeWaveform(tone, 48000, -16.0, ensureMax: true);
        using var reference = codec.DecodeLatent(latent, TestContext.Current.CancellationToken);
        Assert.True(codec.UseInt8Decoder());
        using var got = codec.DecodeLatent(latent, TestContext.Current.CancellationToken);
        Assert.Equal(reference.shape, got.shape);
        double snr = 10 * Math.Log10(reference.pow(2).sum().item<float>() / (reference - got).pow(2).sum().item<float>());
        // 32 dB on a recorded voice (2026-12-14).
        Assert.True(snr > 20, $"SNR {snr:F1} dB");
    }
}
