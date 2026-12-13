using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace IrodoriTts.Codec;

/// <summary>
/// The DACVAE decoder (latent → 48 kHz waveform) on the CPU with int8 convolutions (<see cref="Int8Conv1d"/>),
/// channel-last and without LibTorch. Each Snake is computed together with the quantization of the next
/// convolution's input, and each residual unit's sum is added by its last convolution, so a layer's activations
/// pass through memory a few times rather than once per operation.
/// </summary>
/// <remarks>
/// On a Core i7-13700H (AVX-VNNI, 14 threads) LibTorch spent 85% of the float32 decode in its convolutions, at
/// 130 to 380 GFLOPS against 455 for a large float32 matrix product; the int8 tiles of one convolution ran at 1.3
/// to 1.6 T integer operations a second (2026-12-14). The audio differs from the float32 decoder's by the rounding
/// of each convolution's weights and inputs to 8 bits.
/// Not thread-safe: one decode at a time (as <see cref="DacVaeCodec"/>).
/// </remarks>
internal sealed class Int8Decoder
{
    private readonly int _latentDim, _hop;
    private readonly Int8Conv1d _outProj, _input;
    private readonly Block[] _blocks;
    private readonly Snake _outSnake;
    private readonly float[] _outWeight; // [tap][channel]
    private readonly float _outBias;
    private readonly int _outChannels, _outKernel;

    // Reused across calls, grown to the longest pass so far.
    private float[] _x = [], _y = [];
    private readonly QuantizedRows _q = new();

    /// <summary>Use the plain (non-VNNI) kernels: the reference in tests.</summary>
    public bool Plain { get; set; }

    private sealed record Snake(float[] Alpha, float[] InvAlpha);
    private sealed record Unit(Snake Snake1, Int8Conv1d Conv1, Snake Snake2, Int8Conv1d Conv2);
    private sealed record Block(Snake Snake, Int8Conv1d Upsample, int Stride, int OutChannels, int Crop, Unit[] Units);

    public Int8Decoder(DacVaeModel model)
    {
        _latentDim = model.Config.CodebookDim;
        _hop = model.Config.HopLength;
        _outProj = Conv(model.Bottleneck.OutProjConv);
        var (input, blocks) = model.DecoderModule.Layers;
        _input = Conv(input);
        _blocks = blocks.Select(b =>
        {
            var up = b.Upsample;
            var w = up.WeightCpu(out var shape); // [in][out][2s]
            int cin = (int)shape[0], cout = (int)shape[1], s = up.Stride;
            if (shape[2] != 2 * s) throw new NotSupportedException($"Unexpected upsampling kernel {shape[2]} for stride {s}.");
            return new Block(SnakeOf(b.Snake), Polyphase(w, up.BiasCpu(), cin, cout, s), s, cout, up.Padding,
                b.Units.Select(u =>
                {
                    var (s1, c1, s2, c2) = u.Parts;
                    return new Unit(SnakeOf(s1), Conv(c1), SnakeOf(s2), Conv(c2));
                }).ToArray());
        }).ToArray();
        foreach (var b in _blocks)
        {
            // Rows (n + 1) * s - 2 * crop must be n * s for the frames to line up with the hop.
            if (2 * b.Crop != b.Stride) throw new NotSupportedException($"Unexpected upsampling padding {b.Crop} for stride {b.Stride}.");
        }
        var (outSnake, outConv) = model.DecoderModule.Output.Parts;
        _outSnake = SnakeOf(outSnake);
        var ow = outConv.WeightCpu(out var oshape); // [1][C][k]
        if (oshape[0] != 1) throw new NotSupportedException("Expected a mono output convolution.");
        _outChannels = (int)oshape[1];
        _outKernel = (int)oshape[2];
        if (outConv.Padding * 2 != _outKernel - 1 || outConv.Dilation != 1) throw new NotSupportedException("Unexpected output convolution.");
        _outWeight = new float[_outKernel * _outChannels];
        for (int k = 0; k < _outKernel; k++)
            for (int c = 0; c < _outChannels; c++) _outWeight[k * _outChannels + c] = ow[c * _outKernel + k];
        _outBias = outConv.BiasCpu()[0];
    }

    /// <summary>Bytes held by the packed weights.</summary>
    public long WeightBytes =>
        _outProj.Bytes + _input.Bytes + _blocks.Sum(b => b.Upsample.Bytes + b.Units.Sum(u => u.Conv1.Bytes + u.Conv2.Bytes));

    private static Snake SnakeOf(Snake1d s)
    {
        var a = s.AlphaCpu();
        return new Snake(a, a.Select(v => (float)(1.0 / (v + 1e-9))).ToArray());
    }

    private static Int8Conv1d Conv(NormConv1d c)
    {
        var w = c.WeightCpu(out var shape); // [out][in][k]
        if (c.Stride != 1) throw new NotSupportedException("Strided convolutions are not used by the decoder.");
        int k = (int)shape[2];
        return new Int8Conv1d(w, c.BiasCpu(), (int)shape[0], (int)shape[1], k, c.Dilation, c.Padding, c.Padding);
    }

    /// <summary>
    /// ConvTranspose1d(stride s, kernel 2s) as a 2-tap convolution with s * C_out output channels: output frame
    /// q * s + r (before the crop) is <c>W[:, :, r]ᵀ x[q] + W[:, :, r + s]ᵀ x[q - 1]</c>. Channel-last, the s * C_out
    /// values of row q are the C_out values of frames q * s ... q * s + s - 1, so no reordering is needed.
    /// </summary>
    private static Int8Conv1d Polyphase(float[] w, float[] bias, int cin, int cout, int s)
    {
        int k2 = 2 * s;
        var wc = new float[s * cout * cin * 2]; // [(r, co)][ci][tap]
        for (int r = 0; r < s; r++)
            for (int co = 0; co < cout; co++)
                for (int ci = 0; ci < cin; ci++)
                {
                    int o = ((r * cout + co) * cin + ci) * 2;
                    wc[o] = w[(ci * cout + co) * k2 + r + s];  // tap on x[q - 1]
                    wc[o + 1] = w[(ci * cout + co) * k2 + r];  // tap on x[q]
                }
        var b = new float[s * cout];
        for (int r = 0; r < s; r++) bias.CopyTo(b, r * cout);
        return new Int8Conv1d(wc, b, s * cout, cin, 2, 1, 1, 1);
    }

    /// <summary>Latent frames (frames × latent dim, row-major) → frames × hop samples.</summary>
    public float[] Decode(ReadOnlySpan<float> latent, int frames)
    {
        if (latent.Length != frames * _latentDim) throw new ArgumentException("Latent size does not match the frame count.");
        // Input projection and input convolution, at the latent frame rate.
        _q.Reset(_latentDim, frames);
        for (int t = 0; t < frames; t++) _q.SetRow(t, latent.Slice(t * _latentDim, _latentDim));
        Ensure(ref _y, (long)frames * _outProj.OutChannels);
        _outProj.Run(_q, _y, 0, accumulate: false, Plain);
        QuantizeRows(_y, 0, frames, _outProj.OutChannels, null);
        Ensure(ref _x, (long)frames * _input.OutChannels);
        _input.Run(_q, _x, 0, accumulate: false, Plain);

        long xRow = 0;
        int length = frames, channels = _input.OutChannels;
        foreach (var b in _blocks)
        {
            // The last block's inputs in two planes (about 16 bits): rounded to 8 bits, its noise rose 3.7 to 7 dB
            // above the float32 decoder's in 16-20 kHz, where speech has little energy; in two planes it stays
            // within 0.2 dB (simulated in PyTorch on four recordings, 2026-12-14). The other blocks did not matter.
            int planes = ReferenceEquals(b, _blocks[^1]) ? 2 : 1;
            QuantizeRows(_x, xRow, length, channels, b.Snake, planes);
            int rows = b.Upsample.OutputLength(length); // n + 1 rows of s * C_out
            Ensure(ref _y, (long)rows * b.Upsample.OutChannels);
            b.Upsample.Run(_q, _y, 0, accumulate: false, Plain);
            (_x, _y) = (_y, _x);
            xRow = b.Crop;
            length *= b.Stride;
            channels = b.OutChannels;
            Ensure(ref _y, (long)length * channels);
            foreach (var u in b.Units)
            {
                QuantizeRows(_x, xRow, length, channels, u.Snake1, planes);
                u.Conv1.Run(_q, _y, 0, accumulate: false, Plain);
                QuantizeRows(_y, 0, length, channels, u.Snake2, planes);
                u.Conv2.Run(_q, _x, xRow, accumulate: true, Plain);
            }
        }
        return Output(_x, xRow, length, channels);
    }

    private static void Ensure(ref float[] buffer, long size)
    {
        if (buffer.LongLength < size) buffer = GC.AllocateUninitializedArray<float>(checked((int)size), pinned: true);
    }

    /// <summary>Rows of <paramref name="src"/> (optionally through a Snake) → <see cref="_q"/>.</summary>
    private unsafe void QuantizeRows(float[] src, long srcRow, int length, int channels, Snake? snake, int planes = 1)
    {
        _q.Reset(channels, length, planes);
        var q = _q;
        const int rowsPerJob = 64;
        fixed (float* s0 = src)
        {
            nint sp = (nint)(s0 + srcRow * channels);
            // Scratch per worker: the Snake's row, then the rounding's residual.
            Parallel.For(0, (length + rowsPerJob - 1) / rowsPerJob, () => new float[2 * channels], (job, _, tmp) =>
            {
                int t1 = Math.Min(length, (job + 1) * rowsPerJob);
                var snaked = tmp.AsSpan(0, channels);
                var residual = tmp.AsSpan(channels, channels);
                for (int t = job * rowsPerJob; t < t1; t++)
                {
                    var row = new ReadOnlySpan<float>((float*)sp + (long)t * channels, channels);
                    if (snake is null)
                    {
                        q.SetRow(t, row, MaxAbs(row), residual);
                    }
                    else
                    {
                        float max = SnakeRow(row, snake, snaked);
                        q.SetRow(t, snaked, max, residual);
                    }
                }
                return tmp;
            }, _ => { });
        }
    }

    private static float MaxAbs(ReadOnlySpan<float> row) => MathF.Abs(System.Numerics.Tensors.TensorPrimitives.MaxMagnitude(row));

    /// <summary>Snake <c>x + sin(αx)² / α</c> of one row into <paramref name="dst"/>; returns its largest magnitude.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe float SnakeRow(ReadOnlySpan<float> row, Snake snake, Span<float> dst)
    {
        int n = row.Length, i = 0;
        var vmax = Vector256<float>.Zero;
        fixed (float* x = row) fixed (float* a = snake.Alpha) fixed (float* inv = snake.InvAlpha) fixed (float* d = dst)
        {
            for (; i + 8 <= n; i += 8)
            {
                var xv = Vector256.Load(x + i);
                var s = Vector256.Sin(Vector256.Load(a + i) * xv);
                var y = xv + Vector256.Load(inv + i) * (s * s);
                y.Store(d + i);
                vmax = Vector256.Max(vmax, Vector256.Abs(y));
            }
            var h = Vector128.Max(vmax.GetLower(), vmax.GetUpper());
            float max = MathF.Max(MathF.Max(h[0], h[1]), MathF.Max(h[2], h[3]));
            for (; i < n; i++)
            {
                float s = MathF.Sin(a[i] * x[i]);
                d[i] = x[i] + inv[i] * (s * s);
                max = MathF.Max(max, MathF.Abs(d[i]));
            }
            return max;
        }
    }

    /// <summary>Snake, the mono output convolution (float32) and tanh.</summary>
    private unsafe float[] Output(float[] src, long srcRow, int length, int channels)
    {
        if (channels != _outChannels) throw new InvalidOperationException("Channel count mismatch at the output.");
        // The Snake of every row into _y, with zero rows around it for the convolution's padding.
        int pad = (_outKernel - 1) / 2;
        Ensure(ref _y, (long)(length + 2 * pad) * channels);
        var snaked = _y;
        Array.Clear(snaked, 0, pad * channels);
        Array.Clear(snaked, (length + pad) * channels, pad * channels);
        var audio = new float[length];
        const int rowsPerJob = 1024;
        fixed (float* s0 = src) fixed (float* y0 = snaked) fixed (float* w0 = _outWeight)
        {
            nint sp = (nint)(s0 + srcRow * channels), yp = (nint)y0, wp = (nint)w0;
            int jobs = (length + rowsPerJob - 1) / rowsPerJob;
            Parallel.For(0, jobs, () => new float[channels], (job, _, tmp) =>
            {
                int t1 = Math.Min(length, (job + 1) * rowsPerJob);
                for (int t = job * rowsPerJob; t < t1; t++)
                {
                    var row = new ReadOnlySpan<float>((float*)sp + (long)t * channels, channels);
                    SnakeRow(row, _outSnake, tmp);
                    tmp.AsSpan().CopyTo(new Span<float>((float*)yp + (long)(t + pad) * channels, channels));
                }
                return tmp;
            }, _ => { });
            Parallel.For(0, jobs, job =>
            {
                int t1 = Math.Min(length, (job + 1) * rowsPerJob);
                for (int t = job * rowsPerJob; t < t1; t++)
                {
                    // Taps t - pad ... t + pad of the padded rows: one contiguous block of kernel * channels floats.
                    var window = new ReadOnlySpan<float>((float*)yp + (long)t * channels, _outKernel * channels);
                    float v = _outBias + System.Numerics.Tensors.TensorPrimitives.Dot(window, new ReadOnlySpan<float>((float*)wp, _outKernel * channels));
                    audio[t] = MathF.Tanh(v);
                }
            });
        }
        return audio;
    }
}
