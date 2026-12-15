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
public sealed class Int8Decoder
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

    /// <summary>Use the plain (non-vector) kernels: the reference in tests.</summary>
    internal bool Plain { get; set; }

    /// <summary>
    /// Whether this CPU runs the decoder at speed (it has AVX2 or AVX-VNNI: <see cref="Int8Conv1d.SimdKernel"/>).
    /// Without them the plain kernels give the same result, far slower than LibTorch's or ONNX Runtime's float32
    /// decoder.
    /// </summary>
    public static bool Supported => Int8Conv1d.Accelerated;

    /// <summary>
    /// The int8 kernel this process uses (for the decoder and the DiT's int8 linear layers), with the reason when it
    /// is below what the CPU reports (<c>IRODORI_INT8_KERNEL</c>, or a kernel that failed its self-test).
    /// </summary>
    public static string KernelDescription =>
        Int8Conv1d.SimdKernelNote is { } note ? $"{Int8Conv1d.SimdKernel} ({note})" : Int8Conv1d.SimdKernel.ToString();

    private ParallelOptions _parallel = new();

    /// <summary>The most threads a decode uses (ONNX Runtime's intra-op thread count, say); 0 or less: all cores.</summary>
    public int MaxThreads
    {
        get => Math.Max(0, _parallel.MaxDegreeOfParallelism);
        set => _parallel = new ParallelOptions { MaxDegreeOfParallelism = value > 0 ? value : -1 };
    }

    private sealed record Snake(float[] Alpha, float[] InvAlpha);
    private sealed record Unit(Snake Snake1, Int8Conv1d Conv1, Snake Snake2, Int8Conv1d Conv2);
    private sealed record Block(Snake Snake, Int8Conv1d Upsample, int Stride, int OutChannels, int Crop, Unit[] Units);

    /// <summary>A weight of the decoder by its PyTorch state-dict name, with weight norm already applied.</summary>
    public delegate float[] WeightSource(string key, out long[] shape);

    /// <summary>
    /// The decoder from its weights by their PyTorch names (<c>quantizer.out_proj</c>, <c>decoder.model.*</c>,
    /// <c>decoder.wm_model.encoder_block.pre.0 / .1</c>); the sizes and strides come from their shapes.
    /// </summary>
    public Int8Decoder(WeightSource weights)
    {
        float[] W(string key, out long[] shape) => weights(key, out shape);
        float[] V(string key) => weights(key, out _);
        _outProj = Conv(W("quantizer.out_proj.weight", out var pshape), V("quantizer.out_proj.bias"), pshape, 1);
        _latentDim = (int)pshape[1];
        _input = Conv(W("decoder.model.0.weight", out var ishape), V("decoder.model.0.bias"), ishape, 1);
        Require(_input.InChannels == _outProj.OutChannels, "decoder.model.0", _input.InChannels, _outProj.OutChannels);
        int channels = _input.OutChannels;
        var blocks = new List<Block>();
        for (int i = 1; ; i++)
        {
            string b = $"decoder.model.{i}.block";
            long[] ushape;
            float[] uw;
            try { uw = W($"{b}.1.weight", out ushape); }
            catch (KeyNotFoundException) { break; }
            if (ushape.Length != 3) throw new InvalidDataException($"{b}.1.weight should have 3 dimensions.");
            int cin = (int)ushape[0], cout = (int)ushape[1], s = (int)ushape[2] / 2; // [in][out][2s]
            Require(cin == channels, $"{b}.1", cin, channels);
            if (uw.LongLength != ushape[0] * ushape[1] * ushape[2]) throw new InvalidDataException($"{b}.1.weight does not match its shape.");
            if (ushape[2] != 2 * s || s % 2 != 0)
            {
                throw new NotSupportedException($"Unexpected upsampling kernel {ushape[2]} in decoder block {i}.");
            }
            // The residual units are block.4, .5 and .8 (the others are the watermark path), dilations 1, 3, 9.
            var units = new[] { (4, 1), (5, 3), (8, 9) }.Select(u =>
            {
                string r = $"{b}.{u.Item1}.block";
                var unit = new Unit(
                    SnakeOf(V($"{r}.0.alpha"), cout, $"{r}.0"),
                    Conv(W($"{r}.1.weight", out var c1), V($"{r}.1.bias"), c1, u.Item2),
                    SnakeOf(V($"{r}.2.alpha"), cout, $"{r}.2"),
                    Conv(W($"{r}.3.weight", out var c2), V($"{r}.3.bias"), c2, 1));
                foreach (var (conv, name) in new[] { (unit.Conv1, $"{r}.1"), (unit.Conv2, $"{r}.3") })
                {
                    Require(conv.InChannels == cout, name, conv.InChannels, cout);
                    Require(conv.OutChannels == cout, name, conv.OutChannels, cout);
                }
                return unit;
            }).ToArray();
            // ConvTranspose1d's padding (stride + 1) / 2 crops s / 2 rows on each side for an even stride.
            blocks.Add(new Block(SnakeOf(V($"{b}.0.alpha"), cin, $"{b}.0"), Polyphase(uw, V($"{b}.1.bias"), cin, cout, s), s, cout, s / 2, units));
            channels = cout;
        }
        if (blocks.Count == 0) throw new InvalidDataException("The decoder weights have no upsampling blocks.");
        _blocks = blocks.ToArray();
        _hop = _blocks.Aggregate(1, (h, b) => h * b.Stride);
        const string pre = "decoder.wm_model.encoder_block.pre";
        _outSnake = SnakeOf(V($"{pre}.0.alpha"), channels, $"{pre}.0");
        var ow = W($"{pre}.1.weight", out var oshape); // [1][C][k]
        if (oshape.Length != 3 || oshape[0] != 1 || oshape[2] % 2 != 1) throw new NotSupportedException("Expected a mono output convolution with an odd kernel.");
        Require(oshape[1] == channels, $"{pre}.1", oshape[1], channels);
        if (ow.LongLength != oshape[1] * oshape[2]) throw new InvalidDataException($"{pre}.1.weight does not match its shape.");
        _outChannels = (int)oshape[1];
        _outKernel = (int)oshape[2];
        _outWeight = new float[_outKernel * _outChannels];
        for (int k = 0; k < _outKernel; k++)
            for (int c = 0; c < _outChannels; c++) _outWeight[k * _outChannels + c] = ow[c * _outKernel + k];
        _outBias = V($"{pre}.1.bias")[0];
    }

    /// <summary>The decoder of a loaded codec (its weights read once from the model's modules).</summary>
    internal static Int8Decoder FromModel(DacVaeModel model)
    {
        var weights = new Dictionary<string, (float[] Data, long[] Shape)>(StringComparer.Ordinal);
        foreach (var (name, module) in model.named_modules())
        {
            if (!name.StartsWith("decoder.", StringComparison.Ordinal) && name != "quantizer.out_proj") continue;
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
        return new Int8Decoder((string key, out long[] shape) =>
        {
            var (data, s) = weights[key];
            shape = s;
            return data;
        });
    }

    /// <summary>Hop length: output samples per latent frame.</summary>
    public int HopLength => _hop;

    /// <summary>Latent channels per frame.</summary>
    public int LatentDim => _latentDim;

    /// <summary>Bytes held by the packed weights.</summary>
    public long WeightBytes =>
        _outProj.Bytes + _input.Bytes + _blocks.Sum(b => b.Upsample.Bytes + b.Units.Sum(u => u.Conv1.Bytes + u.Conv2.Bytes));

    /// <summary>
    /// A Snake over <paramref name="channels"/> channels. Its α are read through pointers in the decoder's loops,
    /// so a model whose α do not match the channels is rejected here rather than read past.
    /// </summary>
    private static Snake SnakeOf(float[] alpha, int channels, string name)
    {
        Require(alpha.Length == channels, name + ".alpha", alpha.Length, channels);
        return new(alpha, alpha.Select(v => (float)(1.0 / (v + 1e-9))).ToArray());
    }

    private static void Require(bool consistent, string name, long got, long expected)
    {
        if (!consistent) throw new InvalidDataException($"Decoder weight {name} has {got} channels where {expected} were expected.");
    }

    /// <summary>A stride-1 Conv1d, [out][in][k], padded by (k - 1) * dilation / 2 on each side.</summary>
    private static Int8Conv1d Conv(float[] w, float[] bias, long[] shape, int dilation)
    {
        if (shape.Length != 3 || w.LongLength != shape[0] * shape[1] * shape[2])
            throw new InvalidDataException($"A decoder convolution's weights ({w.LongLength} values) do not match its shape [{string.Join(", ", shape)}].");
        int k = (int)shape[2], pad = (k - 1) * dilation / 2;
        return new Int8Conv1d(w, bias, (int)shape[0], (int)shape[1], k, dilation, pad, pad);
    }

    /// <summary>
    /// ConvTranspose1d(stride s, kernel 2s) as a 2-tap convolution with s * C_out output channels: output frame
    /// q * s + r (before the crop) is <c>W[:, :, r]ᵀ x[q] + W[:, :, r + s]ᵀ x[q - 1]</c>. Channel-last, the s * C_out
    /// values of row q are the C_out values of frames q * s ... q * s + s - 1, so no reordering is needed.
    /// </summary>
    private static Int8Conv1d Polyphase(float[] w, float[] bias, int cin, int cout, int s)
    {
        if (bias.Length != cout) throw new InvalidDataException($"An upsampling bias has {bias.Length} values for {cout} channels.");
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
        _outProj.Run(_q, _y, 0, accumulate: false, Plain, _parallel);
        QuantizeRows(_y, 0, frames, _outProj.OutChannels, null);
        Ensure(ref _x, (long)frames * _input.OutChannels);
        _input.Run(_q, _x, 0, accumulate: false, Plain, _parallel);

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
            b.Upsample.Run(_q, _y, 0, accumulate: false, Plain, _parallel);
            (_x, _y) = (_y, _x);
            xRow = b.Crop;
            length *= b.Stride;
            channels = b.OutChannels;
            Ensure(ref _y, (long)length * channels);
            foreach (var u in b.Units)
            {
                QuantizeRows(_x, xRow, length, channels, u.Snake1, planes);
                u.Conv1.Run(_q, _y, 0, accumulate: false, Plain, _parallel);
                QuantizeRows(_y, 0, length, channels, u.Snake2, planes);
                u.Conv2.Run(_q, _x, xRow, accumulate: true, Plain, _parallel);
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
            Parallel.For(0, (length + rowsPerJob - 1) / rowsPerJob, _parallel, () => new float[2 * channels], (job, _, tmp) =>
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

    private static float MaxAbs(ReadOnlySpan<float> row) => QuantizedRows.MaxAbs(row);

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
                var y = Vector256.FusedMultiplyAdd(Vector256.Load(inv + i), SinSquared(Vector256.Load(a + i) * xv), xv);
                y.Store(d + i);
                vmax = Vector256.Max(vmax, Vector256.Abs(y));
            }
            float max = QuantizedRows.HorizontalMax(vmax);
            for (; i < n; i++)
            {
                float s = MathF.Sin(a[i] * x[i]);
                d[i] = x[i] + inv[i] * (s * s);
                max = MathF.Max(max, MathF.Abs(d[i]));
            }
            return max;
        }
    }

    /// <summary>
    /// sin(t)² in float32: t reduced by multiples of π (Cody-Waite, three parts) to u in [-π/2, π/2] (clamped, so
    /// the result stays in [0, 1]), then the odd Taylor polynomial of degree 11. Measured absolute error against
    /// double: 3.3e-7 for |t| below 1e4, 5e-5 to 1e5, 8e-3 to 1e6 (Vector256.Sin squared: 6e-8). In the Snake,
    /// <c>x + sin(αx)² / α</c>, the error over |α| stays below float32's rounding step of x (|t| times 6e-8 over
    /// |α|) from |t| = 1e4 up, and below the 8- or 16-bit rounding the output gets right after everywhere (the
    /// decoder's α run from -0.18 to 3.75). Vector256.Sin computes
    /// in double and took 8.5 ns per value in the decoder's Snake against 0.5 ns for this (i7-13700H, 2026-12-15).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> SinSquared(Vector256<float> t)
    {
        var k = Vector256.Round(t * (1f / MathF.PI));
        var u = Vector256.FusedMultiplyAdd(k, Vector256.Create(-3.140625f), t);
        u = Vector256.FusedMultiplyAdd(k, Vector256.Create(-9.67502593994140625e-4f), u);
        u = Vector256.FusedMultiplyAdd(k, Vector256.Create(-1.509957990978376432e-7f), u);
        u = Vector256.Min(Vector256.Max(u, Vector256.Create(-MathF.PI / 2)), Vector256.Create(MathF.PI / 2));
        var u2 = u * u;
        var p = Vector256.FusedMultiplyAdd(u2, Vector256.Create(-2.5052108385441718775e-8f), Vector256.Create(2.7557319223985890653e-6f));
        p = Vector256.FusedMultiplyAdd(u2, p, Vector256.Create(-1.9841269841269841270e-4f));
        p = Vector256.FusedMultiplyAdd(u2, p, Vector256.Create(8.3333333333333333333e-3f));
        p = Vector256.FusedMultiplyAdd(u2, p, Vector256.Create(-1.6666666666666666667e-1f));
        var sin = Vector256.FusedMultiplyAdd(u2 * u, p, u);
        return sin * sin;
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
            Parallel.For(0, jobs, _parallel, () => new float[channels], (job, _, tmp) =>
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
            Parallel.For(0, jobs, _parallel, job =>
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
