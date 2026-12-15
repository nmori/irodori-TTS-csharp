using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace IrodoriTts.Codec;

/// <summary>
/// A pinned array used from its first 64-byte boundary, so that 32-byte vector loads never straddle two cache
/// lines. Pinned arrays live on the pinned object heap and do not move, so the pointer stays valid.
/// </summary>
internal sealed unsafe class AlignedArray<T> where T : unmanaged
{
    private readonly T[] _array;

    public T* Pointer { get; }
    public int Length { get; }

    public AlignedArray(int length, bool zero = false)
    {
        int extra = 64 / sizeof(T);
        _array = zero ? GC.AllocateArray<T>(length + extra, pinned: true) : GC.AllocateUninitializedArray<T>(length + extra, pinned: true);
        nint p = (nint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_array));
        Pointer = (T*)((p + 63) & ~(nint)63);
        Length = length;
    }

    public Span<T> Span => new(Pointer, Length);

    public ref T this[int i] => ref Pointer[i];
}

/// <summary>
/// Activations quantized to 8 bits, one row (frame) of <see cref="Channels"/> values at a time, channel-last: a row's
/// values are <c>(q - 128) * scale</c> with one scale per row. With two <see cref="Planes"/> a row is
/// <c>(q1 - 128) * s1 + (q2 - 128) * s2</c>, the second plane holding what the first one's rounding left out (about
/// 16 bits). <see cref="Margin"/> rows of zeros (q = 128, scale 0) lie before and after the <see cref="Length"/> rows,
/// so a convolution reads its zero padding from them.
/// </summary>
internal sealed unsafe class QuantizedRows
{
    public const int Margin = 32;

    private readonly byte[][] _data = [[], []];
    private readonly float[][] _scales = [[], []];

    public int Channels { get; private set; }
    public int Length { get; private set; }
    public int Planes { get; private set; } = 1;

    /// <summary>Bytes the buffers hold (they only grow).</summary>
    public long Capacity => _data[0].LongLength + _data[1].LongLength + 4L * (_scales[0].Length + _scales[1].Length);

    /// <summary>Row <paramref name="row"/> (from -<see cref="Margin"/>) of the values of plane <paramref name="plane"/>.</summary>
    public byte* Row(int row, int plane = 0) => (byte*)Unsafe.AsPointer(ref _data[plane][0]) + (long)(Margin + row) * Channels;

    /// <summary>The scale of row 0 of plane <paramref name="plane"/>; rows before and after it follow.</summary>
    public float* Scales(int plane = 0) => (float*)Unsafe.AsPointer(ref _scales[plane][Margin]);

    /// <summary>Shape the buffer for <paramref name="length"/> rows of <paramref name="channels"/> and zero its margins.</summary>
    public void Reset(int channels, int length, int planes = 1)
    {
        if (planes is not (1 or 2)) throw new ArgumentOutOfRangeException(nameof(planes));
        long bytes = (long)(length + 2 * Margin) * channels;
        for (int p = 0; p < planes; p++)
        {
            if (_data[p].LongLength < bytes)
            {
                _data[p] = GC.AllocateUninitializedArray<byte>(checked((int)bytes), pinned: true);
            }
            if (_scales[p].Length < length + 2 * Margin)
            {
                _scales[p] = GC.AllocateUninitializedArray<float>(length + 2 * Margin, pinned: true);
            }
            new Span<byte>(_data[p], 0, Margin * channels).Fill(128);
            new Span<byte>(_data[p], (Margin + length) * channels, Margin * channels).Fill(128);
            _scales[p].AsSpan(0, Margin).Clear();
            _scales[p].AsSpan(Margin + length, Margin).Clear();
        }
        Channels = channels;
        Length = length;
        Planes = planes;
    }

    /// <summary>
    /// Quantize one row (its length a multiple of 32, largest magnitude <paramref name="max"/>) as row
    /// <paramref name="row"/> of every plane; <paramref name="residual"/> (as long as the row) is scratch for two.
    /// </summary>
    public void SetRow(int row, ReadOnlySpan<float> values, float max, Span<float> residual)
    {
        if (values.Length != Channels) throw new ArgumentException($"Expected a row of {Channels} values, got {values.Length}.");
        if (Planes == 1)
        {
            QuantizeRow(values, max, Row(row), out Scales()[row]);
            return;
        }
        float max2 = QuantizeRow(values, max, Row(row), out Scales()[row], residual);
        QuantizeRow(residual, max2, Row(row, 1), out Scales(1)[row]);
    }

    /// <summary>Quantize one row of float values (its length a multiple of 32) as row <paramref name="row"/> of one plane.</summary>
    public void SetRow(int row, ReadOnlySpan<float> values)
    {
        if (Planes != 1) throw new InvalidOperationException("Two planes need SetRow with a residual buffer.");
        QuantizeRow(values, MaxAbs(values), Row(row), out Scales()[row]);
    }

    /// <summary>The largest magnitude in <paramref name="values"/> (a call cheaper than TensorPrimitives' for short rows).</summary>
    public static float MaxAbs(ReadOnlySpan<float> values)
    {
        int n = values.Length, i = 0;
        var vmax = Vector256<float>.Zero;
        fixed (float* x = values)
        {
            for (; i + 8 <= n; i += 8) vmax = Vector256.Max(vmax, Vector256.Abs(Vector256.Load(x + i)));
            float max = HorizontalMax(vmax);
            for (; i < n; i++) max = MathF.Max(max, MathF.Abs(x[i]));
            return max;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HorizontalMax(Vector256<float> v)
    {
        var h = Vector128.Max(v.GetLower(), v.GetUpper());
        h = Vector128.Max(h, Vector128.Shuffle(h, Vector128.Create(2, 3, 0, 1)));
        return MathF.Max(h[0], h[1]);
    }

    /// <summary>
    /// Round <paramref name="values"/> to 8 bits with the scale <c>max / 127</c> (to the nearest, ties to even, as
    /// cvtps2dq does), stored with an offset of 128. With <paramref name="residual"/>, also write what the rounding
    /// left out: <c>value - q * scale</c>, and return its largest magnitude (otherwise 0).
    /// </summary>
    public static float QuantizeRow(ReadOnlySpan<float> values, float max, byte* dst, out float scale, Span<float> residual = default)
    {
        int n = values.Length;
        bool keep = !residual.IsEmpty;
        if (max == 0)
        {
            new Span<byte>(dst, n).Fill(128);
            if (keep) values.CopyTo(residual);
            scale = 0;
            return keep ? MaxAbs(values) : 0;
        }
        var rmax = Vector256<float>.Zero;
        scale = max / 127f;
        float inv = 127f / max;
        int i = 0;
        if (Avx2.IsSupported)
        {
            var vinv = Vector256.Create(inv);
            var vscale = Vector256.Create(scale);
            var flip = Vector256.Create((byte)0x80);
            fixed (float* src = values) fixed (float* res = residual)
            {
                for (; i + 32 <= n; i += 32)
                {
                    var x0 = Vector256.Load(src + i);
                    var x1 = Vector256.Load(src + i + 8);
                    var x2 = Vector256.Load(src + i + 16);
                    var x3 = Vector256.Load(src + i + 24);
                    var a = Avx.ConvertToVector256Int32(x0 * vinv);
                    var b = Avx.ConvertToVector256Int32(x1 * vinv);
                    var c = Avx.ConvertToVector256Int32(x2 * vinv);
                    var d = Avx.ConvertToVector256Int32(x3 * vinv);
                    var q = Vector256.Narrow(Vector256.Narrow(a, b), Vector256.Narrow(c, d)).AsByte() ^ flip;
                    q.Store(dst + i);
                    if (keep)
                    {
                        var r0 = x0 - Vector256.ConvertToSingle(a) * vscale;
                        var r1 = x1 - Vector256.ConvertToSingle(b) * vscale;
                        var r2 = x2 - Vector256.ConvertToSingle(c) * vscale;
                        var r3 = x3 - Vector256.ConvertToSingle(d) * vscale;
                        r0.Store(res + i); r1.Store(res + i + 8); r2.Store(res + i + 16); r3.Store(res + i + 24);
                        rmax = Vector256.Max(rmax, Vector256.Max(Vector256.Max(Vector256.Abs(r0), Vector256.Abs(r1)),
                            Vector256.Max(Vector256.Abs(r2), Vector256.Abs(r3))));
                    }
                }
            }
        }
        float residualMax = HorizontalMax(rmax);
        for (; i < n; i++)
        {
            int q = (int)MathF.Round(values[i] * inv);
            dst[i] = (byte)(q + 128);
            if (keep)
            {
                residual[i] = values[i] - (float)q * scale;
                residualMax = MathF.Max(residualMax, MathF.Abs(residual[i]));
            }
        }
        return residualMax;
    }
}

/// <summary>The instruction sets <see cref="Int8Conv1d"/> has kernels for, slowest first.</summary>
public enum Int8Kernel
{
    /// <summary>One value at a time: any CPU, and the reference the others are tested against.</summary>
    Plain,
    /// <summary>AVX2 (vpmaddubsw and vpmaddwd): Haswell (2013) and later, Zen and later.</summary>
    Avx2,
    /// <summary>AVX-VNNI (vpdpbusd on 256 bits): Alder Lake (12th-generation Core) and later, Zen 5.</summary>
    AvxVnni,
}

/// <summary>
/// A 1-D convolution with int8 weights, run channel-last on <see cref="QuantizedRows"/>: each weight row (an output
/// channel of a tap) has its own scale, each input row (a frame) its own, and the products are summed as integers
/// with AVX-VNNI (vpdpbusd) or AVX2 (<see cref="SimdKernel"/>), converted to float32 once per tap. The output is
/// float32 rows of <see cref="OutChannels"/>. Every kernel gives the same result to the bit.
/// </summary>
/// <remarks>
/// Weights are packed as [output channel / 16][tap][input channel / 4][16][4]: one 32-byte load holds 4 input
/// channels of 8 output channels and one broadcast of an input row's 4 bytes multiplies them, and a tile reads its
/// 16 output channels' weights as one contiguous run. (Packed [tap][input / 4][output][4], the run had a stride of 4
/// bytes per output channel: past 1024 outputs every step crossed a 4 KB page, which the hardware prefetchers do
/// not follow, and the 1024-to-1536 input convolution ran at 0.05 T operations a second.) A tile is 6 frames by 16 output
/// channels (12 accumulators). The unsigned inputs carry an offset of 128, taken out by starting each sum at
/// -128 times its weights' sum.
/// </remarks>
internal sealed unsafe class Int8Conv1d
{
    private const int TileRows = 6;
    private const int TileCols = 16;

    public int InChannels { get; }
    public int OutChannels { get; }
    public int Kernel { get; }
    public int Dilation { get; }
    public int PadLeft { get; }
    public int PadRight { get; }

    private readonly AlignedArray<sbyte> _w;      // [co/16][k][ci/4][16][4]
    private readonly AlignedArray<float> _scale;  // [k][co]
    private readonly AlignedArray<int> _corr;     // [k][co], -128 * sum over ci of w
    private readonly AlignedArray<float> _bias;   // [co]

    /// <param name="weight">Float weights as [out][in][tap] (torch's Conv1d layout).</param>
    public Int8Conv1d(ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, int outChannels, int inChannels, int kernel,
        int dilation, int padLeft, int padRight)
        : this(bias, outChannels, inChannels, kernel, dilation, padLeft, padRight)
    {
        var q = new sbyte[inChannels];
        for (int k = 0; k < kernel; k++)
        {
            for (int co = 0; co < outChannels; co++)
            {
                float max = 0;
                for (int ci = 0; ci < inChannels; ci++) max = MathF.Max(max, MathF.Abs(weight[(co * inChannels + ci) * kernel + k]));
                float inv = max == 0 ? 0 : 127f / max;
                for (int ci = 0; ci < inChannels; ci++) q[ci] = (sbyte)(int)MathF.Round(weight[(co * inChannels + ci) * kernel + k] * inv);
                Pack(k, co, q, max / 127f);
            }
        }
    }

    /// <summary>
    /// A kernel-1 convolution (a linear layer over each row) from weights already in int8: <paramref name="weight"/>
    /// as [out][in] with one <paramref name="scale"/> per output row (torchao's per-row <c>Int8Tensor</c>).
    /// </summary>
    public Int8Conv1d(ReadOnlySpan<sbyte> weight, ReadOnlySpan<float> scale, ReadOnlySpan<float> bias, int outChannels, int inChannels)
        : this(bias, outChannels, inChannels, 1, 1, 0, 0)
    {
        if (weight.Length != outChannels * inChannels || scale.Length != outChannels) throw new ArgumentException("Weight or scale size does not match the layer.");
        for (int co = 0; co < outChannels; co++) Pack(0, co, weight.Slice(co * inChannels, inChannels), scale[co]);
    }

    private Int8Conv1d(ReadOnlySpan<float> bias, int outChannels, int inChannels, int kernel, int dilation, int padLeft, int padRight)
    {
        if (outChannels % TileCols != 0 || inChannels % 32 != 0)
        {
            throw new ArgumentException($"Int8Conv1d needs channels in multiples of 16 (out) and 32 (in), got {outChannels} / {inChannels}.");
        }
        if (padLeft > QuantizedRows.Margin || padRight > QuantizedRows.Margin)
        {
            throw new ArgumentException($"Padding {padLeft} / {padRight} exceeds the {QuantizedRows.Margin}-row margin.");
        }
        if (!bias.IsEmpty && bias.Length != outChannels) throw new ArgumentException("Bias size does not match the output channels.");
        (OutChannels, InChannels, Kernel, Dilation, PadLeft, PadRight) = (outChannels, inChannels, kernel, dilation, padLeft, padRight);
        _w = new AlignedArray<sbyte>(kernel * inChannels * outChannels);
        _scale = new AlignedArray<float>(kernel * outChannels);
        _corr = new AlignedArray<int>(kernel * outChannels);
        _bias = new AlignedArray<float>(outChannels, zero: true);
        bias.CopyTo(_bias.Span);
    }

    /// <summary>Offset of the 4 int8 weights of input group <paramref name="g"/> (4 channels), tap <paramref name="k"/>, output <paramref name="co"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private long WeightIndex(int k, int g, int co) => ((((long)(co / TileCols) * Kernel + k) * (InChannels / 4) + g) * TileCols + co % TileCols) * 4;

    /// <summary>Store output channel <paramref name="co"/> of tap <paramref name="k"/>: int8 values over the inputs and their scale.</summary>
    private void Pack(int k, int co, ReadOnlySpan<sbyte> q, float scale)
    {
        int sum = 0;
        for (int ci = 0; ci < InChannels; ci++)
        {
            _w.Pointer[WeightIndex(k, ci / 4, co) + (ci & 3)] = q[ci];
            sum += q[ci];
        }
        _scale[k * OutChannels + co] = scale;
        _corr[k * OutChannels + co] = -128 * sum;
    }

    /// <summary>Whether this CPU runs one of the vector kernels (<see cref="SimdKernel"/>); otherwise Run uses the plain ones.</summary>
    public static bool Accelerated => SimdKernel != Int8Kernel.Plain;

    /// <summary>
    /// The kernel <see cref="Run(QuantizedRows, float*, bool, bool, ParallelOptions?)"/> uses: the fastest one this CPU reports
    /// (CPUID, through the runtime's <c>IsSupported</c>) that also gave the plain kernel's results to the bit in a
    /// self-test on first use. The environment variable <c>IRODORI_INT8_KERNEL</c> (<c>avxvnni</c>, <c>avx2</c>
    /// or <c>plain</c>) caps it, for diagnosis; it never picks a kernel the CPU lacks.
    /// </summary>
    public static Int8Kernel SimdKernel => s_selection.Value.Kernel;

    /// <summary>Why <see cref="SimdKernel"/> is below what the CPU reports (a cap or a failed self-test), or null.</summary>
    public static string? SimdKernelNote => s_selection.Value.Note;

    private static readonly Lazy<(Int8Kernel Kernel, string? Note)> s_selection = new(SelectKernel);

    private static (Int8Kernel, string?) SelectKernel()
    {
        string? cap = Environment.GetEnvironmentVariable("IRODORI_INT8_KERNEL")?.Trim().ToLowerInvariant();
        var limit = cap switch
        {
            "plain" or "off" or "none" => Int8Kernel.Plain,
            "avx2" => Int8Kernel.Avx2,
            _ => Int8Kernel.AvxVnni,
        };
        string? note = limit < Int8Kernel.AvxVnni ? $"capped at {limit} by IRODORI_INT8_KERNEL" : null;
        foreach (var kernel in new[] { Int8Kernel.AvxVnni, Int8Kernel.Avx2 })
        {
            if (kernel > limit || !IsSupported(kernel)) continue;
            if (SelfTest(kernel)) return (kernel, note);
            note = (note is null ? "" : note + "; ") + $"{kernel} disagreed with the plain kernel in the self-test";
        }
        return (Int8Kernel.Plain, note);
    }

    internal static bool IsSupported(Int8Kernel kernel) => kernel switch
    {
        Int8Kernel.AvxVnni => AvxVnni.IsSupported,
        Int8Kernel.Avx2 => Avx2.IsSupported,
        _ => true,
    };

    /// <summary>
    /// Whether <paramref name="kernel"/> gives the plain kernel's outputs to the bit on small layers that reach
    /// every path: 6-row tiles and single rows, padding, dilation, two planes, accumulation, and the extremes of
    /// the weights (-128 to 127, from int8 checkpoints) and of the inputs (1 to 255).
    /// </summary>
    internal static bool SelfTest(Int8Kernel kernel)
    {
        if (!IsSupported(kernel)) return false;
        var rng = new Random(20261214);
        const int inCh = 64, outCh = 32, rows = 13;
        var wf = new float[outCh * inCh * 3];
        for (int i = 0; i < wf.Length; i++) wf[i] = (float)(rng.NextDouble() * 2 - 1);
        var w8 = new sbyte[outCh * inCh];
        for (int i = 0; i < w8.Length; i++) w8[i] = (sbyte)(i % 7 == 0 ? (i % 2 == 0 ? -128 : 127) : rng.Next(-128, 128));
        var bias = new float[outCh];
        for (int i = 0; i < bias.Length; i++) bias[i] = (float)rng.NextDouble();
        var scale = new float[outCh];
        for (int i = 0; i < scale.Length; i++) scale[i] = (float)(rng.NextDouble() * 0.01 + 1e-3);
        var layers = new[]
        {
            new Int8Conv1d(wf, bias, outCh, inCh, 3, 2, 2, 2),
            new Int8Conv1d(w8, scale, bias, outCh, inCh),
        };
        foreach (int planes in new[] { 1, 2 })
        {
            var x = new QuantizedRows();
            x.Reset(inCh, rows, planes);
            var row = new float[inCh];
            var residual = new float[inCh];
            for (int t = 0; t < rows; t++)
            {
                for (int c = 0; c < inCh; c++) row[c] = (float)(rng.NextDouble() * 8 - 4);
                row[t % inCh] = t % 2 == 0 ? 4 : -4; // the largest magnitude: q = 1 or 255
                if (planes == 1) x.SetRow(t, row);
                else x.SetRow(t, row, QuantizedRows.MaxAbs(row), residual);
            }
            foreach (var layer in layers)
            {
                int n = layer.OutputLength(rows);
                foreach (bool accumulate in new[] { false, true })
                {
                    var expected = new float[n * outCh];
                    var actual = new float[n * outCh];
                    for (int i = 0; i < expected.Length; i++) expected[i] = actual[i] = (float)rng.NextDouble();
                    fixed (float* e = expected) fixed (float* a = actual)
                    {
                        layer.RunSerial(x, e, accumulate, Int8Kernel.Plain);
                        layer.RunSerial(x, a, accumulate, kernel);
                    }
                    for (int i = 0; i < expected.Length; i++)
                    {
                        if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i])) return false;
                    }
                }
            }
        }
        return true;
    }

    /// <summary>All output rows on the calling thread, with <paramref name="kernel"/> (the self-test).</summary>
    private void RunSerial(QuantizedRows x, float* dst, bool accumulate, Int8Kernel kernel)
    {
        int rows = OutputLength(x.Length);
        for (int co0 = 0; co0 < OutChannels; co0 += TileCols)
        {
            for (int t = 0; t < rows; t += TileRows) Tiles(x, dst, t, Math.Min(TileRows, rows - t), co0, accumulate, kernel);
        }
    }

    /// <summary>Bytes held by the packed weights.</summary>
    public long Bytes => _w.Length + 4L * (_scale.Length + _corr.Length + _bias.Length);

    public int OutputLength(int inputLength) => inputLength + PadLeft + PadRight - (Kernel - 1) * Dilation;

    /// <summary>
    /// Convolve <paramref name="x"/> into rows <paramref name="dstRow"/>... of <paramref name="dst"/> (rows of
    /// <see cref="OutChannels"/>): <c>dst = conv + bias</c>, or with <paramref name="accumulate"/> <c>dst += conv + bias</c>.
    /// </summary>
    /// <param name="parallel">Limits the threads (<see cref="ParallelOptions.MaxDegreeOfParallelism"/>); null: all cores.</param>
    public void Run(QuantizedRows x, float[] dst, long dstRow, bool accumulate, bool plain = false, ParallelOptions? parallel = null) =>
        Run(x, dst, dstRow, accumulate, plain ? Int8Kernel.Plain : SimdKernel, parallel);

    /// <summary><see cref="Run(QuantizedRows, float[], long, bool, bool, ParallelOptions?)"/> with a given kernel (tests).</summary>
    internal void Run(QuantizedRows x, float[] dst, long dstRow, bool accumulate, Int8Kernel kernel, ParallelOptions? parallel = null)
    {
        int rows = OutputLength(x.Length);
        if (rows > 0 && (dstRow + rows) * OutChannels > dst.LongLength) throw new ArgumentException("Output buffer too small.");
        fixed (float* d0 = dst) Run(x, d0 + dstRow * OutChannels, accumulate, kernel, parallel);
    }

    /// <summary>
    /// <see cref="Run(QuantizedRows, float[], long, bool, bool, ParallelOptions?)"/> into memory the caller holds still:
    /// <see cref="OutputLength"/> rows of <see cref="OutChannels"/> floats at <paramref name="dst"/>.
    /// </summary>
    public void Run(QuantizedRows x, float* dst, bool accumulate, bool plain = false, ParallelOptions? parallel = null) =>
        Run(x, dst, accumulate, plain ? Int8Kernel.Plain : SimdKernel, parallel);

    private static readonly ParallelOptions AllCores = new();

    private void Run(QuantizedRows x, float* dst, bool accumulate, Int8Kernel kernel, ParallelOptions? parallel)
    {
        if (!IsSupported(kernel)) throw new PlatformNotSupportedException($"This CPU has no {kernel}.");
        if (x.Channels != InChannels) throw new ArgumentException($"Expected {InChannels} input channels, got {x.Channels}.");
        int rows = OutputLength(x.Length);
        if (rows <= 0) return;
        int colBlocks = OutChannels / TileCols;
        // A job is up to 96 frames of one block of 16 output channels: the block's packed weights (one contiguous
        // run, at most 7 x 1536 x 16 bytes here) stay in the core's L1 or L2 while it walks the frames. Blocks of
        // several column groups per job (to read the inputs fewer times) measured 3-9% slower on the decoder and
        // the DiT's layers (i7-13700H, 2026-12-14): more jobs balance better between P- and E-cores. Short inputs
        // (a linear layer over a few hundred rows) are cut into smaller jobs, so that every core gets some.
        int jobRows = 16 * TileRows;
        parallel ??= AllCores;
        int threads = parallel.MaxDegreeOfParallelism > 0 ? Math.Min(parallel.MaxDegreeOfParallelism, Environment.ProcessorCount) : Environment.ProcessorCount;
        while (jobRows > TileRows && (long)((rows + jobRows - 1) / jobRows) * colBlocks < 4L * threads) jobRows -= TileRows;
        int rowJobs = (rows + jobRows - 1) / jobRows;
        nint dp = (nint)dst;
        Parallel.For(0, rowJobs * colBlocks, parallel, job =>
        {
            int r0 = job / colBlocks * jobRows, r1 = Math.Min(rows, r0 + jobRows);
            int co0 = job % colBlocks * TileCols;
            for (int t = r0; t < r1; t += TileRows) Tiles(x, (float*)dp, t, Math.Min(TileRows, r1 - t), co0, accumulate, kernel);
        });
    }

    /// <summary>Rows <paramref name="t"/> to t + <paramref name="n"/> (at most 6) of output channels co0 to co0 + 16.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Tiles(QuantizedRows x, float* dst, int t, int n, int co0, bool accumulate, Int8Kernel kernel)
    {
        switch (kernel)
        {
            case Int8Kernel.AvxVnni:
                if (n == TileRows) Tile6<VnniDot>(x, dst, t, co0, accumulate);
                else for (int i = 0; i < n; i++) Tile1<VnniDot>(x, dst, t + i, co0, accumulate);
                break;
            case Int8Kernel.Avx2:
                if (n == TileRows) Tile6<Avx2Dot>(x, dst, t, co0, accumulate);
                else for (int i = 0; i < n; i++) Tile1<Avx2Dot>(x, dst, t + i, co0, accumulate);
                break;
            default:
                for (int i = 0; i < n; i++) TilePlain(x, dst, t + i, co0, accumulate);
                break;
        }
    }

    /// <summary>
    /// The integer step of a tile: 8 sums of 4 products of an input row's 4 bytes (broadcast) with 8 output
    /// channels' 4 weights. A struct per instruction set, so the JIT compiles one tile per kernel.
    /// </summary>
    private interface IDot
    {
        /// <summary>The 8 sums' starting values (the input offset's correction, if the kernel needs one).</summary>
        static abstract Vector256<int> Start(int* corr);
        /// <summary>An input row's 4 bytes (offset 128), broadcast as the kernel takes them.</summary>
        static abstract Vector256<byte> Broadcast(int bytes);
        /// <summary>What the kernel keeps of a weight vector besides the weights (once per vector, not per row).</summary>
        static abstract Vector256<sbyte> Prepare(Vector256<sbyte> w);
        static abstract Vector256<int> Mac(Vector256<int> acc, Vector256<byte> x, Vector256<sbyte> w, Vector256<sbyte> prepared);
    }

    /// <summary>AVX-VNNI: vpdpbusd multiplies the unsigned inputs (offset 128) by the signed weights and adds 4 products to each sum.</summary>
    private readonly struct VnniDot : IDot
    {
        public static Vector256<int> Start(int* corr) => Vector256.Load(corr);
        public static Vector256<byte> Broadcast(int bytes) => Vector256.Create(bytes).AsByte();
        public static Vector256<sbyte> Prepare(Vector256<sbyte> w) => w;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<int> Mac(Vector256<int> acc, Vector256<byte> x, Vector256<sbyte> w, Vector256<sbyte> prepared) =>
            AvxVnni.MultiplyWideningAndAdd(acc, x, w);
    }

    /// <summary>
    /// AVX2 (CPUs without AVX-VNNI): the inputs without their offset (q - 128, from -127 to 127: the rounding never
    /// gives -128) take the sign of the weights (vpsignb) and multiply the weights' magnitudes (vpmaddubsw), so a
    /// pair of products is at most 2 x 128 x 127 and the 16-bit sums never saturate; vpmaddwd adds the pairs into
    /// 32 bits. The integer sums are those of vpdpbusd, so the outputs are the same to the bit.
    /// </summary>
    private readonly struct Avx2Dot : IDot
    {
        public static Vector256<int> Start(int* corr) => Vector256<int>.Zero;
        public static Vector256<byte> Broadcast(int bytes) => Vector256.Create(bytes ^ unchecked((int)0x80808080)).AsByte();
        public static Vector256<sbyte> Prepare(Vector256<sbyte> w) => Avx2.Abs(w).AsSByte();
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<int> Mac(Vector256<int> acc, Vector256<byte> x, Vector256<sbyte> w, Vector256<sbyte> prepared) =>
            acc + Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(prepared.AsByte(), Avx2.Sign(x.AsSByte(), w)), Vector256.Create((short)1));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Tile6<TDot>(QuantizedRows x, float* dst, int t0, int co0, bool accumulate) where TDot : struct, IDot
    {
        int ci4 = InChannels / 4, stride = InChannels, co = OutChannels;
        var f0 = Vector256<float>.Zero; var f1 = f0; var f2 = f0; var f3 = f0; var f4 = f0; var f5 = f0;
        var g0 = f0; var g1 = f0; var g2 = f0; var g3 = f0; var g4 = f0; var g5 = f0;
        sbyte* w0p = _w.Pointer; float* sp = _scale.Pointer; int* cp = _corr.Pointer;
        {
            for (int kp = 0; kp < Kernel * x.Planes; kp++)
            {
                int k = kp / x.Planes, plane = kp % x.Planes;
                int row = t0 - PadLeft + k * Dilation;
                byte* xr = x.Row(row, plane);
                float* xs = x.Scales(plane) + row;
                var a = TDot.Start(cp + k * co + co0);
                var b = TDot.Start(cp + k * co + co0 + 8);
                var s00 = a; var s01 = b; var s10 = a; var s11 = b; var s20 = a; var s21 = b;
                var s30 = a; var s31 = b; var s40 = a; var s41 = b; var s50 = a; var s51 = b;
                sbyte* wr = w0p + WeightIndex(k, 0, co0);
                for (int g = 0; g < ci4; g++, wr += TileCols * 4)
                {
                    var w0 = Vector256.Load(wr);
                    var w1 = Vector256.Load(wr + 32);
                    var p0 = TDot.Prepare(w0);
                    var p1 = TDot.Prepare(w1);
                    int o = g * 4;
                    var x0 = TDot.Broadcast(*(int*)(xr + o));
                    s00 = TDot.Mac(s00, x0, w0, p0); s01 = TDot.Mac(s01, x0, w1, p1);
                    var x1 = TDot.Broadcast(*(int*)(xr + stride + o));
                    s10 = TDot.Mac(s10, x1, w0, p0); s11 = TDot.Mac(s11, x1, w1, p1);
                    var x2 = TDot.Broadcast(*(int*)(xr + 2 * stride + o));
                    s20 = TDot.Mac(s20, x2, w0, p0); s21 = TDot.Mac(s21, x2, w1, p1);
                    var x3 = TDot.Broadcast(*(int*)(xr + 3 * stride + o));
                    s30 = TDot.Mac(s30, x3, w0, p0); s31 = TDot.Mac(s31, x3, w1, p1);
                    var x4 = TDot.Broadcast(*(int*)(xr + 4 * stride + o));
                    s40 = TDot.Mac(s40, x4, w0, p0); s41 = TDot.Mac(s41, x4, w1, p1);
                    var x5 = TDot.Broadcast(*(int*)(xr + 5 * stride + o));
                    s50 = TDot.Mac(s50, x5, w0, p0); s51 = TDot.Mac(s51, x5, w1, p1);
                }
                var sw0 = Vector256.Load(sp + k * co + co0);
                var sw1 = Vector256.Load(sp + k * co + co0 + 8);
                f0 += Vector256.ConvertToSingle(s00) * sw0 * xs[0]; g0 += Vector256.ConvertToSingle(s01) * sw1 * xs[0];
                f1 += Vector256.ConvertToSingle(s10) * sw0 * xs[1]; g1 += Vector256.ConvertToSingle(s11) * sw1 * xs[1];
                f2 += Vector256.ConvertToSingle(s20) * sw0 * xs[2]; g2 += Vector256.ConvertToSingle(s21) * sw1 * xs[2];
                f3 += Vector256.ConvertToSingle(s30) * sw0 * xs[3]; g3 += Vector256.ConvertToSingle(s31) * sw1 * xs[3];
                f4 += Vector256.ConvertToSingle(s40) * sw0 * xs[4]; g4 += Vector256.ConvertToSingle(s41) * sw1 * xs[4];
                f5 += Vector256.ConvertToSingle(s50) * sw0 * xs[5]; g5 += Vector256.ConvertToSingle(s51) * sw1 * xs[5];
            }
            float* bp = _bias.Pointer;
            {
                var b0 = Vector256.Load(bp + co0);
                var b1 = Vector256.Load(bp + co0 + 8);
                float* d = dst + (long)t0 * co + co0;
                Store(d, f0 + b0, g0 + b1, accumulate); d += co;
                Store(d, f1 + b0, g1 + b1, accumulate); d += co;
                Store(d, f2 + b0, g2 + b1, accumulate); d += co;
                Store(d, f3 + b0, g3 + b1, accumulate); d += co;
                Store(d, f4 + b0, g4 + b1, accumulate); d += co;
                Store(d, f5 + b0, g5 + b1, accumulate);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Tile1<TDot>(QuantizedRows x, float* dst, int t, int co0, bool accumulate) where TDot : struct, IDot
    {
        int ci4 = InChannels / 4, co = OutChannels;
        var f0 = Vector256<float>.Zero; var g0 = f0;
        sbyte* w0p = _w.Pointer; float* sp = _scale.Pointer; int* cp = _corr.Pointer; float* bp = _bias.Pointer;
        {
            for (int kp = 0; kp < Kernel * x.Planes; kp++)
            {
                int k = kp / x.Planes, plane = kp % x.Planes;
                int row = t - PadLeft + k * Dilation;
                byte* xr = x.Row(row, plane);
                var s00 = TDot.Start(cp + k * co + co0);
                var s01 = TDot.Start(cp + k * co + co0 + 8);
                sbyte* wr = w0p + WeightIndex(k, 0, co0);
                for (int g = 0; g < ci4; g++, wr += TileCols * 4)
                {
                    var x0 = TDot.Broadcast(*(int*)(xr + g * 4));
                    var w0 = Vector256.Load(wr);
                    var w1 = Vector256.Load(wr + 32);
                    s00 = TDot.Mac(s00, x0, w0, TDot.Prepare(w0));
                    s01 = TDot.Mac(s01, x0, w1, TDot.Prepare(w1));
                }
                float xs = x.Scales(plane)[row];
                f0 += Vector256.ConvertToSingle(s00) * Vector256.Load(sp + k * co + co0) * xs;
                g0 += Vector256.ConvertToSingle(s01) * Vector256.Load(sp + k * co + co0 + 8) * xs;
            }
            Store(dst + (long)t * co + co0, f0 + Vector256.Load(bp + co0), g0 + Vector256.Load(bp + co0 + 8), accumulate);
        }
    }

    /// <summary>The same sums, roundings and order as the vector tiles, one value at a time (any CPU; the reference in tests).</summary>
    private void TilePlain(QuantizedRows x, float* dst, int t, int co0, bool accumulate)
    {
        int ci4 = InChannels / 4, co = OutChannels;
        Span<float> acc = stackalloc float[TileCols];
        acc.Clear();
        for (int kp = 0; kp < Kernel * x.Planes; kp++)
        {
            int k = kp / x.Planes, plane = kp % x.Planes;
            int row = t - PadLeft + k * Dilation;
            byte* xr = x.Row(row, plane);
            float xs = x.Scales(plane)[row];
            for (int j = 0; j < TileCols; j++)
            {
                int c = co0 + j;
                int sum = _corr[k * co + c];
                for (int g = 0; g < ci4; g++)
                {
                    long wi = WeightIndex(k, g, c);
                    for (int l = 0; l < 4; l++) sum += xr[g * 4 + l] * _w.Pointer[wi + l];
                }
                acc[j] += (float)sum * _scale[k * co + c] * xs;
            }
        }
        float* d = dst + (long)t * co + co0;
        for (int j = 0; j < TileCols; j++)
        {
            float v = acc[j] + _bias[co0 + j];
            d[j] = accumulate ? d[j] + v : v;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(float* d, Vector256<float> lo, Vector256<float> hi, bool accumulate)
    {
        if (accumulate)
        {
            lo += Vector256.Load(d);
            hi += Vector256.Load(d + 8);
        }
        lo.Store(d);
        hi.Store(d + 8);
    }
}
