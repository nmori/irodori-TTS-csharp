using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace IrodoriTts.Codec;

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
        if (Planes == 1)
        {
            QuantizeRow(values, max, Row(row), out Scales()[row]);
            return;
        }
        QuantizeRow(values, max, Row(row), out Scales()[row], residual);
        float max2 = MathF.Abs(System.Numerics.Tensors.TensorPrimitives.MaxMagnitude(residual));
        QuantizeRow(residual, max2, Row(row, 1), out Scales(1)[row]);
    }

    /// <summary>Quantize one row of float values (its length a multiple of 32) as row <paramref name="row"/> of one plane.</summary>
    public void SetRow(int row, ReadOnlySpan<float> values)
    {
        if (Planes != 1) throw new InvalidOperationException("Two planes need SetRow with a residual buffer.");
        QuantizeRow(values, MathF.Abs(System.Numerics.Tensors.TensorPrimitives.MaxMagnitude(values)), Row(row), out Scales()[row]);
    }

    /// <summary>
    /// Round <paramref name="values"/> to 8 bits with the scale <c>max / 127</c> (to the nearest, ties to even, as
    /// cvtps2dq does), stored with an offset of 128. With <paramref name="residual"/>, also write what the rounding
    /// left out: <c>value - q * scale</c>.
    /// </summary>
    public static void QuantizeRow(ReadOnlySpan<float> values, float max, byte* dst, out float scale, Span<float> residual = default)
    {
        int n = values.Length;
        bool keep = !residual.IsEmpty;
        if (max == 0)
        {
            new Span<byte>(dst, n).Fill(128);
            if (keep) values.CopyTo(residual);
            scale = 0;
            return;
        }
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
                        (x0 - Vector256.ConvertToSingle(a) * vscale).Store(res + i);
                        (x1 - Vector256.ConvertToSingle(b) * vscale).Store(res + i + 8);
                        (x2 - Vector256.ConvertToSingle(c) * vscale).Store(res + i + 16);
                        (x3 - Vector256.ConvertToSingle(d) * vscale).Store(res + i + 24);
                    }
                }
            }
        }
        for (; i < n; i++)
        {
            int q = (int)MathF.Round(values[i] * inv);
            dst[i] = (byte)(q + 128);
            if (keep) residual[i] = values[i] - (float)q * scale;
        }
    }
}

/// <summary>
/// A 1-D convolution with int8 weights, run channel-last on <see cref="QuantizedRows"/>: each weight row (an output
/// channel of a tap) has its own scale, each input row (a frame) its own, and the products are summed as integers
/// with AVX-VNNI (vpdpbusd), converted to float32 once per tap. The output is float32 rows of
/// <see cref="OutChannels"/>.
/// </summary>
/// <remarks>
/// Weights are packed as [tap][input channel / 4][output channel][4], so one 32-byte load holds 4 input channels of
/// 8 output channels and one broadcast of an input row's 4 bytes multiplies them. A tile is 6 frames by 16 output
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

    private readonly sbyte[] _w;      // [k][ci/4][co][4]
    private readonly float[] _scale;  // [k][co]
    private readonly int[] _corr;     // [k][co], -128 * sum over ci of w
    private readonly float[] _bias;   // [co]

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
        _w = GC.AllocateUninitializedArray<sbyte>(kernel * inChannels * outChannels, pinned: true);
        _scale = GC.AllocateUninitializedArray<float>(kernel * outChannels, pinned: true);
        _corr = GC.AllocateUninitializedArray<int>(kernel * outChannels, pinned: true);
        _bias = GC.AllocateArray<float>(outChannels, pinned: true);
        bias.CopyTo(_bias);
    }

    /// <summary>Store output channel <paramref name="co"/> of tap <paramref name="k"/>: int8 values over the inputs and their scale.</summary>
    private void Pack(int k, int co, ReadOnlySpan<sbyte> q, float scale)
    {
        int sum = 0;
        for (int ci = 0; ci < InChannels; ci++)
        {
            _w[((k * (InChannels / 4) + ci / 4) * OutChannels + co) * 4 + (ci & 3)] = q[ci];
            sum += q[ci];
        }
        _scale[k * OutChannels + co] = scale;
        _corr[k * OutChannels + co] = -128 * sum;
    }

    /// <summary>Whether this CPU runs the AVX-VNNI kernels; otherwise Run uses the plain ones.</summary>
    public static bool Accelerated => AvxVnni.IsSupported;

    /// <summary>Bytes held by the packed weights.</summary>
    public long Bytes => _w.LongLength + 4L * (_scale.Length + _corr.Length + _bias.Length);

    public int OutputLength(int inputLength) => inputLength + PadLeft + PadRight - (Kernel - 1) * Dilation;

    /// <summary>
    /// Convolve <paramref name="x"/> into rows <paramref name="dstRow"/>... of <paramref name="dst"/> (rows of
    /// <see cref="OutChannels"/>): <c>dst = conv + bias</c>, or with <paramref name="accumulate"/> <c>dst += conv + bias</c>.
    /// </summary>
    public void Run(QuantizedRows x, float[] dst, long dstRow, bool accumulate, bool plain = false)
    {
        int rows = OutputLength(x.Length);
        if (rows > 0 && (dstRow + rows) * OutChannels > dst.LongLength) throw new ArgumentException("Output buffer too small.");
        fixed (float* d0 = dst) Run(x, d0 + dstRow * OutChannels, accumulate, plain);
    }

    /// <summary>
    /// <see cref="Run(QuantizedRows, float[], long, bool, bool)"/> into memory the caller holds still:
    /// <see cref="OutputLength"/> rows of <see cref="OutChannels"/> floats at <paramref name="dst"/>.
    /// </summary>
    public void Run(QuantizedRows x, float* dst, bool accumulate, bool plain = false)
    {
        if (x.Channels != InChannels) throw new ArgumentException($"Expected {InChannels} input channels, got {x.Channels}.");
        int rows = OutputLength(x.Length);
        if (rows <= 0) return;
        int colBlocks = OutChannels / TileCols;
        // A job is up to 96 frames of a group of output channels whose packed weights stay near 256 KB, so each
        // core walks its frames' inputs once per group while the group's weights stay in its L2. Short inputs (a
        // linear layer over a few hundred rows) are cut into smaller jobs, so that every core gets some.
        int groupBlocks = Math.Clamp(256 * 1024 / (Kernel * InChannels * TileCols), 1, colBlocks);
        int groups = (colBlocks + groupBlocks - 1) / groupBlocks;
        int jobRows = 16 * TileRows;
        while (jobRows > TileRows && (long)((rows + jobRows - 1) / jobRows) * groups < 4L * Environment.ProcessorCount) jobRows -= TileRows;
        int rowJobs = (rows + jobRows - 1) / jobRows;
        bool vnni = !plain && Accelerated;
        nint dp = (nint)dst;
        Parallel.For(0, rowJobs * groups, job =>
        {
            int r0 = job / groups * jobRows, r1 = Math.Min(rows, r0 + jobRows);
            int c0 = job % groups * groupBlocks, c1 = Math.Min(colBlocks, c0 + groupBlocks);
            for (int t = r0; t < r1; t += TileRows)
            {
                int n = Math.Min(TileRows, r1 - t);
                for (int cb = c0; cb < c1; cb++)
                {
                    if (vnni && n == TileRows) Tile6(x, (float*)dp, t, cb * TileCols, accumulate);
                    else if (vnni) for (int i = 0; i < n; i++) Tile1(x, (float*)dp, t + i, cb * TileCols, accumulate);
                    else for (int i = 0; i < n; i++) TilePlain(x, (float*)dp, t + i, cb * TileCols, accumulate);
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Tile6(QuantizedRows x, float* dst, int t0, int co0, bool accumulate)
    {
        int ci4 = InChannels / 4, stride = InChannels, co = OutChannels;
        var f0 = Vector256<float>.Zero; var f1 = f0; var f2 = f0; var f3 = f0; var f4 = f0; var f5 = f0;
        var g0 = f0; var g1 = f0; var g2 = f0; var g3 = f0; var g4 = f0; var g5 = f0;
        fixed (sbyte* w0p = _w) fixed (float* sp = _scale) fixed (int* cp = _corr)
        {
            for (int kp = 0; kp < Kernel * x.Planes; kp++)
            {
                int k = kp / x.Planes, plane = kp % x.Planes;
                int row = t0 - PadLeft + k * Dilation;
                byte* xr = x.Row(row, plane);
                float* xs = x.Scales(plane) + row;
                var a = Vector256.Load(cp + k * co + co0);
                var b = Vector256.Load(cp + k * co + co0 + 8);
                var s00 = a; var s01 = b; var s10 = a; var s11 = b; var s20 = a; var s21 = b;
                var s30 = a; var s31 = b; var s40 = a; var s41 = b; var s50 = a; var s51 = b;
                sbyte* wr = w0p + (long)k * ci4 * co * 4 + co0 * 4;
                for (int g = 0; g < ci4; g++, wr += co * 4)
                {
                    var w0 = Vector256.Load(wr);
                    var w1 = Vector256.Load(wr + 32);
                    int o = g * 4;
                    var x0 = Vector256.Create(*(int*)(xr + o)).AsByte();
                    s00 = AvxVnni.MultiplyWideningAndAdd(s00, x0, w0); s01 = AvxVnni.MultiplyWideningAndAdd(s01, x0, w1);
                    var x1 = Vector256.Create(*(int*)(xr + stride + o)).AsByte();
                    s10 = AvxVnni.MultiplyWideningAndAdd(s10, x1, w0); s11 = AvxVnni.MultiplyWideningAndAdd(s11, x1, w1);
                    var x2 = Vector256.Create(*(int*)(xr + 2 * stride + o)).AsByte();
                    s20 = AvxVnni.MultiplyWideningAndAdd(s20, x2, w0); s21 = AvxVnni.MultiplyWideningAndAdd(s21, x2, w1);
                    var x3 = Vector256.Create(*(int*)(xr + 3 * stride + o)).AsByte();
                    s30 = AvxVnni.MultiplyWideningAndAdd(s30, x3, w0); s31 = AvxVnni.MultiplyWideningAndAdd(s31, x3, w1);
                    var x4 = Vector256.Create(*(int*)(xr + 4 * stride + o)).AsByte();
                    s40 = AvxVnni.MultiplyWideningAndAdd(s40, x4, w0); s41 = AvxVnni.MultiplyWideningAndAdd(s41, x4, w1);
                    var x5 = Vector256.Create(*(int*)(xr + 5 * stride + o)).AsByte();
                    s50 = AvxVnni.MultiplyWideningAndAdd(s50, x5, w0); s51 = AvxVnni.MultiplyWideningAndAdd(s51, x5, w1);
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
            fixed (float* bp = _bias)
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
    private void Tile1(QuantizedRows x, float* dst, int t, int co0, bool accumulate)
    {
        int ci4 = InChannels / 4, co = OutChannels;
        var f0 = Vector256<float>.Zero; var g0 = f0;
        fixed (sbyte* w0p = _w) fixed (float* sp = _scale) fixed (int* cp = _corr) fixed (float* bp = _bias)
        {
            for (int kp = 0; kp < Kernel * x.Planes; kp++)
            {
                int k = kp / x.Planes, plane = kp % x.Planes;
                int row = t - PadLeft + k * Dilation;
                byte* xr = x.Row(row, plane);
                var s00 = Vector256.Load(cp + k * co + co0);
                var s01 = Vector256.Load(cp + k * co + co0 + 8);
                sbyte* wr = w0p + (long)k * ci4 * co * 4 + co0 * 4;
                for (int g = 0; g < ci4; g++, wr += co * 4)
                {
                    var x0 = Vector256.Create(*(int*)(xr + g * 4)).AsByte();
                    s00 = AvxVnni.MultiplyWideningAndAdd(s00, x0, Vector256.Load(wr));
                    s01 = AvxVnni.MultiplyWideningAndAdd(s01, x0, Vector256.Load(wr + 32));
                }
                float xs = x.Scales(plane)[row];
                f0 += Vector256.ConvertToSingle(s00) * Vector256.Load(sp + k * co + co0) * xs;
                g0 += Vector256.ConvertToSingle(s01) * Vector256.Load(sp + k * co + co0 + 8) * xs;
            }
            Store(dst + (long)t * co + co0, f0 + Vector256.Load(bp + co0), g0 + Vector256.Load(bp + co0 + 8), accumulate);
        }
    }

    /// <summary>The same sums, roundings and order as the AVX-VNNI tiles, one value at a time (any CPU; the reference in tests).</summary>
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
                    int wi = ((k * ci4 + g) * co + c) * 4;
                    for (int l = 0; l < 4; l++) sum += xr[g * 4 + l] * _w[wi + l];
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
