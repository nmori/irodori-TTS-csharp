using System.Text.RegularExpressions;
using IrodoriTts.Codec;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using F = TorchSharp.torch.nn.functional;

namespace IrodoriTts.Model;

#pragma warning disable IDE1006

/// <summary>How a <see cref="Linear"/> stores its weight.</summary>
public enum WeightFormat
{
    /// <summary>An ordinary floating-point parameter.</summary>
    Dense,
    /// <summary>int8 values with a scale per output row (torchao <c>Int8Tensor</c>).</summary>
    Int8,
    /// <summary>float8 e4m3fn bytes with a per-row or per-tensor scale (torchao <c>Float8Tensor</c>).</summary>
    Float8E4M3,
}

/// <summary>
/// <c>nn.Linear</c> (same parameter names, <c>weight</c> / <c>bias</c>) that is created on <see cref="ModelInit.Device"/>
/// and can keep a quantized weight: then only the int8 / float8 values and their scales stay in memory, and the
/// weight is expanded to the activation dtype for each call (one layer at a time).
/// </summary>
public sealed class Linear : nn.Module<Tensor, Tensor>
{
    private Parameter? weight;
    private readonly Parameter? bias;
    // Named as the registered buffers (and the checkpoint's "<layer>._weight_qdata" / "._weight_scale"): TorchSharp's
    // .to(device / dtype) finds a buffer's field by that name, and would otherwise leave these on the old tensors.
    private Tensor? _weight_qdata, _weight_scale;
    private Tensor? _fp8Table;
    private Tensor? _loraA, _loraB;
    private double _loraScaling;
    private Int8Conv1d? _cpuInt8;
    // The layer's own packed weight while _cpuInt8 holds a replacement (SetCpuInt8Weight).
    private Int8Conv1d? _cpuInt8Own;
    private int _cpuInt8Planes = 1;

    // Quantized activations for _cpuInt8, lent to one call at a time and kept for the next (inference runs one
    // request at a time, so one buffer is enough; a concurrent call makes its own). Not thread-static: the server
    // runs requests on pool threads, and each would keep its own buffer. Above KeptRowBytes it is left to the GC.
    private static QuantizedRows? s_spareRows;
    private const long KeptRowBytes = 64L << 20;

    public long InFeatures { get; }
    public long OutFeatures { get; }
    public WeightFormat Format { get; private set; } = WeightFormat.Dense;

    public Linear(long inFeatures, long outFeatures, bool hasBias = true) : base("Linear")
    {
        InFeatures = inFeatures;
        OutFeatures = outFeatures;
        var device = ModelInit.Device;
        weight = nn.Parameter(torch.empty(outFeatures, inFeatures, device: device));
        if (hasBias) bias = nn.Parameter(torch.empty(outFeatures, device: device));
        if (device is null || device.type != DeviceType.META)
        {
            // nn.Linear's initialization (kaiming_uniform with a = sqrt(5), i.e. U(-1/sqrt(in), 1/sqrt(in))).
            using var _ = torch.no_grad();
            double bound = 1.0 / Math.Sqrt(inFeatures);
            weight.uniform_(-bound, bound);
            bias?.uniform_(-bound, bound);
        }
        RegisterComponents();
    }

    public Parameter? Weight => weight;

    /// <summary>Device of the weight (dense or quantized).</summary>
    public Device Device => _cpuInt8 is not null ? torch.CPU : (weight ?? _weight_qdata!).device;

    /// <summary>Floating-point dtype the layer computes in (the weight's, or the scale's for a quantized weight).</summary>
    public ScalarType DType => _cpuInt8 is not null ? ScalarType.Float32 : weight?.dtype ?? bias?.dtype ?? _weight_scale!.dtype;

    /// <summary>Whether the layer multiplies in int8 on the CPU (<see cref="UseCpuInt8(bool)"/>).</summary>
    public bool CpuInt8 => _cpuInt8 is not null;

    /// <summary>Whether this CPU can run <see cref="UseCpuInt8(bool)"/> (it has AVX2 or AVX-VNNI).</summary>
    public static bool CpuInt8Supported => Int8Conv1d.Accelerated;

    /// <summary>
    /// Keep the weight quantized: <paramref name="qdata"/> is (out, in) int8 or float8-e4m3fn bytes (as uint8),
    /// <paramref name="scale"/> is (out, 1) or (1, 1). The dense <c>weight</c> parameter is removed.
    /// </summary>
    public void SetQuantizedWeight(WeightFormat format, Tensor qdata, Tensor scale)
    {
        if (format == WeightFormat.Dense) throw new ArgumentException("Use the weight parameter for dense weights.");
        if (qdata.dim() != 2 || qdata.shape[0] != OutFeatures || qdata.shape[1] != InFeatures)
        {
            throw new ArgumentException($"Quantized weight must be [{OutFeatures},{InFeatures}], got [{string.Join(",", qdata.shape)}].");
        }
        if (scale.dim() != 2 || scale.shape[1] != 1 || (scale.shape[0] != OutFeatures && scale.shape[0] != 1))
        {
            throw new ArgumentException($"Quantized weight scale must be [{OutFeatures},1] or [1,1], got [{string.Join(",", scale.shape)}].");
        }
        var expected = format == WeightFormat.Int8 ? ScalarType.Int8 : ScalarType.Byte;
        if (qdata.dtype != expected) throw new ArgumentException($"{format} data must be {expected}, got {qdata.dtype}.");
        if (weight is not null)
        {
            _internal_params.Remove("weight");
            weight.Dispose();
            weight = null;
        }
        _weight_qdata?.Dispose();
        _weight_scale?.Dispose();
        // Buffers move with .to(device); .to(dtype) leaves the integer data alone and converts the scale.
        _weight_qdata = qdata.DetachFromDisposeScope();
        _weight_scale = scale.DetachFromDisposeScope();
        register_buffer("_weight_qdata", _weight_qdata);
        register_buffer("_weight_scale", _weight_scale);
        Format = format;
    }

    /// <summary>
    /// Multiply in int8 from now on: the weight is quantized per output row (or taken as is from an int8 checkpoint)
    /// and packed for <see cref="Int8Conv1d"/>, and the float32 weight is released. Each call quantizes its input
    /// rows to 8 bits, one scale per row, and sums the products as integers with AVX-VNNI or AVX2. The layer
    /// must be a float32 one on the CPU. Returns false, changing nothing, on a CPU without AVX2 or for sizes the kernel
    /// does not take (inputs in multiples of 32, outputs of 16).
    /// </summary>
    /// <param name="twoPlanes">
    /// Quantize each input row in two 8-bit steps (the second holding what the first one's rounding left out, about
    /// 16 bits): twice the multiplications, for inputs whose few large values leave the rest with too few levels.
    /// </param>
    public bool UseCpuInt8(bool twoPlanes = false)
    {
        if (_cpuInt8 is not null)
        {
            _cpuInt8Planes = twoPlanes ? 2 : 1;
            return true;
        }
        if (Device.type != DeviceType.CPU) throw new InvalidOperationException("int8 layers run on the CPU only.");
        if (!Int8Conv1d.Accelerated || InFeatures % 32 != 0 || OutFeatures % 16 != 0) return false;
        int outF = checked((int)OutFeatures), inF = checked((int)InFeatures);
        using (torch.NewDisposeScope())
        {
            if (Format == WeightFormat.Int8)
            {
                var q = _weight_qdata!.contiguous().data<sbyte>().ToArray();
                var scale = _weight_scale!.to(ScalarType.Float32).expand(OutFeatures, 1).contiguous().data<float>().ToArray();
                _cpuInt8 = new Int8Conv1d(q, scale, ReadOnlySpan<float>.Empty, outF, inF);
            }
            else
            {
                if (Format == WeightFormat.Dense && DType != ScalarType.Float32) throw new InvalidOperationException($"int8 layers are made from float32 weights, got {DType}.");
                var w = EffectiveWeight(ScalarType.Float32).contiguous().data<float>().ToArray();
                _cpuInt8 = new Int8Conv1d(w, ReadOnlySpan<float>.Empty, outF, inF, 1, 1, 0, 0);
            }
        }
        if (weight is not null)
        {
            _internal_params.Remove("weight");
            weight.Dispose();
            weight = null;
        }
        _cpuInt8Planes = twoPlanes ? 2 : 1;
        if (_weight_qdata is not null)
        {
            _internal_buffers.Remove("_weight_qdata");
            _internal_buffers.Remove("_weight_scale");
            _weight_qdata.Dispose();
            _weight_scale!.Dispose();
            (_weight_qdata, _weight_scale) = (null, null);
        }
        return true;
    }

    /// <summary>
    /// Pack a float weight [out, in] for this int8 layer (a full-weight replacement, as a LoRA adapter's
    /// <c>modules_to_save</c> carries), to pass to <see cref="SetCpuInt8Weight"/>.
    /// </summary>
    internal Int8Conv1d PackCpuInt8Weight(Tensor weight)
    {
        if (_cpuInt8 is null) throw new InvalidOperationException("The layer does not multiply in int8.");
        if (weight.dim() != 2 || weight.shape[0] != OutFeatures || weight.shape[1] != InFeatures)
        {
            throw new ArgumentException($"Weight must be [{OutFeatures},{InFeatures}], got [{string.Join(",", weight.shape)}].");
        }
        using var _ = torch.NewDisposeScope();
        var w = weight.detach().to(ScalarType.Float32).cpu().contiguous().data<float>().ToArray();
        return new Int8Conv1d(w, ReadOnlySpan<float>.Empty, (int)OutFeatures, (int)InFeatures, 1, 1, 0, 0);
    }

    /// <summary>
    /// Multiply by <paramref name="packed"/> (from <see cref="PackCpuInt8Weight"/>) in place of the layer's own
    /// weight, or by the layer's own weight again for null.
    /// </summary>
    internal void SetCpuInt8Weight(Int8Conv1d? packed)
    {
        if (_cpuInt8 is null) throw new InvalidOperationException("The layer does not multiply in int8.");
        if (packed is null)
        {
            if (_cpuInt8Own is not null) (_cpuInt8, _cpuInt8Own) = (_cpuInt8Own, null);
            return;
        }
        if (packed.OutChannels != OutFeatures || packed.InChannels != InFeatures) throw new ArgumentException("The packed weight is for another layer size.");
        _cpuInt8Own ??= _cpuInt8;
        _cpuInt8 = packed;
    }

    /// <summary>
    /// <see cref="UseCpuInt8(bool)"/> for each <see cref="Linear"/> of <paramref name="model"/> whose name matches
    /// <paramref name="names"/>, with two planes where it also matches <paramref name="twoPlanes"/>; the number
    /// switched (0 on a CPU without AVX2).
    /// </summary>
    public static int UseCpuInt8(nn.Module model, Regex names, Regex? twoPlanes = null)
    {
        if (!Int8Conv1d.Accelerated) return 0;
        int count = 0;
        foreach (var (name, module) in model.named_modules())
        {
            if (module is Linear linear && names.IsMatch(name) && linear.UseCpuInt8(twoPlanes?.IsMatch(name) == true)) count++;
        }
        return count;
    }

    /// <summary>The weight in <paramref name="dtype"/> (a temporary for quantized weights).</summary>
    public Tensor EffectiveWeight(ScalarType dtype)
    {
        if (_cpuInt8 is not null) throw new InvalidOperationException("The weight of an int8 layer is packed for its kernel.");
        if (Format == WeightFormat.Dense) return weight!;
        // Only the result outlives the call: the temporaries of every layer would otherwise stay until the
        // caller's dispose scope ends (several GB for float8 across a forward pass).
        using var scope = torch.NewDisposeScope();
        var q = _weight_qdata!;
        Tensor w;
        if (Format == WeightFormat.Int8)
        {
            w = q.to(dtype).mul_(_weight_scale!.to(dtype));
        }
        else
        {
            if (_fp8Table is null || _fp8Table.device != q.device)
            {
                _fp8Table?.Dispose();
                _fp8Table = torch.tensor(Float8E4M3.Table).to(q.device).DetachFromDisposeScope();
            }
            // float8 values are exact in float32; then the scale is applied as torchao's dequantize does.
            w = _fp8Table.index_select(0, q.reshape(-1).to(ScalarType.Int32)).reshape(q.shape).mul_(_weight_scale!.to(ScalarType.Float32));
            if (dtype != ScalarType.Float32) w = w.to(dtype);
        }
        return w.MoveToOuterDisposeScope();
    }

    /// <summary>
    /// Add a LoRA update (PEFT's unmerged form): <c>y = W x + b + B(A x) · scaling</c>, with A (r, in) and B (out, r).
    /// The tensors stay owned by the caller; <see cref="ClearLora"/> removes the update.
    /// </summary>
    public void SetLora(Tensor a, Tensor b, double scaling)
    {
        if (a.dim() != 2 || b.dim() != 2 || a.shape[1] != InFeatures || b.shape[0] != OutFeatures || a.shape[0] != b.shape[1])
        {
            throw new ArgumentException($"LoRA shapes A [{string.Join(",", a.shape)}] / B [{string.Join(",", b.shape)}] do not fit a {InFeatures}→{OutFeatures} layer.");
        }
        (_loraA, _loraB, _loraScaling) = (a, b, scaling);
    }

    public void ClearLora() => (_loraA, _loraB) = (null, null);

    public bool HasLora => _loraA is not null;

    public override Tensor forward(Tensor x)
    {
        Tensor y;
        if (_cpuInt8 is not null)
        {
            y = ForwardCpuInt8(x);
            if (bias is not null) y.add_(bias);
        }
        else if (Format == WeightFormat.Dense)
        {
            y = F.linear(x, weight!, bias);
        }
        else
        {
            using var w = EffectiveWeight(x.dtype);
            y = F.linear(x, w, bias?.to(x.dtype));
        }
        if (_loraA is null) return y;
        return y + F.linear(F.linear(x.to(_loraA.dtype), _loraA), _loraB!) * _loraScaling;
    }

    private unsafe Tensor ForwardCpuInt8(Tensor x)
    {
        if (x.device_type != DeviceType.CPU || x.dtype != ScalarType.Float32)
        {
            throw new ArgumentException($"An int8 layer takes float32 input on the CPU, got {x.dtype} on {x.device}.");
        }
        // The kernel reads rows of InFeatures values: anything else would read or write past the tensors.
        if (x.dim() == 0 || x.shape[^1] != InFeatures)
        {
            throw new ArgumentException($"An int8 layer takes [..., {InFeatures}] input, got [{string.Join(",", x.shape)}].");
        }
        var shape = x.shape.ToArray();
        shape[^1] = OutFeatures;
        var y = torch.empty(shape, ScalarType.Float32);
        long rows = x.numel() / InFeatures;
        if (rows == 0) return y;
        int inF = (int)InFeatures;
        using var xc = x.contiguous();
        var q = Interlocked.Exchange(ref s_spareRows, null) ?? new QuantizedRows();
        try
        {
            QuantizedForward(xc, y, q, rows, inF);
        }
        finally
        {
            if (q.Capacity <= KeptRowBytes) Interlocked.Exchange(ref s_spareRows, q);
        }
        return y;
    }

    private unsafe void QuantizedForward(Tensor xc, Tensor y, QuantizedRows q, long rows, int inF)
    {
        int planes = _cpuInt8Planes;
        q.Reset(inF, checked((int)rows), planes);
        // Tensor.bytes spans the tensor's own (native, unmoving) memory, so its address stays valid after fixed.
        nint src;
        fixed (byte* p = xc.bytes) src = (nint)p;
        Parallel.For(0, (int)((rows + 31) / 32), () => planes == 2 ? new float[inF] : null, (job, _, residual) =>
        {
            for (long r = job * 32L, end = Math.Min(rows, r + 32); r < end; r++)
            {
                var v = new ReadOnlySpan<float>((float*)src + r * inF, inF);
                if (residual is null) q.SetRow((int)r, v);
                else q.SetRow((int)r, v, QuantizedRows.MaxAbs(v), residual);
            }
            return residual;
        }, _ => { });
        fixed (byte* p = y.bytes) _cpuInt8!.Run(q, (float*)p, accumulate: false);
    }
}

/// <summary><c>nn.Embedding</c> (parameter <c>weight</c>), created on <see cref="ModelInit.Device"/>.</summary>
public sealed class Embedding : nn.Module<Tensor, Tensor>
{
    private readonly Parameter weight;

    public Embedding(long count, long dim) : base("Embedding")
    {
        var device = ModelInit.Device;
        weight = nn.Parameter(torch.empty(count, dim, device: device));
        if (device is null || device.type != DeviceType.META)
        {
            using var _ = torch.no_grad();
            weight.normal_();
        }
        RegisterComponents();
    }

    public override Tensor forward(Tensor ids)
    {
        var rows = weight.index_select(0, ids.reshape(-1));
        return rows.reshape(ids.shape.Append(weight.shape[1]).ToArray());
    }
}

/// <summary>float8 e4m3fn (no infinities; 0x7F / 0xFF are NaN) → float32.</summary>
public static class Float8E4M3
{
    public static readonly float[] Table = Enumerable.Range(0, 256).Select(b => Decode((byte)b)).ToArray();

    public static float Decode(byte b)
    {
        int sign = b >> 7, exp = (b >> 3) & 0xF, mant = b & 0x7;
        float value = exp == 0xF && mant == 0x7 ? float.NaN
            : exp == 0 ? mant / 8f * MathF.Pow(2, -6)
            : (1 + mant / 8f) * MathF.Pow(2, exp - 7);
        return sign == 1 ? -value : value;
    }
}

#pragma warning restore IDE1006
