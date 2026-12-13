using TensorPrimitives = System.Numerics.Tensors.TensorPrimitives;
using TorchSharp;
using static TorchSharp.torch;

namespace IrodoriTts.Codec;

/// <summary>
/// Snake activation <c>x + 1/(alpha + 1e-9) * sin(alpha * x)^2</c> on the CPU in one pass over memory.
/// </summary>
/// <remarks>
/// LibTorch evaluates the expression one operation at a time, each a full pass over the activation. In the DACVAE
/// decoder the activations are 48 kHz wide (tens of MB per layer), so those passes are bound by memory bandwidth
/// and took about a quarter of the CPU decode. Here each row is processed in blocks that stay in the L1 cache, with
/// the SIMD sin of <see cref="TensorPrimitives"/>, and the rows are spread over threads. The sin is not LibTorch's,
/// so the result differs from <see cref="Snake1d"/>'s generic path by float rounding.
/// </remarks>
internal static class SnakeCpu
{
    /// <summary>Elements per block: 4096 floats (16 KB) per buffer keeps the block's working set in L1.</summary>
    private const int Block = 4096;

    /// <summary>Whether <paramref name="x"/> can take the fused path (a contiguous float32 tensor on the CPU).</summary>
    public static bool Supports(Tensor x) =>
        x.device_type == DeviceType.CPU && x.dtype == ScalarType.Float32 && x.is_contiguous() && x.dim() >= 2;

    /// <summary>
    /// The Snake of <paramref name="x"/> (B, C, ...) as a new tensor. <paramref name="alpha"/> and
    /// <paramref name="invAlpha"/> hold one float per channel.
    /// </summary>
    public static unsafe Tensor Forward(Tensor x, float[] alpha, float[] invAlpha)
    {
        long batch = x.shape[0];
        long channels = x.shape[1];
        if (channels != alpha.Length) throw new ArgumentException($"Snake expects {alpha.Length} channels, got {channels}.");
        long length = x.numel() / (batch * channels);
        var y = torch.empty_like(x);
        // Tensor.bytes spans the tensor's own (native, unmoving) memory, so its address stays valid after fixed.
        nint srcAddress, dstAddress;
        fixed (byte* p = x.bytes) srcAddress = (nint)p;
        fixed (byte* p = y.bytes) dstAddress = (nint)p;
        // One job per row (channel): the decoder has 96 to 1536 of them, enough to keep every core busy.
        Parallel.For(0L, batch * channels, () => new float[Block], (row, _, tmp) =>
        {
            float* src = (float*)srcAddress;
            float* dst = (float*)dstAddress;
            int c = (int)(row % channels);
            float a = alpha[c], inv = invAlpha[c];
            for (long start = 0; start < length; start += Block)
            {
                int n = (int)Math.Min(Block, length - start);
                var input = new ReadOnlySpan<float>(src + row * length + start, n);
                var output = new Span<float>(dst + row * length + start, n);
                var s = tmp.AsSpan(0, n);
                TensorPrimitives.Multiply(input, a, s);              // alpha * x
                TensorPrimitives.Sin(s, s);                          // sin(alpha * x)
                TensorPrimitives.Multiply(s, s, s);                  // sin^2
                TensorPrimitives.MultiplyAdd(s, inv, input, output); // x + sin^2 / alpha
            }
            return tmp;
        }, _ => { });
        return y;
    }
}
