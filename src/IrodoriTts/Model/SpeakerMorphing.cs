using TorchSharp;
using static TorchSharp.torch;

namespace IrodoriTts.Model;

/// <summary>
/// Blends two speaker conditions (VOICEVOX's morphing). A condition is the mean of the reference's encoded patches
/// followed by the patches themselves; the means are mixed directly, and the patch sequences after stretching both to
/// a common length (linear interpolation in time) that goes from A's to B's with the rate, so that rate 0 is exactly
/// A's condition and rate 1 exactly B's.
/// </summary>
public static class SpeakerMorphing
{
    /// <summary>
    /// (1 − <paramref name="rate"/>) × A + <paramref name="rate"/> × B, from the first row of each (state (B, T, D),
    /// mask (B, T)), repeated for <paramref name="batch"/> rows; the mask is all true.
    /// </summary>
    public static (Tensor State, Tensor Mask) Blend(Tensor stateA, Tensor maskA, Tensor stateB, Tensor maskB, double rate, long batch)
    {
        if (rate is < 0 or > 1 || double.IsNaN(rate)) throw new ArgumentException("The morph rate must be in [0, 1].");
        using var scope = NewDisposeScope();
        var a = Valid(stateA, maskA);
        var b = Valid(stateB, maskB);
        var mean = a[TensorIndex.Slice(0, 1)] * (1 - rate) + b[TensorIndex.Slice(0, 1)] * rate;
        var pa = a[TensorIndex.Slice(1)];
        var pb = b[TensorIndex.Slice(1)];
        long length = Math.Max(1, (long)Math.Round((1 - rate) * pa.shape[0] + rate * pb.shape[0]));
        var patches = Stretch(pa, length) * (1 - rate) + Stretch(pb, length) * rate;
        var state = cat([mean, patches], 0).to(stateA.dtype)[TensorIndex.None].expand(batch, -1, -1).contiguous();
        var mask = ones([batch, state.shape[1]], dtype: ScalarType.Bool, device: state.device);
        return (state.MoveToOuterDisposeScope(), mask.MoveToOuterDisposeScope());
    }

    /// <summary>
    /// <see cref="Blend(Tensor, Tensor, Tensor, Tensor, double, long)"/> on host arrays: one row each (state (T, dim)
    /// row-major and its mask (T)); the blended tokens ((T', dim)) and their count T'.
    /// </summary>
    public static (float[] State, int Tokens) Blend(float[] stateA, bool[] maskA, float[] stateB, bool[] maskB, int dim, double rate)
    {
        if (rate is < 0 or > 1 || double.IsNaN(rate)) throw new ArgumentException("The morph rate must be in [0, 1].");
        static List<float[]> Kept(float[] state, bool[] mask, int dim, int tokens)
        {
            var kept = new List<float[]>();
            for (int t = 0; t < tokens; t++) if (mask[t]) kept.Add(state.AsSpan(t * dim, dim).ToArray());
            if (kept.Count < 2) throw new ArgumentException("A speaker condition to morph needs a reference of at least one patch.");
            return kept;
        }
        var a = Kept(stateA, maskA, dim, Math.Min(maskA.Length, stateA.Length / dim));
        var b = Kept(stateB, maskB, dim, Math.Min(maskB.Length, stateB.Length / dim));
        int la = a.Count - 1, lb = b.Count - 1;
        int length = Math.Max(1, (int)Math.Round((1 - rate) * la + rate * lb));
        var result = new float[(length + 1) * dim];
        for (int k = 0; k < dim; k++) result[k] = (float)((1 - rate) * a[0][k] + rate * b[0][k]);
        for (int t = 0; t < length; t++)
        {
            var pa = Sample(a, la, t, length, dim);
            var pb = Sample(b, lb, t, length, dim);
            for (int k = 0; k < dim; k++) result[(t + 1) * dim + k] = (float)((1 - rate) * pa[k] + rate * pb[k]);
        }
        return (result, length + 1);

        // Patch t of `length` read from the `count` patches (tokens 1..count) by linear interpolation, ends kept.
        static double[] Sample(List<float[]> tokens, int count, int t, int length, int dim)
        {
            double pos = length == 1 ? 0 : t * (count - 1) / (double)(length - 1);
            int i = (int)Math.Floor(pos);
            int j = Math.Min(i + 1, count - 1);
            double w = pos - i;
            var v = new double[dim];
            for (int k = 0; k < dim; k++) v[k] = (1 - w) * tokens[1 + i][k] + w * tokens[1 + j][k];
            return v;
        }
    }

    /// <summary>The tokens of the first row that its mask keeps, (T, D) in float32.</summary>
    private static Tensor Valid(Tensor state, Tensor mask)
    {
        var row = state[0].to(ScalarType.Float32);
        var keep = mask[0].to(ScalarType.Bool);
        var kept = row[keep];
        if (kept.shape[0] < 2) throw new ArgumentException("A speaker condition to morph needs a reference of at least one patch.");
        return kept;
    }

    /// <summary>(T, D) stretched to (length, D) by linear interpolation in time (both ends kept).</summary>
    private static Tensor Stretch(Tensor x, long length)
    {
        if (x.shape[0] == length) return x;
        var t = x.transpose(0, 1)[TensorIndex.None];   // (1, D, T)
        var y = nn.functional.interpolate(t, size: [length], mode: InterpolationMode.Linear, align_corners: true);
        return y[0].transpose(0, 1);
    }
}
