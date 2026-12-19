using TorchSharp;
using static TorchSharp.torch;

namespace IrodoriTts.Model;

/// <summary>
/// Blends two speaker conditions (VOICEVOX's morphing). A condition is the mean of the reference's encoded patches
/// followed by the patches themselves; the means are mixed directly, and the patch sequences after stretching both to
/// a common length (linear interpolation in time) that goes from A's to B's with the rate, so that rate 0 is exactly
/// A's condition and rate 1 exactly B's. A condition of the mean alone (a one-token speaker embedding) stands in for
/// its patches with its mean; two of them blend to one token.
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
        long length = PatchCount(a.shape[0] - 1, b.shape[0] - 1, rate);
        var blended = mean;
        if (length > 0)
        {
            var patches = Stretch(Patches(a), length) * (1 - rate) + Stretch(Patches(b), length) * rate;
            blended = cat([mean, patches], 0);
        }
        var state = blended.to(stateA.dtype)[TensorIndex.None].expand(batch, -1, -1).contiguous();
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
            if (kept.Count < 1) throw new ArgumentException(EmptyCondition);
            return kept;
        }
        var a = Kept(stateA, maskA, dim, Math.Min(maskA.Length, stateA.Length / dim));
        var b = Kept(stateB, maskB, dim, Math.Min(maskB.Length, stateB.Length / dim));
        int length = (int)PatchCount(a.Count - 1, b.Count - 1, rate);
        var result = new float[(length + 1) * dim];
        for (int k = 0; k < dim; k++) result[k] = (float)((1 - rate) * a[0][k] + rate * b[0][k]);
        // The patches, or the mean alone standing in for them.
        var patchesA = a.Count > 1 ? a.GetRange(1, a.Count - 1) : a;
        var patchesB = b.Count > 1 ? b.GetRange(1, b.Count - 1) : b;
        for (int t = 0; t < length; t++)
        {
            var pa = Sample(patchesA, t, length, dim);
            var pb = Sample(patchesB, t, length, dim);
            for (int k = 0; k < dim; k++) result[(t + 1) * dim + k] = (float)((1 - rate) * pa[k] + rate * pb[k]);
        }
        return (result, length + 1);

        // Patch t of `length` read from the patches by linear interpolation, ends kept.
        static double[] Sample(List<float[]> patches, int t, int length, int dim)
        {
            int count = patches.Count;
            double pos = length == 1 ? 0 : t * (count - 1) / (double)(length - 1);
            int i = (int)Math.Floor(pos);
            int j = Math.Min(i + 1, count - 1);
            double w = pos - i;
            var v = new double[dim];
            for (int k = 0; k < dim; k++) v[k] = (1 - w) * patches[i][k] + w * patches[j][k];
            return v;
        }
    }

    private const string EmptyCondition = "A speaker condition to morph needs at least one token.";

    /// <summary>
    /// How many patches the blend has: from A's count to B's with the rate. None when the side that counts has none
    /// (rate 0 with A a one-token condition is exactly A), at least one when both have patches.
    /// </summary>
    private static long PatchCount(long patchesA, long patchesB, double rate)
    {
        long length = (long)Math.Round((1 - rate) * patchesA + rate * patchesB);
        return patchesA > 0 && patchesB > 0 ? Math.Max(1, length) : length;
    }

    /// <summary>The patches of a condition (T, D), or its mean alone standing in for them.</summary>
    private static Tensor Patches(Tensor condition) => condition.shape[0] > 1 ? condition[TensorIndex.Slice(1)] : condition;

    /// <summary>The tokens of the first row that its mask keeps, (T, D) in float32.</summary>
    private static Tensor Valid(Tensor state, Tensor mask)
    {
        var row = state[0].to(ScalarType.Float32);
        var keep = mask[0].to(ScalarType.Bool);
        var kept = row[keep];
        if (kept.shape[0] < 1) throw new ArgumentException(EmptyCondition);
        return kept;
    }

    /// <summary>(T, D) stretched to (length, D) by linear interpolation in time (both ends kept).</summary>
    private static Tensor Stretch(Tensor x, long length)
    {
        if (x.shape[0] == length) return x;
        if (x.shape[0] == 1) return x.expand(length, -1);
        var t = x.transpose(0, 1)[TensorIndex.None];   // (1, D, T)
        var y = nn.functional.interpolate(t, size: [length], mode: InterpolationMode.Linear, align_corners: true);
        return y[0].transpose(0, 1);
    }
}
