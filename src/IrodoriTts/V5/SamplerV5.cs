using IrodoriTts.Sampling;
using TorchSharp;
using static TorchSharp.torch;

namespace IrodoriTts.V5;

/// <summary>
/// Guidance scale and interval of every condition (port of <c>CfgGuidance</c> in <c>irodori_tts/guidance.py</c>).
/// A condition is guided on <c>min_t &lt;= t &lt;= max_t</c> (t = 1 is noise); voice, style and tags start later.
/// </summary>
public sealed record CfgGuidanceV5
{
    /// <summary>Guidance scale of the transcript's tags when a request does not set one.</summary>
    public const double DefaultTagScale = 5.0;

    public double ScaleText { get; init; } = 3.0;
    public double ScaleSpeaker { get; init; } = 5.0;
    public double ScaleVoice { get; init; } = 3.0;
    public double ScaleStyle { get; init; } = 5.0;
    public double ScaleTag { get; init; } = DefaultTagScale;
    public double MinT { get; init; } = 0.5;
    public double MaxT { get; init; } = 1.0;
    public double MinTVoice { get; init; } = 0.7;
    public double MinTStyle { get; init; } = 0.7;
    public double MinTTag { get; init; } = 0.7;

    public double Scale(string name) => name switch
    {
        "text" => ScaleText,
        "speaker" => ScaleSpeaker,
        "voice" => ScaleVoice,
        "style" => ScaleStyle,
        _ => throw new ArgumentException(name),
    };

    /// <summary>Lower end of the tag interval.</summary>
    public double TagStart => Math.Max(MinTTag, MinT);

    /// <summary>
    /// Whether tags need their own (tag-drop) branch: their scale differs from the text scale, or their interval
    /// starts later than the text interval. Otherwise tags simply follow the text.
    /// </summary>
    public bool NeedsTagBranch
    {
        get
        {
            double text = Math.Max(0.0, ScaleText);
            bool later = text > 0 && MinTTag > MinT;
            return ScaleTag != text || later;
        }
    }
}

/// <summary>Options of <see cref="SamplerV5.SampleEulerRfCfg"/> besides the guidance.</summary>
public sealed class RfOptionsV5
{
    public int NumSteps { get; init; } = 40;
    /// <summary>Independent (every guided condition each step, one packed forward) or Alternating.</summary>
    public CfgGuidanceMode Mode { get; init; } = CfgGuidanceMode.Independent;
    public double? TruncationFactor { get; init; }
    public double? RescaleK { get; init; }
    public double? RescaleSigma { get; init; }
    public bool UseContextKvCache { get; init; } = true;
    public double? SpeakerKvScale { get; init; }
    public int? SpeakerKvMaxLayers { get; init; }
    public double? SpeakerKvMinT { get; init; }
    public TimeScheduleMode TimeScheduleMode { get; init; } = TimeScheduleMode.Linear;
    public double SwayCoeff { get; init; } = -1.0;
    public CancellationToken CancellationToken { get; init; }
}

/// <summary>Euler sampler over the v5 RF ODE with CFG on text, speaker, voice, style and tags (port of v5 <c>rf.py</c>).</summary>
public static class SamplerV5
{
    private const double InitialT = 0.999;

    /// <summary>Flow times of the Euler steps, (num_steps + 1), strictly decreasing to 0, as float32 like Python.</summary>
    public static float[] TimeSchedule(int numSteps, TimeScheduleMode mode, double swayCoeff)
    {
        using var scope = torch.NewDisposeScope();
        var u = torch.linspace(0.0, 1.0, numSteps + 1, dtype: ScalarType.Float32);
        if (mode == TimeScheduleMode.Sway)
        {
            if (!double.IsFinite(swayCoeff)) throw new ArgumentException("sway_coeff must be finite.");
            u = (u + swayCoeff * (torch.cos(0.5 * Math.PI * u) + u - 1.0)).clamp(0.0, 1.0);
        }
        var schedule = ((1.0 - u) * InitialT).data<float>().ToArray();
        for (int i = 0; i + 1 < schedule.Length; i++)
        {
            if (!(schedule[i] > schedule[i + 1])) throw new ArgumentException("t_schedule must be strictly decreasing; adjust num_steps or sway_coeff.");
        }
        return schedule;
    }

    private static void ScaleSpeakerKv(IEnumerable<List<ContextKvV5>> caches, double scale, int? maxLayers)
    {
        foreach (var cache in caches)
        {
            int n = maxLayers is int m ? Math.Max(0, Math.Min(m, cache.Count)) : cache.Count;
            for (int i = 0; i < n; i++)
            {
                cache[i].Entries[2].mul_(scale);
                cache[i].Entries[3].mul_(scale);
            }
        }
    }

    /// <summary>
    /// Euler sampling with classifier-free guidance. <paramref name="latentMask"/> (B, S) marks the frames to
    /// generate; <paramref name="initialNoise"/> (B, S, latent_dim) is the start. <paramref name="untaggedText"/>
    /// are the transcript states and mask without tags (same width as the conditions' text; a row without tags has
    /// an empty mask) — with them, tags get their own scale and interval. Returns (B, S, latent_dim).
    /// </summary>
    public static Tensor SampleEulerRfCfg(TextToLatentV5 model, ConditionsV5 cond, Tensor latentMask, Tensor initialNoise,
        CfgGuidanceV5 guidance, RfOptionsV5 opt, (Tensor State, Tensor Mask)? untaggedText = null)
    {
        using var outer = torch.NewDisposeScope();
        var device = model.Device;
        var dtype = model.DType;
        long batch = cond.BatchSize;
        var xT = initialNoise.to(device).to(dtype);
        if (opt.TruncationFactor is double tf) xT = xT * tf;
        foreach (var v in new[] { guidance.MinT, guidance.MaxT, guidance.MinTVoice, guidance.MinTStyle, guidance.MinTTag })
        {
            if (!double.IsFinite(v)) throw new ArgumentException("cfg_min_t / cfg_max_t values must be finite.");
        }
        var schedule = TimeSchedule(opt.NumSteps, opt.TimeScheduleMode, opt.SwayCoeff);
        var times = schedule.Take(opt.NumSteps).Select(f => (double)f).ToArray();

        // Guided conditions with their scales (in CONDITION_NAMES order), and the branch that drops each of them.
        var scales = new Dictionary<string, double>();
        var order = new List<string>();
        foreach (var name in ConditionsV5.Names)
        {
            double s = guidance.Scale(name);
            if (s > 0 && cond.Mask(name).any().item<bool>())
            {
                scales[name] = s;
                order.Add(name);
            }
        }
        var dropped = ConditionsV5.Names.ToDictionary(n => n, cond.Drop);
        double textScale = scales.GetValueOrDefault("text", 0.0);
        var tagCoefs = times.Select(t =>
            (guidance.TagStart <= t && t <= guidance.MaxT ? guidance.ScaleTag : 0.0)
            - (guidance.MinT <= t && t <= guidance.MaxT ? textScale : 0.0)).ToArray();
        if (untaggedText is (Tensor uState, Tensor uMask) && tagCoefs.Any(c => c != 0.0))
        {
            var rowsWithTags = uMask.any(1);
            long tagged = rowsWithTags.sum().item<long>();
            if (tagged > 0)
            {
                if (tagged != batch)
                {
                    throw new NotSupportedException("Tag guidance for only some rows of a batch is not supported.");
                }
                scales["tag"] = guidance.ScaleTag;
                order.Add("tag");
                dropped["tag"] = cond with { Text = uState, TextMask = uMask };
            }
        }

        var minT = new Dictionary<string, double>
        {
            ["text"] = guidance.MinT,
            ["speaker"] = guidance.MinT,
            ["voice"] = guidance.MinTVoice,
            ["style"] = guidance.MinTStyle,
        };
        var activePerStep = times.Select((t, i) => order
            .Where(name => name == "tag" ? tagCoefs[i] != 0.0 : minT[name] <= t && t <= guidance.MaxT)
            .ToArray()).ToArray();
        var alternatingNames = ConditionsV5.Names.Where(n => scales.ContainsKey(n) || (n == "text" && scales.ContainsKey("tag"))).ToList();

        bool independent = opt.Mode != CfgGuidanceMode.Alternating;
        // Independent CFG packs only the branches active at a step: one bundle (and KV cache) per distinct active set.
        var bundles = new Dictionary<string, ConditionsV5> { ["cond"] = cond };
        if (independent)
        {
            foreach (var names in activePerStep.Where(a => a.Length > 0))
            {
                string key = "packed:" + string.Join(",", names);
                if (bundles.ContainsKey(key)) continue;
                bundles[key] = ConditionsV5.Cat(new[] { cond }.Concat(names.Select(n => dropped[n])).ToList());
            }
        }
        else
        {
            foreach (var name in order) bundles[name] = dropped[name];
        }
        bool useCache = opt.UseContextKvCache || opt.SpeakerKvScale is not null;
        var contextKv = new Dictionary<string, List<ContextKvV5>?>();
        foreach (var (key, bundle) in bundles)
        {
            contextKv[key] = useCache ? model.ProjectContext(bundle) : null;
        }
        if (opt.SpeakerKvScale is double kvs)
        {
            ScaleSpeakerKv(contextKv.Values.OfType<List<ContextKvV5>>(), kvs, opt.SpeakerKvMaxLayers);
        }
        bool speakerKvActive = opt.SpeakerKvScale is not null;

        Tensor Evaluate(string key, Tensor x, Tensor tau, Tensor mask) =>
            model.Velocity(x.to(dtype), tau, bundles[key], mask, contextKv[key]);

        for (int i = 0; i < opt.NumSteps; i++)
        {
            opt.CancellationToken.ThrowIfCancellationRequested();
            float t = schedule[i];
            float tNext = schedule[i + 1];
            Tensor next;
            using (torch.NewDisposeScope())
            {
                var tt = torch.full(new long[] { batch }, t, dtype: dtype, device: device);
                var active = activePerStep[i];
                Tensor v;
                if (active.Length == 0)
                {
                    v = Evaluate("cond", xT, tt, latentMask);
                }
                else if (independent)
                {
                    int mult = 1 + active.Length;
                    var velocities = Evaluate("packed:" + string.Join(",", active),
                        xT.repeat(mult, 1, 1), tt.repeat(mult), latentMask.repeat(mult, 1)).chunk(mult, 0);
                    v = velocities[0];
                    for (int k = 0; k < active.Length; k++)
                    {
                        double scale = active[k] == "tag" ? tagCoefs[i] : scales[active[k]];
                        v = v + scale * (velocities[0] - velocities[k + 1]);
                    }
                }
                else
                {
                    var full = Evaluate("cond", xT, tt, latentMask);
                    v = full;
                    // Alternate among the conditions guided at this step; the tag term rides on the text turn.
                    var turns = alternatingNames.Where(n => active.Contains(n) || (n == "text" && active.Contains("tag"))).ToList();
                    string name = turns[i % turns.Count];
                    if (active.Contains(name))
                    {
                        v = v + scales[name] * (full - Evaluate(name, xT, tt, latentMask));
                    }
                    if (name == "text" && active.Contains("tag"))
                    {
                        v = v + tagCoefs[i] * (full - Evaluate("tag", xT, tt, latentMask));
                    }
                }
                if (opt.RescaleK is double rk && opt.RescaleSigma is double rs)
                {
                    v = Samplers.TemporalScoreRescale(v, xT, t, rk, rs);
                }
                if (speakerKvActive && opt.SpeakerKvMinT is double kvMinT && tNext < kvMinT && t >= kvMinT)
                {
                    ScaleSpeakerKv(contextKv.Values.OfType<List<ContextKvV5>>(), 1.0 / opt.SpeakerKvScale!.Value, opt.SpeakerKvMaxLayers);
                    speakerKvActive = false;
                }
                float dt = tNext - t;
                next = (xT + v * dt).MoveToOuterDisposeScope();
            }
            xT.Dispose();
            xT = next;
        }
        foreach (var cache in contextKv.Values)
        {
            if (cache is null) continue;
            foreach (var c in cache) c.Dispose();
        }
        return xT.MoveToOuterDisposeScope();
    }

    /// <summary>
    /// Linear MeanFlow sampling from flow time 1 to 0 without guidance (port of <c>sample_euler_meanflow</c> in
    /// <c>irodori_tts/meanflow.py</c>): one conditional evaluation per step, the guidance having been distilled
    /// into the model. <paramref name="latentMask"/> (B, S) marks the frames to generate;
    /// <paramref name="initialNoise"/> (B, S, latent_dim) is the start. Returns (B, S, latent_dim).
    /// </summary>
    public static Tensor SampleEulerMeanFlow(TextToLatentV5 model, ConditionsV5 cond, Tensor latentMask, Tensor initialNoise,
        int numSteps, bool useContextKvCache = true, CancellationToken cancellationToken = default)
    {
        if (!model.Config.IsMeanFlow) throw new ArgumentException("SampleEulerMeanFlow requires a MeanFlow model.");
        if (numSteps <= 0) throw new ArgumentException($"MeanFlow num_steps must be positive, got {numSteps}.");
        using var outer = torch.NewDisposeScope();
        var device = model.Device;
        long batch = cond.BatchSize;
        var xT = initialNoise.to(device).to(model.DType);
        var contextKv = useContextKvCache ? model.ProjectContext(cond) : null;
        // As in Python: the schedule, t and the interval length are float32.
        float[] schedule;
        using (var s = torch.linspace(1.0, 0.0, numSteps + 1, dtype: ScalarType.Float32))
        {
            schedule = s.data<float>().ToArray();
        }
        for (int i = 0; i < numSteps; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float t = schedule[i];
            float tNext = schedule[i + 1];
            Tensor next;
            using (torch.NewDisposeScope())
            {
                var tt = torch.full(new long[] { batch }, t, dtype: ScalarType.Float32, device: device);
                var delta = torch.full(new long[] { batch }, t - tNext, dtype: ScalarType.Float32, device: device);
                var v = model.Velocity(xT, tt, cond, latentMask, contextKv, delta);
                float dt = tNext - t;
                next = (xT + v * dt).MoveToOuterDisposeScope();
            }
            xT.Dispose();
            xT = next;
        }
        if (contextKv is not null)
        {
            foreach (var c in contextKv) c.Dispose();
        }
        return xT.MoveToOuterDisposeScope();
    }
}
