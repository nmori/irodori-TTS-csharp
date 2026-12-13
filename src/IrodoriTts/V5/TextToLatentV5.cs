using IrodoriTts.Model;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using F = TorchSharp.torch.nn.functional;
using Linear = IrodoriTts.Model.Linear;

namespace IrodoriTts.V5;

// Field names mirror the Python attribute names: TorchSharp derives parameter names from them, which keeps the
// safetensors keys identical to the PyTorch checkpoint.
#pragma warning disable IDE1006

/// <summary>
/// Encoded conditions of a batch of B rows (port of <c>Conditions</c> in <c>irodori_tts/conditions.py</c>).
/// States are (B, S, D) with their own S and D per condition; masks are (B, S) bool. A condition is absent for a
/// row when its mask row is all false: dropping a condition only clears the mask and leaves the state in place.
/// </summary>
public sealed record ConditionsV5(
    Tensor Text, Tensor TextMask,
    Tensor Speaker, Tensor SpeakerMask,
    Tensor Voice, Tensor VoiceMask,
    Tensor Style, Tensor StyleMask,
    Tensor Prefix, Tensor PrefixMask, Tensor PrefixPositions, Tensor TargetStart)
{
    /// <summary>Condition names that guidance can drop, in the order of <c>CONDITION_NAMES</c>.</summary>
    public static readonly string[] Names = ["text", "speaker", "voice", "style"];

    public Tensor Mask(string name) => name switch
    {
        "text" => TextMask,
        "speaker" => SpeakerMask,
        "voice" => VoiceMask,
        "style" => StyleMask,
        _ => throw new ArgumentException($"Unknown condition: {name}"),
    };

    /// <summary>The conditions with <paramref name="name"/> dropped for every row.</summary>
    public ConditionsV5 Drop(string name) => name switch
    {
        "text" => this with { TextMask = torch.zeros_like(TextMask) },
        "speaker" => this with { SpeakerMask = torch.zeros_like(SpeakerMask) },
        "voice" => this with { VoiceMask = torch.zeros_like(VoiceMask) },
        "style" => this with { StyleMask = torch.zeros_like(StyleMask) },
        _ => throw new ArgumentException($"Unknown condition: {name}"),
    };

    /// <summary>Concatenate along the batch axis (every part must have the same widths).</summary>
    public static ConditionsV5 Cat(IReadOnlyList<ConditionsV5> parts)
    {
        Tensor C(Func<ConditionsV5, Tensor> f) => torch.cat(parts.Select(f).ToList(), 0);
        return new ConditionsV5(
            C(c => c.Text), C(c => c.TextMask),
            C(c => c.Speaker), C(c => c.SpeakerMask),
            C(c => c.Voice), C(c => c.VoiceMask),
            C(c => c.Style), C(c => c.StyleMask),
            C(c => c.Prefix), C(c => c.PrefixMask), C(c => c.PrefixPositions), C(c => c.TargetStart));
    }

    public long BatchSize => Text.shape[0];
}

/// <summary>Projected keys / values of every condition context of one diffusion block.</summary>
/// <remarks>Order: text k/v, speaker k/v, voice k/v, style k/v, prefix k/v (speaker at 2 and 3, as in Python).</remarks>
public sealed class ContextKvV5(Tensor[] entries) : IDisposable
{
    public Tensor[] Entries { get; } = entries;

    public void Dispose()
    {
        foreach (var t in Entries) t.Dispose();
    }
}

/// <summary>Helpers of <c>irodori_tts/layers.py</c> (v5) that differ from the v4 port.</summary>
public static class LayersV5
{
    /// <summary>Rotate <paramref name="x"/> (B, S, H, Dh) by per-row <paramref name="positions"/> (B, S).</summary>
    public static Tensor Rotary(Tensor x, Tensor positions)
    {
        long dim = x.shape[^1];
        var inv = torch.pow(10000.0, -torch.arange(0, dim, 2, dtype: ScalarType.Float32, device: x.device) / dim);
        var angle = positions.to(ScalarType.Float32)[TensorIndex.Colon, TensorIndex.Colon, TensorIndex.None] * inv;
        var cos = angle.cos()[TensorIndex.Colon, TensorIndex.Colon, TensorIndex.None];
        var sin = angle.sin()[TensorIndex.Colon, TensorIndex.Colon, TensorIndex.None];
        var xf = x.to(ScalarType.Float32);
        var a = xf[TensorIndex.Ellipsis, TensorIndex.Slice(0, null, 2)];
        var b = xf[TensorIndex.Ellipsis, TensorIndex.Slice(1, null, 2)];
        return torch.stack(new[] { a * cos - b * sin, a * sin + b * cos }, -1).flatten(-2).to(x.dtype);
    }

    /// <summary>Apply <see cref="Rotary"/> to the first half of the heads; the other half carries no position.</summary>
    public static Tensor HalfRotary(Tensor x, Tensor positions)
    {
        var parts = x.chunk(2, -2);
        return torch.cat(new[] { Rotary(parts[0], positions), parts[1] }, -2);
    }

    /// <summary>
    /// Patch along the sequence axis: seq (B, S, D) → (B, ceil(S / p), D * p), mask (B, S) → any() over each patch.
    /// Invalid frames are zeroed and the last patch is padded, so every real frame stays available.
    /// </summary>
    public static (Tensor Seq, Tensor Mask) PatchSequenceWithMask(Tensor seq, Tensor mask, int patchSize)
    {
        if (patchSize < 1) throw new ArgumentException("patch_size must be positive");
        long bsz = seq.shape[0], seqLen = seq.shape[1], dim = seq.shape[2];
        seq = seq.masked_fill(mask.logical_not().unsqueeze(-1), 0);
        long padding = seqLen > 0 ? ((-seqLen % patchSize) + patchSize) % patchSize : patchSize;
        if (padding > 0)
        {
            seq = F.pad(seq, new long[] { 0, 0, 0, padding });
            mask = F.pad(mask, new long[] { 0, padding });
        }
        return (seq.reshape(bsz, -1, dim * patchSize), mask.reshape(bsz, -1, patchSize).any(-1));
    }

    /// <summary>Mean of <paramref name="state"/> (B, S, D) over the valid positions; zero for a row without any.</summary>
    public static Tensor MaskedMean(Tensor state, Tensor mask)
    {
        var maskF = mask.unsqueeze(-1).to(state.dtype);
        var denom = maskF.sum(1).clamp_min(1.0);
        return (state * maskF).sum(1) / denom;
    }

    /// <summary>Prepend one global summary token computed as the masked mean over time.</summary>
    public static (Tensor State, Tensor Mask) PrependMaskedMeanToken(Tensor state, Tensor mask)
    {
        var maskF = mask.unsqueeze(-1).to(state.dtype);
        var denom = maskF.sum(1, keepdim: true).clamp_min(1.0);
        var meanToken = (state * maskF).sum(1, keepdim: true) / denom;
        var hasAny = mask.any(1, keepdim: true);
        return (torch.cat(new[] { meanToken, state }, 1), torch.cat(new[] { hasAny, mask }, 1));
    }
}

/// <summary>Transformer encoder over patched codec latents (speaker reference and preceding audio).</summary>
public sealed class LatentEncoderV5 : nn.Module<Tensor, Tensor, Tensor>
{
    private readonly Linear in_proj;
    private readonly ModuleList<TextBlock> blocks;
    private readonly Rope.Cache _rope;

    public LatentEncoderV5(int inDim, int dim, int layers, int heads, double mlpRatio, double normEps) : base(nameof(LatentEncoderV5))
    {
        in_proj = new Linear(inDim, dim, hasBias: true);
        // TextBlock is the v4 port of EncoderBlock (attention_norm / attention / mlp_norm / mlp), unchanged in v5.
        blocks = new ModuleList<TextBlock>(Enumerable.Range(0, layers).Select(_ => new TextBlock(dim, heads, mlpRatio, normEps)).ToArray());
        _rope = new Rope.Cache(dim / heads);
        RegisterComponents();
    }

    public override Tensor forward(Tensor latent, Tensor mask)
    {
        var x = in_proj.forward(latent) / 6.0;
        var maskF = ModelOps.MaskF(mask, x.dtype);
        x = x * maskF;
        var freqs = _rope.Get(x.shape[1], x.device);
        foreach (var block in blocks)
        {
            x = block.forward(x, mask, freqs);
            x = x * maskF;
        }
        return x * maskF;
    }
}

/// <summary>
/// Joint attention over the target latents and the text, speaker, voice, style and preceding-audio contexts.
/// Target frames and preceding-audio patches share one position axis in frames (rotary on half of the heads).
/// </summary>
public sealed class JointAttentionV5 : nn.Module
{
    private readonly Linear wq, wk, wv, wk_text, wv_text, wk_speaker, wv_speaker, gate, wo;
    private readonly Linear wk_voice, wv_voice, wk_style, wv_style, wk_latent, wv_latent;
    private readonly RMSNorm q_norm, k_norm;
    private readonly int _dim, _heads, _headDim;

    public JointAttentionV5(ModelConfigV5 cfg) : base(nameof(JointAttentionV5))
    {
        _dim = cfg.ModelDim;
        _heads = cfg.NumHeads;
        if (_dim % _heads != 0) throw new ArgumentException($"dim={_dim} must be divisible by heads={_heads}");
        _headDim = _dim / _heads;
        if (_headDim % 2 != 0) throw new ArgumentException("head_dim must be even for RoPE");
        wq = new Linear(_dim, _dim, hasBias: false);
        wk = new Linear(_dim, _dim, hasBias: false);
        wv = new Linear(_dim, _dim, hasBias: false);
        wk_text = new Linear(cfg.TextDim, _dim, hasBias: false);
        wv_text = new Linear(cfg.TextDim, _dim, hasBias: false);
        wk_speaker = new Linear(cfg.SpeakerDim, _dim, hasBias: false);
        wv_speaker = new Linear(cfg.SpeakerDim, _dim, hasBias: false);
        gate = new Linear(_dim, _dim, hasBias: false);
        wo = new Linear(_dim, _dim, hasBias: false);
        q_norm = new RMSNorm(new long[] { _heads, _headDim }, cfg.NormEps);
        k_norm = new RMSNorm(new long[] { _heads, _headDim }, cfg.NormEps);
        wk_voice = new Linear(cfg.CaptionDim, _dim, hasBias: false);
        wv_voice = new Linear(cfg.CaptionDim, _dim, hasBias: false);
        wk_style = new Linear(cfg.CaptionDim, _dim, hasBias: false);
        wv_style = new Linear(cfg.CaptionDim, _dim, hasBias: false);
        wk_latent = new Linear(cfg.PrefixDim, _dim, hasBias: false);
        wv_latent = new Linear(cfg.PrefixDim, _dim, hasBias: false);
        RegisterComponents();
    }

    private Tensor Heads(Tensor x) => x.unflatten(x.dim() - 1, new long[] { _heads, _headDim });

    /// <summary>Projected keys / values of every context; they depend on the condition states only.</summary>
    public ContextKvV5 ProjectContext(ConditionsV5 c)
    {
        var entries = new Tensor[10];
        (Tensor State, Linear K, Linear V)[] contexts =
        [
            (c.Text, wk_text, wv_text),
            (c.Speaker, wk_speaker, wv_speaker),
            (c.Voice, wk_voice, wv_voice),
            (c.Style, wk_style, wv_style),
        ];
        for (int i = 0; i < contexts.Length; i++)
        {
            var (state, k, v) = contexts[i];
            entries[2 * i] = k_norm.forward(Heads(k.forward(state)));
            entries[2 * i + 1] = Heads(v.forward(state));
        }
        var kp = k_norm.forward(Heads(wk_latent.forward(c.Prefix)));
        entries[8] = LayersV5.HalfRotary(kp, c.PrefixPositions);
        entries[9] = Heads(wv_latent.forward(c.Prefix));
        return new ContextKvV5(entries);
    }

    /// <param name="x">Target frames (B, S, dim).</param>
    /// <param name="keyMask">(B, 1, 1, S + every context) concatenated key mask.</param>
    public Tensor Forward(Tensor x, ConditionsV5 c, Tensor keyMask, ContextKvV5 context)
    {
        long b = x.shape[0], n = x.shape[1];
        var positions = c.TargetStart[TensorIndex.Colon, TensorIndex.None] + torch.arange(n, device: x.device)[TensorIndex.None];
        var q = LayersV5.HalfRotary(q_norm.forward(wq.forward(x).reshape(b, n, _heads, _headDim)), positions);
        var k = LayersV5.HalfRotary(k_norm.forward(wk.forward(x).reshape(b, n, _heads, _headDim)), positions);
        var v = wv.forward(x).reshape(b, n, _heads, _headDim);
        var keys = new List<Tensor> { k };
        var values = new List<Tensor> { v };
        for (int i = 0; i < context.Entries.Length; i += 2)
        {
            keys.Add(context.Entries[i]);
            values.Add(context.Entries[i + 1]);
        }
        var y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            torch.cat(keys, 1).transpose(1, 2),
            torch.cat(values, 1).transpose(1, 2),
            keyMask);
        y = y.transpose(1, 2).reshape(b, n, _dim) * torch.sigmoid(gate.forward(x));
        return wo.forward(y);
    }
}

public sealed class DiffusionBlockV5 : nn.Module
{
    private readonly JointAttentionV5 attention;
    private readonly SwiGLU mlp;
    private readonly LowRankAdaLN attention_adaln, mlp_adaln;

    public JointAttentionV5 Attention => attention;

    public DiffusionBlockV5(ModelConfigV5 cfg) : base(nameof(DiffusionBlockV5))
    {
        attention = new JointAttentionV5(cfg);
        mlp = new SwiGLU(cfg.ModelDim, (int)(cfg.ModelDim * cfg.MlpRatio));
        int rank = Math.Max(1, Math.Min(cfg.AdalnRank, cfg.ModelDim));
        attention_adaln = new LowRankAdaLN(cfg.ModelDim, rank, cfg.NormEps);
        mlp_adaln = new LowRankAdaLN(cfg.ModelDim, rank, cfg.NormEps);
        RegisterComponents();
    }

    public Tensor Forward(Tensor x, Tensor condEmbed, ConditionsV5 c, Tensor keyMask, ContextKvV5 context)
    {
        var (h, attnGate) = attention_adaln.forward(x, condEmbed);
        x = x + attnGate * attention.Forward(h, c, keyMask, context);
        var (h2, mlpGate) = mlp_adaln.forward(x, condEmbed);
        return x + mlpGate * mlp.forward(h2);
    }
}

/// <summary>
/// The Irodori-TTS v5 model (port of <c>TextToLatentRFDiT</c> in the v5 <c>irodori_tts/model.py</c>, inference path):
/// a diffusion Transformer over codec latents conditioned on a transcript, a speaker reference, voice and style
/// captions and the audio that precedes the target, with a Duration Predictor.
/// </summary>
public sealed class TextToLatentV5 : nn.Module
{
    private readonly PretrainedTextBackbone pretrained_text_backbone;
    private readonly PretrainedConditionProjector text_encoder;
    private readonly PretrainedConditionProjector caption_encoder;
    private readonly RMSNorm caption_norm;
    private readonly LatentEncoderV5 speaker_encoder;
    private readonly RMSNorm text_norm;
    private readonly RMSNorm speaker_norm;
    private readonly DurationPredictorV5? duration_predictor;
    private readonly Sequential cond_module;
    private readonly Sequential? delta_cond_module;
    private readonly Linear in_proj;
    private readonly ModuleList<DiffusionBlockV5> blocks;
    private readonly RMSNorm out_norm;
    private readonly Linear out_proj;
    private readonly PretrainedTextBackbone pretrained_caption_backbone;
    private readonly PretrainedConditionProjector style_encoder;
    private readonly RMSNorm style_norm;
    private readonly LatentEncoderV5 prefix_encoder;
    private readonly RMSNorm prefix_norm;

    public ModelConfigV5 Config { get; }

    public TextToLatentV5(ModelConfigV5 cfg, IPretrainedBackboneConfig backboneConfig) : base(nameof(TextToLatentV5))
    {
        Config = cfg;
        if (backboneConfig is ModernBertConfig mb && mb.VocabSize != cfg.TextVocabSizeResolved)
        {
            throw new InvalidDataException(
                $"Backbone vocabulary ({mb.VocabSize}) does not match text_vocab_size + special tokens ({cfg.TextVocabSizeResolved}).");
        }
        pretrained_text_backbone = new PretrainedTextBackbone(backboneConfig);
        int hidden = pretrained_text_backbone.HiddenSize;
        PretrainedConditionProjector Projector(int outDim) =>
            new(hidden, outDim, "residual_mlp", cfg.PretrainedProjectorHiddenRatio, cfg.NormEps);
        text_encoder = Projector(cfg.TextDim);
        caption_encoder = Projector(cfg.CaptionDim);
        caption_norm = new RMSNorm(cfg.CaptionDim, cfg.NormEps);
        speaker_encoder = new LatentEncoderV5(cfg.LatentDim * cfg.SpeakerPatchSize, cfg.SpeakerDim, cfg.SpeakerLayers,
            cfg.SpeakerHeads, cfg.SpeakerMlpRatio, cfg.NormEps);
        text_norm = new RMSNorm(cfg.TextDim, cfg.NormEps);
        speaker_norm = new RMSNorm(cfg.SpeakerDim, cfg.NormEps);
        if (cfg.UseDurationPredictor)
        {
            duration_predictor = new DurationPredictorV5(cfg);
        }
        cond_module = TimestepMlp(cfg);
        if (cfg.IsMeanFlow) delta_cond_module = TimestepMlp(cfg);
        in_proj = new Linear(cfg.LatentDim, cfg.ModelDim);
        blocks = new ModuleList<DiffusionBlockV5>(Enumerable.Range(0, cfg.NumLayers).Select(_ => new DiffusionBlockV5(cfg)).ToArray());
        out_norm = new RMSNorm(cfg.ModelDim, cfg.NormEps);
        out_proj = new Linear(cfg.ModelDim, cfg.LatentDim);
        pretrained_caption_backbone = new PretrainedTextBackbone(backboneConfig);
        style_encoder = Projector(cfg.CaptionDim);
        style_norm = new RMSNorm(cfg.CaptionDim, cfg.NormEps);
        prefix_encoder = new LatentEncoderV5(cfg.LatentDim * cfg.PrefixPatchSize, cfg.PrefixDim, cfg.PrefixLayers,
            cfg.PrefixHeads, cfg.PrefixMlpRatio, cfg.NormEps);
        prefix_norm = new RMSNorm(cfg.PrefixDim, cfg.NormEps);
        RegisterComponents();
    }

    private static Sequential TimestepMlp(ModelConfigV5 cfg) => nn.Sequential(
        new Linear(cfg.TimestepEmbedDim, cfg.ModelDim, hasBias: false),
        nn.SiLU(),
        new Linear(cfg.ModelDim, cfg.ModelDim, hasBias: false),
        nn.SiLU(),
        new Linear(cfg.ModelDim, cfg.ModelDim * 3, hasBias: false));

    public DurationPredictorV5? DurationPredictor => duration_predictor;

    public Device Device => in_proj.Device;

    public ScalarType DType => in_proj.DType;

    /// <summary>
    /// Encode token ids with a backbone and projector. The present input is encoded with a mask that has at least
    /// one valid token (an all-masked pretrained attention is avoided), then the output is masked with the real mask.
    /// </summary>
    private static Tensor EncodeTokens(PretrainedConditionProjector projector, PretrainedTextBackbone backbone, Tensor ids, Tensor mask)
    {
        var safeMask = mask.clone();
        safeMask[TensorIndex.Colon, 0] = safeMask[TensorIndex.Colon, 0].logical_or(safeMask.any(1).logical_not());
        var state = projector.forward(backbone.forward(ids, safeMask), safeMask);
        return state * mask.unsqueeze(-1).to(state.dtype);
    }

    /// <summary>Transcript states (B, S, text_dim).</summary>
    public Tensor EncodeText(Tensor ids, Tensor mask) =>
        text_norm.forward(EncodeTokens(text_encoder, pretrained_text_backbone, ids, mask));

    public Tensor EncodeVoice(Tensor ids, Tensor mask) =>
        caption_norm.forward(EncodeTokens(caption_encoder, pretrained_caption_backbone, ids, mask));

    public Tensor EncodeStyle(Tensor ids, Tensor mask) =>
        style_norm.forward(EncodeTokens(style_encoder, pretrained_caption_backbone, ids, mask));

    /// <summary>Speaker states with the summary token prepended, from reference latents (B, S, latent_dim).</summary>
    public (Tensor State, Tensor Mask) EncodeSpeaker(Tensor refLatent, Tensor refMask)
    {
        var (patched, mask) = LayersV5.PatchSequenceWithMask(refLatent, refMask, Config.SpeakerPatchSize);
        var state = speaker_norm.forward(speaker_encoder.forward(patched, mask));
        return LayersV5.PrependMaskedMeanToken(state, mask);
    }

    /// <summary>
    /// Encode the audio preceding the target: latents (B, S, latent_dim), mask (B, S). Returns the patch states,
    /// their mask, their positions in frames and the target start (the real length of that audio).
    /// </summary>
    public (Tensor State, Tensor Mask, Tensor Positions, Tensor TargetStart) EncodePrefix(Tensor latent, Tensor mask)
    {
        var targetStart = mask.sum(1);
        var (patched, patchMask) = LayersV5.PatchSequenceWithMask(latent, mask, Config.PrefixPatchSize);
        var positions = (torch.arange(patched.shape[1], device: latent.device) * Config.PrefixPatchSize)[TensorIndex.None]
            .repeat(latent.shape[0], 1);
        var state = prefix_norm.forward(prefix_encoder.forward(patched, patchMask));
        return (state, patchMask, positions, targetStart);
    }

    /// <summary>Every block's projected condition keys / values.</summary>
    public List<ContextKvV5> ProjectContext(ConditionsV5 c) => blocks.Select(b => b.Attention.ProjectContext(c)).ToList();

    private Tensor TimestepCondition(Tensor t, Tensor? deltaT, ScalarType dtype)
    {
        var condEmbed = cond_module.forward(ModelOps.TimestepEmbedding(t, Config.TimestepEmbedDim).to(dtype));
        if (delta_cond_module is not null)
        {
            if (deltaT is null) throw new ArgumentException("delta_t is required for a MeanFlow forward pass.");
            condEmbed = condEmbed + delta_cond_module.forward(ModelOps.TimestepEmbedding(deltaT, Config.TimestepEmbedDim).to(dtype));
        }
        else if (deltaT is not null)
        {
            throw new ArgumentException("delta_t was provided to an RF velocity model.");
        }
        return condEmbed[TensorIndex.Colon, TensorIndex.None, TensorIndex.Colon];
    }

    /// <summary>
    /// Velocity for noisy latents <paramref name="xT"/> (B, S, latent_dim) at flow times <paramref name="t"/> (B,)
    /// under encoded conditions; zero outside <paramref name="latentMask"/>.
    /// </summary>
    public Tensor Velocity(Tensor xT, Tensor t, ConditionsV5 c, Tensor latentMask, IReadOnlyList<ContextKvV5>? contextKv = null, Tensor? deltaT = null)
    {
        var condEmbed = TimestepCondition(t, deltaT, xT.dtype);
        var keyMask = torch.cat(new[] { latentMask, c.TextMask, c.SpeakerMask, c.VoiceMask, c.StyleMask, c.PrefixMask }, 1)
            [TensorIndex.Colon, TensorIndex.None, TensorIndex.None, TensorIndex.Colon];
        var x = in_proj.forward(xT);
        for (int i = 0; i < blocks.Count; i++)
        {
            // Free each block's intermediates right away (TorchSharp releases tensors only when their dispose
            // scope ends); this keeps peak memory at one block instead of all blocks.
            Tensor next;
            using (torch.NewDisposeScope())
            {
                ContextKvV5? own = contextKv is null ? blocks[i].Attention.ProjectContext(c) : null;
                next = blocks[i].Forward(x, condEmbed, c, keyMask, contextKv?[i] ?? own!).MoveToOuterDisposeScope();
            }
            if (i > 0) x.Dispose();
            x = next;
        }
        x = out_proj.forward(out_norm.forward(x)).to(xT.dtype);
        return x * latentMask.unsqueeze(-1).to(x.dtype);
    }

    /// <summary>Duration Predictor output for encoded conditions: <c>log1p(frames)</c> per row, (B,) float32.</summary>
    public Tensor DurationLogFrames(ConditionsV5 c, Tensor textIds)
    {
        if (duration_predictor is null) throw new InvalidOperationException("Duration predictor is disabled for this model.");
        return duration_predictor.Forward(c.Text, c.TextMask, textIds, c.Speaker, c.SpeakerMask.any(1),
            LayersV5.MaskedMean(c.Voice, c.VoiceMask), LayersV5.MaskedMean(c.Style, c.StyleMask)).to(ScalarType.Float32);
    }
}

#pragma warning restore IDE1006
