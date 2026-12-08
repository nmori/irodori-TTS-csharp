using System.Text.Json.Nodes;

namespace IrodoriTts.V5;

/// <summary>
/// Model configuration of an Irodori-TTS v5 checkpoint (port of <c>ModelConfig</c> in <c>irodori_tts/config.py</c>
/// of the v5 release). v5 changed the architecture: separate voice / style captions, a prefix encoder for
/// continuations, scoped tag tokens appended to the text vocabulary and a tag-aware Duration Predictor.
/// Older checkpoints keep using <see cref="Model.ModelConfig"/>.
/// </summary>
public sealed class ModelConfigV5
{
    /// <summary>Scoped style tags of the v5 text vocabulary, appended after the backbone vocabulary in this order.</summary>
    public static readonly string[] DefaultSpecialTokens =
    [
        "<whisper>", "</whisper>", "<emphasis>", "</emphasis>", "<soft>", "</soft>", "<fast>", "</fast>",
        "<slow>", "</slow>", "<stress>", "</stress>", "<forceful>", "</forceful>",
    ];

    public int PrefixDim { get; init; } = 768;
    public int PrefixLayers { get; init; } = 8;
    public int PrefixHeads { get; init; } = 12;
    public double PrefixMlpRatio { get; init; } = 2.6;
    public int PrefixPatchSize { get; init; } = 4;
    public string FlowParameterization { get; init; } = "rf_velocity";
    public int LatentDim { get; init; } = 32;
    public int ModelDim { get; init; } = 1280;
    public int NumLayers { get; init; } = 12;
    public int NumHeads { get; init; } = 20;
    public double MlpRatio { get; init; } = 2.875;
    public double SpeakerMlpRatio { get; init; } = 2.6;
    public int TextVocabSize { get; init; } = 102400;
    public string[] TextSpecialTokens { get; init; } = DefaultSpecialTokens;
    public string TextTokenizerRepo { get; init; } = "sbintuitions/modernbert-ja-310m";
    public bool TextAddBos { get; init; } = true;
    public double PretrainedProjectorHiddenRatio { get; init; } = 2.0;
    public int TextDim { get; init; } = 512;
    public int CaptionDim { get; init; } = 512;
    public int SpeakerDim { get; init; } = 768;
    public int SpeakerLayers { get; init; } = 8;
    public int SpeakerHeads { get; init; } = 12;
    public int SpeakerPatchSize { get; init; } = 4;
    public int TimestepEmbedDim { get; init; } = 512;
    public int AdalnRank { get; init; } = 192;
    public double NormEps { get; init; } = 1e-5;
    public bool UseDurationPredictor { get; init; }
    public int DurationHiddenDim { get; init; } = 1024;
    public int DurationLayers { get; init; } = 3;

    public bool IsMeanFlow => FlowParameterization.Trim().Equals("meanflow", StringComparison.OrdinalIgnoreCase);

    /// <summary>Base vocabulary plus the special tokens.</summary>
    public int TextVocabSizeResolved => TextVocabSize + TextSpecialTokens.Length;

    /// <summary>
    /// Whether a checkpoint's <c>config_json</c> is a v5 model config. v5 is the first release with a prefix
    /// encoder and appended text special tokens; earlier configs have neither key.
    /// </summary>
    public static bool IsV5(JsonObject flatConfig) =>
        flatConfig.ContainsKey("prefix_dim") && flatConfig.ContainsKey("text_special_tokens");

    /// <summary>Parse the flat config header of an exported v5 checkpoint (model fields and inference settings).</summary>
    public static ModelConfigV5 FromJson(JsonObject json, out InferenceDefaultsV5 defaults)
    {
        int I(string k, int d) => json[k] is JsonNode n ? n.GetValue<int>() : d;
        double D(string k, double d) => json[k] is JsonNode n ? n.GetValue<double>() : d;
        string S(string k, string d) => json[k] is JsonNode n ? n.GetValue<string>() : d;
        bool B(string k, bool d) => json[k] is JsonNode n ? n.GetValue<bool>() : d;

        string[] special = json["text_special_tokens"] is JsonArray arr
            ? arr.Select(x => x!.GetValue<string>()).ToArray()
            : DefaultSpecialTokens;
        if (special.Any(string.IsNullOrEmpty) || special.Distinct(StringComparer.Ordinal).Count() != special.Length)
        {
            throw new InvalidDataException("text_special_tokens must be unique nonempty strings.");
        }
        var cfg = new ModelConfigV5
        {
            PrefixDim = I("prefix_dim", 768),
            PrefixLayers = I("prefix_layers", 8),
            PrefixHeads = I("prefix_heads", 12),
            PrefixMlpRatio = D("prefix_mlp_ratio", 2.6),
            PrefixPatchSize = I("prefix_patch_size", 4),
            FlowParameterization = S("flow_parameterization", "rf_velocity").Trim().ToLowerInvariant(),
            LatentDim = I("latent_dim", 32),
            ModelDim = I("model_dim", 1280),
            NumLayers = I("num_layers", 12),
            NumHeads = I("num_heads", 20),
            MlpRatio = D("mlp_ratio", 2.875),
            SpeakerMlpRatio = D("speaker_mlp_ratio", 2.6),
            TextVocabSize = I("text_vocab_size", 102400),
            TextSpecialTokens = special,
            TextTokenizerRepo = S("text_tokenizer_repo", "sbintuitions/modernbert-ja-310m"),
            TextAddBos = B("text_add_bos", true),
            PretrainedProjectorHiddenRatio = D("pretrained_projector_hidden_ratio", 2.0),
            TextDim = I("text_dim", 512),
            CaptionDim = I("caption_dim", 512),
            SpeakerDim = I("speaker_dim", 768),
            SpeakerLayers = I("speaker_layers", 8),
            SpeakerHeads = I("speaker_heads", 12),
            SpeakerPatchSize = I("speaker_patch_size", 4),
            TimestepEmbedDim = I("timestep_embed_dim", 512),
            AdalnRank = I("adaln_rank", 192),
            NormEps = D("norm_eps", 1e-5),
            UseDurationPredictor = B("use_duration_predictor", false),
            DurationHiddenDim = I("duration_hidden_dim", 1024),
            DurationLayers = I("duration_layers", 3),
        };
        if (cfg.FlowParameterization is not ("rf_velocity" or "meanflow"))
        {
            throw new InvalidDataException($"flow_parameterization must be 'rf_velocity' or 'meanflow', got {cfg.FlowParameterization}.");
        }
        if (cfg.PrefixPatchSize < 1) throw new InvalidDataException("prefix_patch_size must be positive.");
        if (cfg.PrefixDim % cfg.PrefixHeads != 0 || (cfg.PrefixDim / cfg.PrefixHeads) % 2 != 0)
        {
            throw new InvalidDataException("Prefix head dimension must be even.");
        }
        defaults = InferenceDefaultsV5.FromJson(json);
        return cfg;
    }
}

/// <summary>
/// Limits a v5 checkpoint was trained with (port of <c>InferenceDefaults</c> in <c>checkpoint.py</c>), used where a
/// request does not set its own.
/// </summary>
public sealed record InferenceDefaultsV5(
    int MaxTextLen,
    int MaxVoiceLen,
    int MaxStyleLen,
    double MaxRefSeconds,
    int MaxPrefixFrames,
    int MaxClipFrames,
    int MinFrames,
    double? VoiceConditionDropout)
{
    /// <summary>Reference cap, in seconds, for checkpoints trained without one.</summary>
    public const double DefaultMaxRefSeconds = 30.0;

    public static InferenceDefaultsV5 FromJson(JsonObject json)
    {
        int? I(JsonNode? n) => n is null ? null : n.GetValue<int>();
        int maxText = I(json["max_text_len"]) is int t && t > 0 ? t : 1024;
        double refMax = json["ref_max_seconds"] is JsonNode r && r.GetValue<double>() is double rv && double.IsFinite(rv) && rv > 0
            ? rv
            : DefaultMaxRefSeconds;
        var sampling = json["sampling"] as JsonObject;
        return new InferenceDefaultsV5(
            maxText,
            I(json["max_voice_len"]) ?? 256,
            I(json["max_style_len"]) ?? 256,
            refMax,
            I(sampling?["max_prefix_frames"]) ?? 1500,
            I(sampling?["max_clip_frames"]) ?? 1500,
            I(sampling?["min_frames"]) ?? 25,
            json["voice_condition_dropout"] is JsonNode v ? v.GetValue<double>() : null);
    }
}
