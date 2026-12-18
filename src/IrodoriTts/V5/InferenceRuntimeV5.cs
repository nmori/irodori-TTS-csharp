using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json.Nodes;
using IrodoriTts.Audio;
using IrodoriTts.Codec;
using IrodoriTts.IO;
using IrodoriTts.Model;
using IrodoriTts.Sampling;
using IrodoriTts.Text;
using TorchSharp;
using static TorchSharp.torch;

namespace IrodoriTts.V5;

/// <summary>
/// Cached, thread-safe inference runtime of Irodori-TTS v5 checkpoints (port of <c>InferenceRuntime</c> in the v5
/// <c>irodori_tts/inference_runtime.py</c>). One request at a time, its candidates in one batch.
/// </summary>
/// <remarks>
/// Not ported yet: <see cref="SpeakerUncondMode.Noise"/>, continuations (the model is
/// conditioned on an empty history) and the SilentCipher watermark.
/// </remarks>
public sealed class InferenceRuntimeV5 : IDisposable
{
    /// <summary>Default sampling steps of a Rectified Flow checkpoint (Python <c>DEFAULT_RF_STEPS</c>).</summary>
    public const int DefaultRfSteps = 40;
    /// <summary>Default sampling steps of a MeanFlow checkpoint (Python <c>DEFAULT_MEANFLOW_STEPS</c>).</summary>
    public const int DefaultMeanFlowSteps = 4;


    private readonly object _lock = new();
    private readonly TextToLatentV5 _model;
    private readonly TextConditionEncoderV5 _encoder;
    private readonly DacVaeCodec _codec;
    private readonly Device _modelDevice;
    private readonly InferenceDefaultsV5 _defaults;
    private readonly ReferenceLatentCache _refCache;
    private readonly LoraAdapterSet _lora;

    public ModelConfigV5 ModelConfig => _model.Config;
    public InferenceDefaultsV5 Defaults => _defaults;
    public int SampleRate => _codec.SampleRate;
    /// <summary>The codec, for sharing with another runtime (<see cref="RuntimeOptions.SharedCodec"/>).</summary>
    public DacVaeCodec Codec => _codec;

    /// <summary>
    /// Latent frames in the first decoder pass when <see cref="SamplingRequest.OnAudioChunk"/> is set
    /// (25 = 1 s of audio).
    /// </summary>
    public int StreamFirstChunkFrames { get; set; } = 25;

    /// <summary>Diagnostics: receives the sampled latents (rows, frames, latent_dim) on the CPU before decoding.</summary>
    public Action<Tensor>? LatentTap { get; set; }

    private InferenceRuntimeV5(TextToLatentV5 model, TextConditionEncoderV5 encoder, DacVaeCodec codec, Device modelDevice,
        InferenceDefaultsV5 defaults, ReferenceLatentCache refCache)
    {
        _model = model;
        _encoder = encoder;
        _codec = codec;
        _modelDevice = modelDevice;
        _defaults = defaults;
        _refCache = refCache;
        _lora = new LoraAdapterSet(model, modelDevice, model.DType);
    }

    /// <summary>Whether the checkpoint at <paramref name="checkpoint"/> is a v5 model (reads only its header).</summary>
    public static bool IsV5Checkpoint(string checkpoint)
    {
        using var st = new SafeTensorsFile(checkpoint);
        return st.Metadata.TryGetValue("config_json", out var json) && ModelConfigV5.IsV5(JsonNode.Parse(json)!.AsObject());
    }

    public static InferenceRuntimeV5 Load(RuntimeOptions options)
    {
        NativeAllocator.Tune();
        var modelDevice = torch.device(options.ModelDevice);
        var codecDevice = torch.device(options.CodecDevice);
        var modelDType = InferenceRuntime.ResolveDType(options.ModelPrecision, modelDevice);
        var codecDType = InferenceRuntime.ResolveCodecDType(options.CodecPrecision, codecDevice);
        if (modelDevice.type == DeviceType.CUDA)
        {
            torch.backends.cuda.matmul.allow_tf32 = options.ModelPrecision.Trim().Equals("tf32", StringComparison.OrdinalIgnoreCase);
        }

        using var st = new SafeTensorsFile(options.Checkpoint);
        var quantization = QuantizedCheckpoint.Read(st);
        if (!st.Metadata.TryGetValue("config_json", out var configJson))
        {
            throw new InvalidDataException($"Missing required metadata field 'config_json' in checkpoint: {options.Checkpoint}");
        }
        var cfg = ModelConfigV5.FromJson(JsonNode.Parse(configJson)!.AsObject(), out var defaults);
        if (!st.Metadata.TryGetValue("text_encoder_config_json", out var encoderJson))
        {
            throw new InvalidDataException($"Missing required metadata field 'text_encoder_config_json' in checkpoint: {options.Checkpoint}");
        }
        var backboneCfg = PretrainedBackboneConfig.FromJson(JsonNode.Parse(encoderJson)!.AsObject());

        TextToLatentV5 model;
        using (torch.no_grad())
        {
            using (ModelInit.OnMeta())
            {
                model = new TextToLatentV5(cfg, backboneCfg);
            }
            var quantizedKeys = quantization?.Apply(model, st) ?? new HashSet<string>();
            ModelInit.Materialize(model, modelDType);
            var skipped = new HashSet<string>(quantizedKeys) { DurationPredictorV5.BracketCodesKey };
            var unexpected = WeightLoader.Load(model, k => st.Contains(k) ? st.Read(k) : null,
                st.Keys.Where(k => !skipped.Contains(k)), readInto: st.TryReadInto);
            if (unexpected.Count > 0)
            {
                Trace.TraceWarning($"Ignoring {unexpected.Count} unexpected checkpoint tensors, e.g. {string.Join(", ", unexpected.Take(5))}");
            }
            if (model.DurationPredictor is DurationPredictorV5 dp)
            {
                if (!st.Contains(DurationPredictorV5.BracketCodesKey))
                {
                    throw new InvalidDataException($"Checkpoint lacks {DurationPredictorV5.BracketCodesKey}.");
                }
                using var codes = st.Read(DurationPredictorV5.BracketCodesKey);
                dp.SetBracketCodes(codes.to(ScalarType.Int8).cpu().data<sbyte>().ToArray());
            }
        }
        model.eval();
        model.to(modelDevice);
        if (InferenceRuntime.IsInt8(options.ModelPrecision)) Linear.UseCpuInt8(model, InferenceRuntime.Int8Layers, InferenceRuntime.Int8TwoPlaneLayers);

        var tokenizerDir = options.TokenizerDirectory ?? ResolveTokenizerDirectory(options.Checkpoint)
            ?? throw new FileNotFoundException(
                $"No tokenizer/ directory found next to the checkpoint. Download tokenizer.json for '{cfg.TextTokenizerRepo}' and set TokenizerDirectory.");
        var tokenizer = new TextTokenizer(SubwordTokenizer.FromDirectory(tokenizerDir), cfg.TextAddBos);
        // The tag tokens are added tokens of the bundled tokenizer, with the ids after the base vocabulary.
        for (int i = 0; i < cfg.TextSpecialTokens.Length; i++)
        {
            if (!tokenizer.Encode(cfg.TextSpecialTokens[i]).Contains(cfg.TextVocabSize + i))
            {
                throw new InvalidDataException(
                    $"The tokenizer does not encode {cfg.TextSpecialTokens[i]} as token {cfg.TextVocabSize + i}; use the tokenizer bundled with the v5 checkpoint.");
            }
        }

        var codec = options.LoadCodec(codecDevice, codecDType);
        if (cfg.LatentDim != codec.LatentDim)
        {
            codec.Dispose();
            throw new InvalidDataException($"Latent dimension mismatch: checkpoint latent_dim={cfg.LatentDim} but codec latent_dim={codec.LatentDim}.");
        }
        var refCache = new ReferenceLatentCache(directory: options.ReferenceCacheDirectory,
            encoderId: ReferenceLatentCache.DescribeEncoder([options.CodecWeights], $"torch|{codecDevice}|{codecDType}"));
        return new InferenceRuntimeV5(model, new TextConditionEncoderV5(tokenizer), codec, modelDevice, defaults, refCache);
    }

    /// <summary>
    /// The <c>tokenizer/</c> folder next to the checkpoint or one level up (the quantized repository keeps one
    /// tokenizer at its root for all its variants).
    /// </summary>
    private static string? ResolveTokenizerDirectory(string checkpointPath)
    {
        var dir = Path.GetDirectoryName(Path.GetFullPath(checkpointPath))!;
        foreach (var candidate in new[] { Path.Combine(dir, "tokenizer"), Path.Combine(Path.GetDirectoryName(dir) ?? dir, "tokenizer") })
        {
            if (File.Exists(Path.Combine(candidate, "tokenizer.json"))) return candidate;
        }
        return null;
    }

    private Tensor LoadLatentFile(string path)
    {
        if (TorchPickle.Load(path) is not Tensor t)
        {
            throw new InvalidDataException($"Reference latent file does not contain a tensor: {path}");
        }
        if (t.dim() == 3 && t.shape[0] == 1) t = t[0];
        if (t.dim() != 2) throw new InvalidDataException($"Unsupported latent shape [{string.Join(",", t.shape)}]");
        if (t.shape[1] == _model.Config.LatentDim) return t.to(ScalarType.Float32);
        if (t.shape[0] == _model.Config.LatentDim) return t.transpose(0, 1).contiguous().to(ScalarType.Float32);
        throw new InvalidDataException($"Could not infer latent layout for shape [{string.Join(",", t.shape)}]");
    }

    private static bool UsesReference(SamplingRequest req) =>
        (req.RefWavs?.Count ?? 0) > 0 || (req.RefAudio?.Count ?? 0) > 0 || (req.RefLatents?.Count ?? 0) > 0;

    /// <summary>Whether the request is conditioned on a speaker (reference audio or an embedding).</summary>
    private static bool UsesSpeaker(SamplingRequest req) => !req.NoRef && (req.RefEmbed is not null || UsesReference(req));

    /// <summary>
    /// The reference latent (B, frames, latent_dim) and mask on the model device, cut to the reference cap;
    /// without a speaker, one masked placeholder patch.
    /// </summary>
    private (Tensor Latent, Tensor Mask) LoadReferenceLatent(SamplingRequest req, int batch, List<string> messages)
    {
        var cfg = _model.Config;
        var dtype = _model.DType;
        if (!UsesSpeaker(req) || req.RefEmbed is not null)
        {
            int frames = Math.Max(1, cfg.SpeakerPatchSize);
            return (torch.zeros(new long[] { batch, frames, cfg.LatentDim }, dtype: dtype, device: _modelDevice),
                torch.zeros(new long[] { batch, frames }, dtype: ScalarType.Bool, device: _modelDevice));
        }
        double maxRefSeconds = req.MaxRefSeconds ?? _defaults.MaxRefSeconds;
        var wavPaths = req.RefWavs ?? Array.Empty<string>();
        var clips = req.RefAudio ?? Array.Empty<AudioData>();
        var latentPaths = req.RefLatents ?? Array.Empty<string>();
        int sources = (wavPaths.Count > 0 ? 1 : 0) + (clips.Count > 0 ? 1 : 0) + (latentPaths.Count > 0 ? 1 : 0);
        if (sources > 1) throw new ArgumentException("Waveform, in-memory audio and latent reference inputs cannot be mixed.");

        int? maxFrames = maxRefSeconds > 0
            ? Math.Max(1, (int)Math.Ceiling(maxRefSeconds * _codec.SampleRate / _codec.HopLength))
            : null;
        var pieces = new List<Tensor>();
        long Accumulated() => pieces.Sum(p => p.shape[0]);
        if (latentPaths.Count > 0)
        {
            foreach (var path in latentPaths)
            {
                var piece = LoadLatentFile(path);
                if (piece.shape[0] == 0) throw new InvalidDataException($"Reference latent is empty: {path}");
                pieces.Add(piece);
                if (maxFrames is int m && Accumulated() >= m) break;
            }
            if (latentPaths.Count > 1)
            {
                messages.Add($"info: concatenated {pieces.Count}/{latentPaths.Count} reference latents in input order ({Accumulated()} steps before max-length trimming).");
            }
        }
        else
        {
            if (req.RefNormalizeDb is double db)
            {
                messages.Add($"info: reference loudness normalize enabled per clip (target_db={db:F2}, includes peak safety scaling).");
            }
            else if (req.RefEnsureMax)
            {
                messages.Add("info: reference peak safety scaling enabled per clip (ensure_max=True).");
            }
            int count = clips.Count > 0 ? clips.Count : wavPaths.Count;
            (float[] Latent, int Frames) Encode(AudioData audio)
            {
                var mono = audio.ToMono();
                if (count == 1 && maxRefSeconds > 0)
                {
                    int maxSamples = Math.Max(1, (int)(maxRefSeconds * audio.SampleRate));
                    if (mono.Length > maxSamples)
                    {
                        messages.Add($"warning: reference audio exceeds max_ref_seconds ({maxRefSeconds}s). Trimming from {mono.Length / (double)audio.SampleRate:F2}s to {maxSamples / (double)audio.SampleRate:F2}s.");
                        mono = mono[..maxSamples];
                    }
                }
                using var latent = _codec.EncodeWaveform(mono, audio.SampleRate, req.RefNormalizeDb, req.RefEnsureMax);
                if (latent.shape[1] == 0) throw new InvalidDataException("Reference waveform produced an empty latent.");
                return (latent.contiguous().data<float>().ToArray(), (int)latent.shape[1]);
            }
            string settings = $"{req.RefNormalizeDb}|{req.RefEnsureMax}|{(count == 1 ? maxRefSeconds : 0)}";
            for (int i = 0; i < count; i++)
            {
                var (data, frames) = clips.Count > 0 ? Encode(clips[i]) : _refCache.GetOrAdd(wavPaths[i], settings, Encode);
                pieces.Add(torch.tensor(data).view(frames, cfg.LatentDim));
                if (maxFrames is int m && Accumulated() >= m) break;
            }
            if (count > 1)
            {
                messages.Add($"info: encoded and concatenated {pieces.Count}/{count} reference waveforms in input order ({Accumulated()} latent steps before max-length trimming).");
            }
        }
        var refLatent = torch.cat(pieces, 0);
        if (maxFrames is int max && refLatent.shape[0] > max)
        {
            messages.Add($"warning: combined reference latent steps ({refLatent.shape[0]}) exceed max_ref_seconds bound ({max} steps). Trimming the concatenated reference latent.");
            refLatent = refLatent[TensorIndex.Slice(0, max)];
        }
        var latentOut = refLatent[TensorIndex.None].to(_modelDevice).to(dtype);
        if (batch > 1) latentOut = latentOut.repeat(batch, 1, 1);
        return (latentOut, torch.ones(new long[] { batch, latentOut.shape[1] }, dtype: ScalarType.Bool, device: _modelDevice));
    }

    private (Tensor State, Tensor Mask)? LoadSpeakerEmbedding(SamplingRequest req, int batch, List<string> messages)
    {
        if (req.RefEmbed is null || req.NoRef) return null;
        if (UsesReference(req))
        {
            throw new ArgumentException("RefEmbed cannot be combined with reference inputs. Use exactly one speaker conditioning source.");
        }
        if (!req.RefEmbed.EndsWith(".speaker.safetensors", StringComparison.Ordinal))
        {
            throw new ArgumentException($"Speaker Inversion embeddings must use the '.speaker.safetensors' suffix: {req.RefEmbed}");
        }
        using var st = new SafeTensorsFile(req.RefEmbed);
        var emb = st.Read("speaker_embedding");
        if (emb.dim() == 3 && emb.shape[0] == 1) emb = emb[0];
        if (emb.dim() != 2 || emb.shape[1] != _model.Config.SpeakerDim)
        {
            throw new InvalidDataException($"speaker_embedding must have shape (tokens, {_model.Config.SpeakerDim}).");
        }
        var state = emb.to(ScalarType.Float32).to(_modelDevice).to(_model.DType)[TensorIndex.None].expand(batch, -1, -1);
        var mask = torch.ones(new long[] { batch, emb.shape[0] }, dtype: ScalarType.Bool, device: _modelDevice);
        messages.Add($"info: using speaker inversion embedding tokens={emb.shape[0]} uncond_mode={req.SpeakerUncondMode.ToString().ToLowerInvariant()}.");
        return (state, mask);
    }

    /// <summary>
    /// Encode the request's reference WAV files into the reference cache without synthesizing, so the first
    /// request with that voice does not pay for it.
    /// </summary>
    public void PrepareReference(SamplingRequest req)
    {
        if (req.RefWavs is not { Count: > 0 } || req.NoRef) return;
        lock (_lock)
        {
            using var inference = torch.inference_mode();
            using var scope = torch.NewDisposeScope();
            LoadReferenceLatent(req, 1, new List<string>());
        }
    }

    /// <summary>The voice and style captions of a request (see <see cref="SamplingRequest.Caption"/>).</summary>
    public static (string Voice, string Style) ResolveCaptions(SamplingRequest req)
    {
        string voice = req.VoiceCaption ?? "";
        string style = req.StyleCaption ?? "";
        if (req.VoiceCaption is null && req.StyleCaption is null && !string.IsNullOrWhiteSpace(req.Caption))
        {
            if (UsesSpeaker(req)) style = req.Caption;
            else voice = req.Caption;
        }
        return (voice, style);
    }

    /// <summary>The guidance of a request: its scales and intervals (<see cref="SamplingRequest.CfgScale"/> sets every condition's scale).</summary>
    public static CfgGuidanceV5 ResolveGuidance(SamplingRequest req, bool usesSpeaker) => new()
    {
        ScaleText = req.CfgScale ?? req.CfgScaleText,
        ScaleSpeaker = usesSpeaker ? req.CfgScale ?? req.CfgScaleSpeaker : 0.0,
        ScaleVoice = req.CfgScale ?? req.CfgScaleVoice,
        ScaleStyle = req.CfgScale ?? req.CfgScaleStyle,
        ScaleTag = req.CfgScaleTag,
        MinT = req.CfgMinT,
        MaxT = req.CfgMaxT,
        MinTVoice = req.CfgMinTVoice,
        MinTStyle = req.CfgMinTStyle,
        MinTTag = req.CfgMinTTag,
    };

    /// <summary>Synthesize speech for one request. Thread-safe (requests are serialized).</summary>
    public SamplingResult Synthesize(SamplingRequest req, Action<string>? log = null)
    {
        lock (_lock)
        {
            req.CancellationToken.ThrowIfCancellationRequested();
            using var inference = torch.inference_mode();
            using var scope = torch.NewDisposeScope();
            return SynthesizeCore(req, log);
        }
    }

    private Tensor ToDevice(long[,] ids) => torch.tensor(ids).to(_modelDevice);

    private Tensor ToDevice(bool[,] mask) => torch.tensor(mask).to(_modelDevice);

    private SamplingResult SynthesizeCore(SamplingRequest req, Action<string>? log)
    {
        var cfg = _model.Config;
        var messages = new List<string>();
        var timings = new List<(string, double)>();
        void Log(string msg) => log?.Invoke(msg);
        void Info(string msg)
        {
            messages.Add(msg);
            Log(msg);
        }

        // ---- 1. plan
        int hop = _codec.HopLength;
        int sr = _codec.SampleRate;
        double FramesToSeconds(int frames) => frames * (double)hop / sr;
        // A MeanFlow model takes no guidance at inference, so the guidance options are not checked for it.
        bool meanFlow = cfg.IsMeanFlow;
        if (!meanFlow && req.SpeakerUncondMode == SpeakerUncondMode.Noise)
        {
            throw new NotSupportedException("speaker_uncond_mode='noise' is not supported for v5 checkpoints yet.");
        }
        if (!meanFlow && req.CfgGuidanceMode == CfgGuidanceMode.Joint)
        {
            throw new ArgumentException("cfg_guidance_mode='joint' is not available for v5 checkpoints. Use independent or alternating.");
        }
        if (req.MaxRefSeconds is double mrs && !double.IsFinite(mrs))
        {
            throw new ArgumentException("max_ref_seconds must be a finite number (a value <= 0 disables the cap).");
        }
        if (!double.IsFinite(req.CfgScaleTag) || req.CfgScaleTag < 0) throw new ArgumentException("cfg_scale_tag must be finite and nonnegative");
        bool usesSpeaker = UsesSpeaker(req);
        var (voiceCaption, styleCaption) = ResolveCaptions(req);
        if (usesSpeaker && voiceCaption.Trim().Length > 0)
        {
            throw new ArgumentException("voice_caption cannot be combined with a speaker reference (reference audio or a Speaker Inversion embedding); choose one");
        }
        // v5 MeanFlow models are distilled without voice captions (Python: meanflow_supports_voice_caption is false
        // for a checkpoint without a train config, which a .safetensors never has).
        if (meanFlow && voiceCaption.Trim().Length > 0)
        {
            throw new ArgumentException("This MeanFlow model was distilled without voice captions; use a speaker reference or no speaker condition");
        }
        int numSteps = (meanFlow ? req.MeanFlowNumSteps : null) ?? req.NumSteps ?? (meanFlow ? DefaultMeanFlowSteps : DefaultRfSteps);
        if (numSteps <= 0) throw new ArgumentException($"num_steps must be > 0, got {numSteps}");
        if (req.Seconds is double s0 && (!double.IsFinite(s0) || s0 <= 0)) throw new ArgumentException($"seconds must be > 0 when provided, got {s0}");
        if (!double.IsFinite(req.DurationScale) || req.DurationScale <= 0) throw new ArgumentException($"duration_scale must be > 0, got {req.DurationScale}");
        if (!double.IsFinite(req.MinSeconds) || req.MinSeconds <= 0) throw new ArgumentException($"min_seconds must be > 0, got {req.MinSeconds}");
        double maxSeconds = Math.Min(req.MaxSeconds, FramesToSeconds(_defaults.MaxClipFrames));
        if (double.IsNaN(maxSeconds) || maxSeconds < req.MinSeconds)
        {
            throw new ArgumentException($"max_seconds must be >= min_seconds, got min={req.MinSeconds} max={maxSeconds}");
        }
        int numCandidates = req.NumCandidates;
        if (numCandidates <= 0) throw new ArgumentException($"num_candidates must be > 0, got {numCandidates}");
        string normalizedText = TextNormalizerV5.Normalize(req.Text, preserveTags: true).Trim();
        if (normalizedText.Length == 0) throw new ArgumentException("text became empty after normalization.");
        int maxTextLen = req.MaxTextLen ?? _defaults.MaxTextLen;
        int maxVoiceLen = req.MaxVoiceLen ?? _defaults.MaxVoiceLen;
        int maxStyleLen = req.MaxStyleLen ?? _defaults.MaxStyleLen;
        if (req.TruncationFactor is double tf && tf <= 0) throw new ArgumentException($"truncation_factor must be > 0, got {tf}");
        if ((req.RescaleK is null) != (req.RescaleSigma is null)) throw new ArgumentException("rescale_k and rescale_sigma must be set together.");
        if (req.RescaleK is <= 0) throw new ArgumentException("rescale_k must be > 0.");
        if (req.RescaleSigma is <= 0) throw new ArgumentException("rescale_sigma must be > 0.");

        double? speakerKvScale = req.SpeakerKvScale;
        double? speakerKvMinT = null;
        if (speakerKvScale is not null)
        {
            if (!usesSpeaker)
            {
                Info("info: speaker conditioning is disabled for this request; ignoring speaker_kv_scale.");
                speakerKvScale = null;
            }
            else
            {
                if (speakerKvScale <= 0) throw new ArgumentException($"speaker_kv_scale must be > 0, got {speakerKvScale}");
                speakerKvMinT = req.SpeakerKvMinT ?? 0.9;
                if (speakerKvMinT is < 0 or > 1) throw new ArgumentException($"speaker_kv_min_t must be in [0, 1], got {speakerKvMinT}");
                if (req.SpeakerKvMaxLayers is < 0) throw new ArgumentException("speaker_kv_max_layers must be >= 0 when specified.");
            }
        }
        var guidance = ResolveGuidance(req, usesSpeaker);
        if (meanFlow)
        {
            // As in Python's resolve_guidance: no tag-drop branch, no guided evaluations.
            guidance = guidance with { ScaleText = 0.0, ScaleSpeaker = 0.0 };
            Info($"info: MeanFlow checkpoint uses fused training-time CFG with {numSteps} NFE; runtime CFG and RF sampler controls are ignored.");
        }
        else if (!usesSpeaker && (req.CfgScale ?? req.CfgScaleSpeaker) > 0)
        {
            Info("info: speaker conditioning is disabled for this checkpoint or request; ignoring cfg_scale_speaker.");
        }

        long usedSeed;
        if (req.Seed is long seed)
        {
            usedSeed = seed;
            Log($"[runtime] using seed: {usedSeed}");
        }
        else
        {
            usedSeed = (long)(BitConverter.ToUInt64(RandomNumberGenerator.GetBytes(8)) >> 1);
            Info($"info: seed not specified; using random seed {usedSeed}.");
        }

        var total = Stopwatch.StartNew();
        var sw = Stopwatch.StartNew();
        void Stage(string name)
        {
            if (_modelDevice.type == DeviceType.CUDA) torch.cuda.synchronize(_modelDevice);
            double sec = sw.Elapsed.TotalSeconds;
            timings.Add((name, sec));
            Log($"[runtime] {name}: {sec * 1000.0:F1} ms");
            sw.Restart();
        }

        if (_lora.Use(req.LoraAdapter) is string loraMessage) Info(loraMessage);
        if (!LoraAdapter.IsBase(req.LoraAdapter)) Stage("prepare_lora");

        // ---- 2. prepare
        var rowsText = Enumerable.Repeat(normalizedText, numCandidates).ToList();
        var (ids, mask) = _encoder.EncodeStrict(rowsText, maxTextLen, "text");
        var textIds = ToDevice(ids);
        var textMask = ToDevice(mask);
        // The tag-drop branch: the transcript without its tags, when the tags have their own guidance.
        string? untaggedText = !meanFlow && guidance.NeedsTagBranch ?TextNormalizerV5.TagDropoutText(normalizedText) : null;
        (Tensor Ids, Tensor Mask)? untagged = null;
        if (untaggedText is not null)
        {
            var (uIds, uMask) = _encoder.EncodeStrict(Enumerable.Repeat(untaggedText, numCandidates).ToList(), maxTextLen, "untagged text");
            untagged = (ToDevice(uIds), ToDevice(uMask));
        }
        var (vIds, vMask) = _encoder.EncodeCaption(Enumerable.Repeat(voiceCaption, numCandidates).ToList(), "voice", maxVoiceLen);
        var (sIds, sMask) = _encoder.EncodeCaption(Enumerable.Repeat(styleCaption, numCandidates).ToList(), "style", maxStyleLen);
        Stage("tokenize_text");

        int before = messages.Count;
        var embedding = LoadSpeakerEmbedding(req, numCandidates, messages);
        var (refLatent, refMask) = LoadReferenceLatent(req, numCandidates, messages);
        foreach (var m in messages.Skip(before)) Log(m);
        Stage("prepare_reference");

        var textState = _model.EncodeText(textIds, textMask);
        var voiceMaskT = ToDevice(vMask);
        var styleMaskT = ToDevice(sMask);
        var voiceState = _model.EncodeVoice(ToDevice(vIds), voiceMaskT);
        var styleState = _model.EncodeStyle(ToDevice(sIds), styleMaskT);
        var (speakerState, speakerMask) = embedding ?? _model.EncodeSpeaker(refLatent, refMask);
        if (req.Morph is { } morph)
        {
            // The two speakers' conditions blended into one (see SpeakerMorphing).
            if (!UsesSpeaker(req)) throw new ArgumentException("Morphing needs a speaker reference.");
            var target = morph.TargetOf(req);
            var targetMessages = new List<string>();
            Tensor stateB, maskB;
            if (LoadSpeakerEmbedding(target, 1, targetMessages) is { } targetEmbedding)
            {
                (stateB, maskB) = targetEmbedding;
            }
            else
            {
                var (latentB, latentMaskB) = LoadReferenceLatent(target, 1, targetMessages);
                (stateB, maskB) = _model.EncodeSpeaker(latentB, latentMaskB);
            }
            (speakerState, speakerMask) = SpeakerMorphing.Blend(speakerState, speakerMask, stateB, maskB, morph.Rate, numCandidates);
            Info($"info: morphing the speaker {morph.Rate:F2} of the way to a second speaker.");
            Stage("morph_speaker");
        }
        // A fresh request has no preceding audio: one masked placeholder frame, and the target starts at frame 0.
        var (prefix, prefixMask, prefixPositions, targetStart) = _model.EncodePrefix(
            torch.zeros(new long[] { numCandidates, 1, cfg.LatentDim }, dtype: _model.DType, device: _modelDevice),
            torch.zeros(new long[] { numCandidates, 1 }, dtype: ScalarType.Bool, device: _modelDevice));
        var conditions = new ConditionsV5(textState, textMask, speakerState, speakerMask, voiceState, voiceMaskT,
            styleState, styleMaskT, prefix, prefixMask, prefixPositions, targetStart);

        long maxSamples = (long)Math.Floor(maxSeconds * sr);
        if (maxSamples < 1) throw new ArgumentException("max_seconds must allow at least one audio sample");
        int targetFrames;
        long targetSamples;
        if (req.Seconds is double manual)
        {
            double clamped = Math.Min(maxSeconds, Math.Max(req.MinSeconds, manual));
            if (clamped != manual) Info($"warning: manual duration {manual:F3}s was clamped to {clamped:F3}s.");
            targetSamples = Math.Max(1, (long)(clamped * sr));
            targetFrames = (int)Math.Ceiling(targetSamples / (double)hop);
            Info($"info: using manual duration {clamped:F3}s.");
        }
        else if (cfg.UseDurationPredictor)
        {
            var logFrames = _model.DurationLogFrames(conditions, textIds);
            double predicted = torch.expm1(logFrames).to(ScalarType.Float32).mean().item<float>();
            int minFrames = Math.Max(1, (int)Math.Ceiling(req.MinSeconds * sr / hop));
            int maxFrames = (int)Math.Max(1, maxSamples / hop);
            targetFrames = (int)Math.Round(predicted * req.DurationScale, MidpointRounding.ToEven);
            targetFrames = Math.Max(minFrames, Math.Min(maxFrames, targetFrames));
            targetSamples = Math.Min((long)targetFrames * hop, maxSamples);
            Stage("predict_duration");
            Info($"info: predicted duration frames={predicted:F1}, scale={req.DurationScale:F3}, using_frames={targetFrames} ({targetSamples / (double)sr:F3}s).");
        }
        else
        {
            throw new ArgumentException("This checkpoint has no Duration Predictor; set seconds.");
        }
        if (targetFrames > _defaults.MaxClipFrames)
        {
            throw new ArgumentException($"Target of {targetFrames} frames exceeds the one-pass limit of {_defaults.MaxClipFrames}");
        }

        // ---- 3. generate
        (Tensor State, Tensor Mask)? untaggedStates = null;
        if (untagged is var (uIdsT, uMaskT))
        {
            var state = _model.EncodeText(uIdsT, uMaskT);
            var uMaskPadded = uMaskT;
            long pad = state.shape[1] - conditions.Text.shape[1];
            if (pad > 0)
            {
                conditions = conditions with
                {
                    Text = nn.functional.pad(conditions.Text, new long[] { 0, 0, 0, pad }),
                    TextMask = nn.functional.pad(conditions.TextMask, new long[] { 0, pad }),
                };
            }
            else if (pad < 0)
            {
                state = nn.functional.pad(state, new long[] { 0, 0, 0, -pad });
                uMaskPadded = nn.functional.pad(uMaskT, new long[] { 0, -pad });
            }
            untaggedStates = (state, uMaskPadded);
        }
        var noise = torch.cat(Enumerable.Range(0, numCandidates).Select(i =>
        {
            var (rng, rngDevice) = Samplers.MakeRng(usedSeed + 100000L * i, _modelDevice);
            return Samplers.Randn(new long[] { 1, targetFrames, cfg.LatentDim }, _model.DType, _modelDevice, rng, rngDevice);
        }).ToList(), 0);
        var latentMask = torch.ones(new long[] { numCandidates, targetFrames }, dtype: ScalarType.Bool, device: _modelDevice);
        var z = meanFlow
            ? SamplerV5.SampleEulerMeanFlow(_model, conditions, latentMask, noise, numSteps, req.ContextKvCache, req.CancellationToken)
            : SamplerV5.SampleEulerRfCfg(_model, conditions, latentMask, noise, guidance, new RfOptionsV5
        {
            NumSteps = numSteps,
            Mode = req.CfgGuidanceMode,
            TruncationFactor = req.TruncationFactor,
            RescaleK = req.RescaleK,
            RescaleSigma = req.RescaleSigma,
            UseContextKvCache = req.ContextKvCache,
            SpeakerKvScale = speakerKvScale,
            SpeakerKvMaxLayers = speakerKvScale is null ? null : req.SpeakerKvMaxLayers,
            SpeakerKvMinT = speakerKvMinT,
            TimeScheduleMode = req.TimeScheduleMode,
            SwayCoeff = req.SwayCoeff,
            CancellationToken = req.CancellationToken,
        }, untaggedStates);
        Stage(meanFlow ? "sample_meanflow" : "sample_rf");

        // ---- 4. finish
        z = z.to(ScalarType.Float32).cpu();
        LatentTap?.Invoke(z);
        var audios = new List<float[]>();
        Tensor? batchAudio = req.SequentialDecode ? null : _codec.DecodeLatent(z, req.CancellationToken);
        for (int i = 0; i < numCandidates; i++)
        {
            long keep = targetSamples;
            if (req.TrimTail)
            {
                var zi = z[i];
                var arr = new float[zi.shape[0], zi.shape[1]];
                var flat = zi.contiguous().data<float>().ToArray();
                Buffer.BlockCopy(flat, 0, arr, 0, flat.Length * sizeof(float));
                int flattening = InferenceRuntime.FindFlatteningPoint(arr, 0.0, Math.Max(1, req.TailWindowSize), req.TailStdThreshold, req.TailMeanThreshold);
                long flatteningSamples = (long)flattening * hop;
                if (flatteningSamples > 0) keep = Math.Min(keep, flatteningSamples);
            }
            if (batchAudio is null)
            {
                var onChunk = i == 0 ? req.OnAudioChunk : null;
                long totalSamples = Math.Min(keep, (long)targetFrames * hop);
                audios.Add(_codec.DecodeStream(z[TensorIndex.Slice(i, i + 1)], keep,
                    onChunk is null ? 0 : StreamFirstChunkFrames,
                    onChunk is null ? null : (offset, piece) => onChunk(new AudioChunk(piece, offset, totalSamples, sr, usedSeed)),
                    req.CancellationToken));
                continue;
            }
            var samples = batchAudio[i][0].data<float>().ToArray();
            audios.Add(samples.Length > keep ? samples[..(int)keep] : samples);
        }
        Stage(req.SequentialDecode ? "decode_latent (sequential)" : "decode_latent (batch)");
        Info("warning: SilentCipher watermark is unavailable in the C# port; generated audio was not watermarked.");

        double totalToDecode = total.Elapsed.TotalSeconds;
        Log($"[runtime] total_to_decode: {totalToDecode:F3} s");
        return new SamplingResult
        {
            Audio = audios[0],
            Audios = audios,
            SampleRate = sr,
            StageTimings = timings,
            TotalToDecode = totalToDecode,
            UsedSeed = usedSeed,
            Messages = messages,
        };
    }

    public void Dispose()
    {
        _lora.Dispose();
        _model.Dispose();
        _codec.Dispose();
    }
}
