using IrodoriTts.Model;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using F = TorchSharp.torch.nn.functional;
using Linear = IrodoriTts.Model.Linear;

namespace IrodoriTts.V5;

#pragma warning disable IDE1006

/// <summary>SwiGLU block modulated by the speaker, voice and style vectors (AdaRN-Zero).</summary>
public sealed class DurationSwiGLUBlockV5 : nn.Module
{
    private readonly RMSNorm norm;
    private readonly SwiGLU mlp;
    private readonly Linear modulation, voice_modulation, style_modulation;

    public DurationSwiGLUBlockV5(int dim, int hiddenDim, double normEps, int speakerDim, int captionDim) : base(nameof(DurationSwiGLUBlockV5))
    {
        norm = new RMSNorm(dim, normEps);
        mlp = new SwiGLU(dim, hiddenDim);
        modulation = new Linear(speakerDim, dim * 3, hasBias: true);
        voice_modulation = new Linear(captionDim, dim * 3, hasBias: false);
        style_modulation = new Linear(captionDim, dim * 3, hasBias: false);
        RegisterComponents();
    }

    public Tensor Forward(Tensor x, Tensor speakerVec, Tensor voiceVec, Tensor styleVec)
    {
        var h = norm.forward(x);
        var m = modulation.forward(F.silu(speakerVec))
            + voice_modulation.forward(F.silu(voiceVec))
            + style_modulation.forward(F.silu(styleVec));
        var parts = m.chunk(3, -1);
        var shift = parts[0].unsqueeze(1);
        var scale = parts[1].unsqueeze(1);
        var gate = parts[2].unsqueeze(1);
        h = h * (1.0 + scale) + shift;
        return x + torch.tanh(gate) * mlp.forward(h);
    }
}

/// <summary>
/// The v5 Duration Predictor (port of <c>irodori_tts/duration_predictor.py</c>): one frame count per text token,
/// summed with the tag handling of <c>duration_units.py</c> (scope tags add no frames and scale the tokens they
/// enclose; each closed <c>[...]</c> span is pooled into one unit with one frame count). The speaker, voice and
/// style conditions modulate every block. The output is <c>log1p(frames)</c> per row.
/// </summary>
public sealed class DurationPredictorV5 : nn.Module
{
    /// <summary>Largest |log| rate a duration scope tag can apply to its tokens.</summary>
    public const double MaxLogRate = 3.0;

    private readonly Parameter null_speaker;
    private readonly Linear token_input_proj;
    private readonly ModuleList<DurationSwiGLUBlockV5> token_blocks;
    private readonly RMSNorm token_out_norm;
    private readonly Linear token_out_proj;
    private readonly RMSNorm scope_rate_norm;
    private readonly Linear scope_rate_out_proj;
    private readonly RMSNorm unit_out_norm;
    private readonly Linear unit_out_proj;
    private readonly int _textDim;
    private readonly int _speakerDim;
    private readonly (int Open, int Close)[] _scopePairs;
    private sbyte[]? _bracketCodes;

    /// <summary>Key of the per-token bracket code table in the checkpoint (a buffer, filled by <see cref="SetBracketCodes"/>).</summary>
    public const string BracketCodesKey = "duration_predictor.bracket_codes";

    public DurationPredictorV5(ModelConfigV5 cfg) : base(nameof(DurationPredictorV5))
    {
        _textDim = cfg.TextDim;
        _speakerDim = cfg.SpeakerDim;
        _scopePairs = DurationLayoutV5.ScopeTokenPairs(cfg.TextSpecialTokens, cfg.TextVocabSize);
        if (_scopePairs.Length == 0) throw new InvalidDataException("The Duration Predictor needs <name>/</name> pairs in text_special_tokens.");
        null_speaker = nn.Parameter(ModelInit.Zeros(cfg.SpeakerDim));
        token_input_proj = new Linear(cfg.TextDim, cfg.DurationHiddenDim);
        token_blocks = new ModuleList<DurationSwiGLUBlockV5>(Enumerable.Range(0, cfg.DurationLayers)
            .Select(_ => new DurationSwiGLUBlockV5(cfg.DurationHiddenDim, cfg.DurationHiddenDim, cfg.NormEps, cfg.SpeakerDim, cfg.CaptionDim))
            .ToArray());
        token_out_norm = new RMSNorm(cfg.DurationHiddenDim, cfg.NormEps);
        token_out_proj = new Linear(cfg.DurationHiddenDim, 1);
        scope_rate_norm = new RMSNorm(cfg.DurationHiddenDim, cfg.NormEps);
        scope_rate_out_proj = new Linear(cfg.DurationHiddenDim, 1);
        unit_out_norm = new RMSNorm(cfg.DurationHiddenDim, cfg.NormEps);
        unit_out_proj = new Linear(cfg.DurationHiddenDim, 1);
        RegisterComponents();
    }

    /// <summary>The per-token-ID bracket codes stored with the weights (see <see cref="DurationLayoutV5.BracketCode"/>).</summary>
    public void SetBracketCodes(sbyte[] codes)
    {
        if (!codes.Any(c => c != 0)) throw new InvalidDataException("Duration bracket code table is empty.");
        _bracketCodes = codes;
    }

    /// <summary>
    /// <c>log1p(frames)</c> per row, (B,). <paramref name="speakerState"/> (B, S', speaker_dim) contributes its
    /// first token (the reference summary); rows where <paramref name="hasSpeaker"/> is false use a learned null
    /// vector. <paramref name="voiceVec"/> / <paramref name="styleVec"/> (B, caption_dim) are the pooled captions.
    /// </summary>
    public Tensor Forward(Tensor textState, Tensor textMask, Tensor textIds, Tensor speakerState, Tensor hasSpeaker, Tensor voiceVec, Tensor styleVec)
    {
        if (_bracketCodes is null) throw new InvalidOperationException("Duration bracket code table is not set.");
        if (textState.dim() != 3 || textState.shape[2] != _textDim)
        {
            throw new ArgumentException($"text_state must have shape (B, S, {_textDim}).");
        }
        long batch = textState.shape[0], seqLen = textState.shape[1];
        // _ensure_nonempty_rows: a row without valid tokens gets one zero-state token.
        var maskHost = textMask.to(ScalarType.Bool).cpu().data<bool>().ToArray();
        bool allRowsHave = true;
        for (long b = 0; b < batch; b++)
        {
            bool any = false;
            for (long s = 0; s < seqLen; s++) any |= maskHost[b * seqLen + s];
            if (!any)
            {
                allRowsHave = false;
                maskHost[b * seqLen] = true;
            }
        }
        if (!allRowsHave)
        {
            var hasAny = textMask.any(1);
            textState = textState.masked_fill(hasAny.logical_not()[TensorIndex.Colon, TensorIndex.None, TensorIndex.None], 0);
            textMask = torch.tensor(maskHost).reshape(batch, seqLen).to(textState.device);
        }

        var nullVec = null_speaker.to(textState.dtype)[TensorIndex.None].expand(batch, -1);
        var speakerVec = torch.where(hasSpeaker.to(ScalarType.Bool)[TensorIndex.Colon, TensorIndex.None],
            speakerState[TensorIndex.Colon, 0].to(textState.dtype), nullVec);
        var h = token_input_proj.forward(textState);
        foreach (var block in token_blocks)
        {
            h = block.Forward(h, speakerVec, voiceVec, styleVec);
        }

        var idsHost = textIds.to(ScalarType.Int64).cpu().data<long>().ToArray();
        var layout = DurationLayoutV5.Build(idsHost, maskHost, (int)batch, (int)seqLen, _bracketCodes, _scopePairs);
        var device = h.device;
        var maskT = torch.tensor(maskHost).reshape(batch, seqLen).to(device);
        var flatH = h[maskT];                       // (T, hidden), valid tokens row-major
        long numTokens = flatH.shape[0];
        var rows = torch.tensor(layout.Rows).to(device);

        var tokenLogits = token_out_proj.forward(token_out_norm.forward(flatH)).squeeze(-1);
        var frames = F.softplus(tokenLogits.to(ScalarType.Float32));
        if (layout.NumScopes > 0)
        {
            var alpha = scope_rate_out_proj.forward(scope_rate_norm.forward(flatH)).squeeze(-1).to(ScalarType.Float32);
            var source = torch.tensor(layout.ScopeSource).reshape(numTokens, layout.NumScopes).to(device);
            var gathered = alpha[source.clamp_min(0)];
            var logRate = torch.where(source >= 0, gathered, torch.zeros_like(gathered)).sum(-1);
            frames = frames * torch.exp(logRate.clamp(-MaxLogRate, MaxLogRate));
        }
        var silent = torch.tensor(layout.Silent).to(device);
        frames = torch.where(silent, torch.zeros_like(frames), frames);

        var unit = torch.tensor(layout.Unit).to(device);
        var member = unit >= 0;
        var index = torch.where(member, unit, torch.full_like(unit, numTokens));
        var pooled = torch.zeros(new long[] { numTokens + 1, flatH.shape[1] }, dtype: ScalarType.Float32, device: device);
        pooled.index_add_(0, index, flatH.to(ScalarType.Float32), 1);
        var count = torch.zeros(new long[] { numTokens + 1 }, dtype: frames.dtype, device: device)
            .index_add_(0, index, torch.ones_like(frames), 1)[TensorIndex.Slice(0, numTokens)];
        var mean = (pooled[TensorIndex.Slice(0, numTokens)] / count.clamp_min(1.0)[TensorIndex.Colon, TensorIndex.None]).to(flatH.dtype);
        var unitLogits = unit_out_proj.forward(unit_out_norm.forward(mean)).squeeze(-1);
        var share = F.softplus(unitLogits.to(ScalarType.Float32)) / count.clamp_min(1.0);
        var unitShare = share[unit.clamp_min(0)];
        frames = frames + torch.where(member, unitShare, torch.zeros_like(unitShare));
        var total = torch.zeros(new long[] { batch + 1 }, dtype: frames.dtype, device: device).index_add_(0, rows, frames, 1);
        return torch.log1p(total[TensorIndex.Slice(0, batch)].clamp_min(0.0));
    }
}

/// <summary>
/// Tag-aware token layout for the Duration Predictor (port of <c>build_duration_token_layout</c> in
/// <c>irodori_tts/duration_units.py</c>), computed on the host from token IDs. Everything is per flat token: the
/// valid tokens of a right-padded batch in row-major order.
/// </summary>
public static class DurationLayoutV5
{
    public const int BracketOpen = 1;          // contains "["
    public const int BracketCloseFirst = 2;    // its first bracket character is "]"
    public const int BracketInsideAfter = 4;   // its last bracket character is "[" (a span is open after it)
    public const int BracketSelfClosed = 8;    // contains "[" followed later by "]"

    public sealed record Layout(bool[] Silent, long[] Unit, long[] ScopeSource, int NumScopes, long[] Rows);

    /// <summary>Bit flags of the bracket characters in a token string; 0 without any.</summary>
    public static int BracketCode(string token)
    {
        var brackets = token.Where(c => c is '[' or ']').ToList();
        if (brackets.Count == 0) return 0;
        int code = 0;
        int firstOpen = brackets.IndexOf('[');
        if (firstOpen >= 0)
        {
            code |= BracketOpen;
            if (brackets.Skip(firstOpen + 1).Contains(']')) code |= BracketSelfClosed;
        }
        if (brackets[0] == ']') code |= BracketCloseFirst;
        if (brackets[^1] == '[') code |= BracketInsideAfter;
        return code;
    }

    /// <summary>(open ID, close ID) of every <c>&lt;name&gt;</c> special token that has a <c>&lt;/name&gt;</c>.</summary>
    public static (int Open, int Close)[] ScopeTokenPairs(IReadOnlyList<string> specialTokens, int baseVocabSize)
    {
        var ids = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < specialTokens.Count; i++) ids[specialTokens[i]] = baseVocabSize + i;
        var pairs = new List<(int, int)>();
        foreach (var token in specialTokens)
        {
            if (token.StartsWith('<') && !token.StartsWith("</", StringComparison.Ordinal) && token.EndsWith('>')
                && ids.TryGetValue("</" + token[1..], out int close))
            {
                pairs.Add((ids[token], close));
            }
        }
        return pairs.ToArray();
    }

    /// <summary>Layout of the valid tokens of right-padded <paramref name="ids"/> / <paramref name="mask"/> (B × S, row-major).</summary>
    public static Layout Build(long[] ids, bool[] mask, int batch, int seqLen, sbyte[] bracketCodes, (int Open, int Close)[] scopePairs)
    {
        var silentFull = new bool[batch * seqLen];
        var memberFull = new bool[batch * seqLen];
        var startFull = new bool[batch * seqLen];
        var flatIndex = new long[batch * seqLen];
        long running = -1;
        for (int i = 0; i < batch * seqLen; i++)
        {
            if (mask[i]) running++;
            flatIndex[i] = running;
        }

        for (int b = 0; b < batch; b++)
        {
            int o = b * seqLen;
            var codes = new int[seqLen];
            for (int s = 0; s < seqLen; s++)
            {
                long id = Math.Clamp(ids[o + s], 0, bracketCodes.Length - 1);
                codes[s] = mask[o + s] ? bracketCodes[id] : 0;
            }
            bool Has(int s) => codes[s] != 0;
            bool Opens(int s) => (codes[s] & BracketOpen) != 0;
            bool CloseFirst(int s) => (codes[s] & BracketCloseFirst) != 0;
            bool InsideAfter(int s) => (codes[s] & BracketInsideAfter) != 0;
            bool SelfClosed(int s) => (codes[s] & BracketSelfClosed) != 0;

            // state_after[s]: inside an open span after token s (decided by the last bracket token up to s).
            var stateAfter = new bool[seqLen];
            int lastBracket = -1;
            for (int s = 0; s < seqLen; s++)
            {
                if (Has(s)) lastBracket = s;
                stateAfter[s] = lastBracket >= 0 && InsideAfter(lastBracket);
            }
            // next_closes[s]: the first bracket token after s starts with "]".
            var nextCloses = new bool[seqLen];
            int next = seqLen;
            for (int s = seqLen - 1; s >= 0; s--)
            {
                nextCloses[s] = next < seqLen && CloseFirst(next);
                if (Has(s)) next = s;
            }
            var closedAtOpen = new bool[seqLen];
            for (int s = 0; s < seqLen; s++)
            {
                closedAtOpen[s] = Opens(s) && (InsideAfter(s) ? nextCloses[s] : SelfClosed(s));
            }
            int lastOpen = -1;
            for (int s = 0; s < seqLen; s++)
            {
                if (Opens(s)) lastOpen = s;
                bool unitClosed = lastOpen >= 0 && closedAtOpen[lastOpen];
                bool insideBefore = s > 0 && stateAfter[s - 1];
                bool member = mask[o + s] && (insideBefore || Opens(s)) && unitClosed;
                memberFull[o + s] = member;
                startFull[o + s] = member && Opens(s);
                silentFull[o + s] |= member;
            }
        }

        int numValid = mask.Count(m => m);
        int k = scopePairs.Length;
        var scopeSource = new long[numValid * k];
        Array.Fill(scopeSource, -1);
        for (int p = 0; p < k; p++)
        {
            var (openId, closeId) = scopePairs[p];
            for (int b = 0; b < batch; b++)
            {
                int o = b * seqLen;
                long raw = 0, rawMin = 0;
                // Open tag position that brought the depth to each level (the enclosing open tag of a token).
                var lastAtLevel = new Dictionary<long, int>();
                for (int s = 0; s < seqLen; s++)
                {
                    bool isOpen = mask[o + s] && ids[o + s] == openId;
                    bool isClose = mask[o + s] && ids[o + s] == closeId;
                    if (isOpen || isClose) silentFull[o + s] = true;
                    raw += (isOpen ? 1 : 0) - (isClose ? 1 : 0);
                    rawMin = Math.Min(rawMin, raw);
                    // Nesting depth with unmatched closes ignored: the raw sum minus its running minimum (when negative).
                    long depth = raw - Math.Min(rawMin, 0);
                    if (isOpen) lastAtLevel[depth] = s;
                    bool inside = mask[o + s] && depth > 0 && !isOpen && !isClose;
                    if (inside && lastAtLevel.TryGetValue(depth, out int last))
                    {
                        scopeSource[flatIndex[o + s] * k + p] = flatIndex[o + last];
                    }
                }
            }
        }

        var silent = new bool[numValid];
        var unit = new long[numValid];
        var rows = new long[numValid];
        long unitIndex = -1;
        int f = 0;
        for (int i = 0; i < batch * seqLen; i++)
        {
            if (!mask[i]) continue;
            silent[f] = silentFull[i];
            if (startFull[i]) unitIndex++;
            unit[f] = memberFull[i] ? unitIndex : -1;
            rows[f] = i / seqLen;
            f++;
        }
        return new Layout(silent, unit, scopeSource, k, rows);
    }
}

#pragma warning restore IDE1006
