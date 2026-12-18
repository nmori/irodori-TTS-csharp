using System.Numerics.Tensors;
using System.Text;
using System.Text.RegularExpressions;
using IrodoriTts.IO;

namespace IrodoriTts.Text;

/// <summary>
/// English word → katakana reading: a port of kanalizer (VOICEVOX, MIT; github.com/VOICEVOX/kanalizer, infer/crates/
/// kanalizer-rs), the model VOICEVOX ENGINE reads unknown English words with. A character-level GRU encoder-decoder
/// with attention (model VOICEVOX/kanalizer-model, model/c2k.safetensors, fp16), decoded greedily.
/// </summary>
public sealed class Kanalizer
{
    /// <summary>The model on Hugging Face, at the commit of its tag v5 (the model kanalizer 0.1.1 ships).</summary>
    public const string Repo = "VOICEVOX/kanalizer-model";
    public const string Revision = "223ea6044503992673ea8d24cb9c39082dab7497";
    public const string FileName = "model/c2k.safetensors";

    private const int Sos = 0, Eos = 1;
    private const string Letters = "abcdefghijklmnopqrstuvwxyz";   // input ids 2.. (0/1: <sos>/<eos>)
    private const string Kanas =
        "ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾタダチヂッツヅテデトドナニヌネノハバパヒビピフブプヘベペホボポマミムメモャヤュユョヨラリルレロヮワヲンヴー";
    private const int Heads = 4;

    private readonly Dense _eEmb, _kEmb, _encoderFc, _fc, _attnIn, _attnOut;
    private readonly GruCell _encoder, _encoderReverse, _preDecoder, _postDecoder;
    private readonly (float[] W, float[] B) _encoderNorm, _preDecNorm, _attnNorm, _postDecNorm;
    private readonly int _hidden;

    public Kanalizer(string safetensorsPath)
    {
        using var f = new SafeTensorsFile(safetensorsPath);
        Dense D(string w, string? b = null)
        {
            var weight = f.ReadFloat32(w, out var shape);
            return new Dense(weight, b is null ? null : f.ReadFloat32(b, out _), (int)shape[0], (int)shape[1]);
        }
        GruCell Gru(string p, string suffix = "") => new(
            D($"{p}.weight_ih_l0{suffix}", $"{p}.bias_ih_l0{suffix}"),
            D($"{p}.weight_hh_l0{suffix}", $"{p}.bias_hh_l0{suffix}"));
        (float[], float[]) Norm(string p) => (f.ReadFloat32(p + ".weight", out _), f.ReadFloat32(p + ".bias", out _));

        _eEmb = D("e_emb.weight");
        _kEmb = D("k_emb.weight");
        _encoder = Gru("encoder");
        _encoderReverse = Gru("encoder", "_reverse");
        _encoderNorm = Norm("encoder_norm");
        _encoderFc = D("encoder_fc.0.weight", "encoder_fc.0.bias");
        _preDecoder = Gru("pre_decoder");
        _preDecNorm = Norm("pre_dec_norm");
        _attnIn = D("attn.in_proj_weight", "attn.in_proj_bias");
        _attnOut = D("attn.out_proj.weight", "attn.out_proj.bias");
        _attnNorm = Norm("attn_norm");
        _postDecoder = Gru("post_decoder");
        _postDecNorm = Norm("post_dec_norm");
        _fc = D("fc.weight", "fc.bias");
        _hidden = _eEmb.Cols;
        if (_kEmb.Rows != Kanas.Length + 2 || _eEmb.Rows != Letters.Length + 2 || _hidden % Heads != 0)
            throw new InvalidDataException("kanalizer: the model does not match this version's vocabulary.");
    }

    /// <summary>
    /// The katakana of a lower-case English word (letters a–z; anything else is skipped). Decoding stops at the end
    /// token or after the word's length + 2 characters (kanalizer's MaxLength.Auto), whatever came out by then.
    /// </summary>
    public string Convert(string word)
    {
        var source = new List<int> { Sos };
        foreach (char c in word)
        {
            int i = Letters.IndexOf(c);
            if (i >= 0) source.Add(i + 2);
        }
        if (source.Count == 1) return "";
        int maxLength = source.Count - 1 + 2;
        source.Add(Eos);
        int t = source.Count, h = _hidden;

        // Encoder: a bidirectional GRU, layer norm, linear, tanh.
        var emb = source.Select(id => _eEmb.Row(id)).ToArray();
        var both = new float[t][];
        var state = new float[h];
        for (int i = 0; i < t; i++)
        {
            state = _encoder.Step(emb[i], state);
            both[i] = new float[2 * h];
            state.CopyTo(both[i], 0);
        }
        state = new float[h];
        for (int i = t - 1; i >= 0; i--)
        {
            state = _encoderReverse.Step(emb[i], state);
            state.CopyTo(both[i], h);
        }
        var memory = both.Select(x =>
        {
            var y = _encoderFc.Apply(LayerNorm(x, _encoderNorm));
            for (int k = 0; k < y.Length; k++) y[k] = MathF.Tanh(y[k]);
            return y;
        }).ToArray();
        // Keys and values of the attention, projected once.
        var keys = memory.Select(m => _attnIn.ApplyRows(m, h, 2 * h)).ToArray();
        var values = memory.Select(m => _attnIn.ApplyRows(m, 2 * h, 3 * h)).ToArray();

        var output = new StringBuilder();
        int token = Sos;
        float[] h1 = new float[h], h2 = new float[h];
        for (int step = 0; step < maxLength; step++)
        {
            h1 = _preDecoder.Step(_kEmb.Row(token), h1);
            var dec = LayerNorm(h1, _preDecNorm);
            var attended = LayerNorm(Attend(dec, keys, values), _attnNorm);
            h2 = _postDecoder.Step([.. dec, .. attended], h2);
            var logits = _fc.Apply(LayerNorm(h2, _postDecNorm));
            if (step == 0) logits[Eos] = float.MinValue;   // at least one character
            token = TensorPrimitives.IndexOfMax(logits);
            if (token == Eos) break;
            if (token >= 2) output.Append(Kanas[token - 2]);
        }
        return output.ToString();
    }

    private float[] Attend(float[] query, float[][] keys, float[][] values)
    {
        int h = _hidden, d = h / Heads;
        var q = _attnIn.ApplyRows(query, 0, h);
        var context = new float[h];
        var scores = new float[keys.Length];
        float scale = MathF.Sqrt(d);
        for (int head = 0; head < Heads; head++)
        {
            var qh = q.AsSpan(head * d, d);
            for (int j = 0; j < keys.Length; j++) scores[j] = TensorPrimitives.Dot(qh, keys[j].AsSpan(head * d, d)) / scale;
            TensorPrimitives.SoftMax(scores, scores);
            for (int j = 0; j < keys.Length; j++)
            {
                for (int k = 0; k < d; k++) context[head * d + k] += scores[j] * values[j][head * d + k];
            }
        }
        return _attnOut.Apply(context);
    }

    private static float[] LayerNorm(float[] x, (float[] W, float[] B) p)
    {
        float mean = TensorPrimitives.Average(x);
        float var = 0;
        foreach (var v in x) var += (v - mean) * (v - mean);
        float std = MathF.Sqrt(var / x.Length + 1e-5f);
        var y = new float[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = (x[i] - mean) / std * p.W[i] + p.B[i];
        return y;
    }

    /// <summary>A weight matrix (rows × cols, row-major) with an optional bias: y = W x + b.</summary>
    private sealed record Dense(float[] W, float[]? B, int Rows, int Cols)
    {
        public float[] Row(int i) => W.AsSpan(i * Cols, Cols).ToArray();

        public float[] Apply(float[] x) => ApplyRows(x, 0, Rows);

        /// <summary>Rows [from, to) of W x + b.</summary>
        public float[] ApplyRows(float[] x, int from, int to)
        {
            var y = new float[to - from];
            for (int r = from; r < to; r++) y[r - from] = TensorPrimitives.Dot(W.AsSpan(r * Cols, Cols), x) + (B?[r] ?? 0);
            return y;
        }
    }

    /// <summary>A PyTorch GRU cell (gates r, z, n).</summary>
    private sealed record GruCell(Dense Ih, Dense Hh)
    {
        public float[] Step(float[] x, float[] h)
        {
            var gi = Ih.Apply(x);
            var gh = Hh.Apply(h);
            int n = h.Length;
            var next = new float[n];
            for (int i = 0; i < n; i++)
            {
                float r = Sigmoid(gi[i] + gh[i]);
                float z = Sigmoid(gi[n + i] + gh[n + i]);
                float c = MathF.Tanh(gi[2 * n + i] + r * gh[2 * n + i]);
                next[i] = (1 - z) * c + z * h[i];
            }
            return next;
        }

        private static float Sigmoid(float v) => 1 / (1 + MathF.Exp(-v));
    }
}

/// <summary>
/// VOICEVOX ENGINE's reading of English words (tts_pipeline/katakana_english.py): each run of Latin letters (half- or
/// full-width) is cut into words at capitals ("VoiceVox" → Voice, Vox); a word of one letter or all capitals is read
/// letter by letter (Open JTalk's names of the letters), any other with <see cref="Kanalizer"/>. Spaces between two
/// converted words are dropped, as VOICEVOX drops the pause they would make.
/// </summary>
public static partial class KatakanaEnglish
{
    private static readonly Dictionary<char, string> LetterNames = new()
    {
        ['A'] = "エー", ['B'] = "ビー", ['C'] = "シー", ['D'] = "ディー", ['E'] = "イー", ['F'] = "エフ", ['G'] = "ジー",
        ['H'] = "エイチ", ['I'] = "アイ", ['J'] = "ジェー", ['K'] = "ケー", ['L'] = "エル", ['M'] = "エム", ['N'] = "エヌ",
        ['O'] = "オー", ['P'] = "ピー", ['Q'] = "キュー", ['R'] = "アール", ['S'] = "エス", ['T'] = "ティー", ['U'] = "ユー",
        ['V'] = "ブイ", ['W'] = "ダブリュー", ['X'] = "エックス", ['Y'] = "ワイ", ['Z'] = "ズィー",
    };

    [GeneratedRegex("[A-Za-zＡ-Ｚａ-ｚ]+(?:[ \u3000]+[A-Za-zＡ-Ｚａ-ｚ]+)*")]
    private static partial Regex LatinRuns();

    [GeneratedRegex("[A-Za-z][a-z]*")]
    private static partial Regex Words();

    /// <summary><paramref name="text"/> with its English words in katakana.</summary>
    public static string Apply(string text, Kanalizer kanalizer) => LatinRuns().Replace(text, m =>
    {
        var sb = new StringBuilder();
        foreach (var run in m.Value.Split([' ', '\u3000'], StringSplitOptions.RemoveEmptyEntries))
        {
            sb.Append(Convert(Hankaku(run), kanalizer));
        }
        return sb.ToString();
    });

    /// <summary>The katakana of a run of half-width letters.</summary>
    public static string Convert(string letters, Kanalizer kanalizer)
    {
        var sb = new StringBuilder();
        foreach (Match w in Words().Matches(letters))
        {
            string word = w.Value;
            if (word.Length == 1 || word == word.ToUpperInvariant())
            {
                foreach (char c in word) sb.Append(LetterNames[char.ToUpperInvariant(c)]);
            }
            else
            {
                sb.Append(kanalizer.Convert(word.ToLowerInvariant()));
            }
        }
        return sb.ToString();
    }

    private static string Hankaku(string s) => string.Create(s.Length, s, (span, src) =>
    {
        for (int i = 0; i < src.Length; i++) span[i] = src[i] is >= 'Ａ' and <= 'Ｚ' or >= 'ａ' and <= 'ｚ' ? (char)(src[i] - 0xFEE0) : src[i];
    });
}
