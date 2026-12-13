using System.Text;
using System.Text.RegularExpressions;
using IrodoriTts.Text;

namespace IrodoriTts.V5;

/// <summary>
/// Reading-text normalization of the v5 release (port of <c>irodori_tts/text_normalization.py</c>). Differs from
/// <see cref="TextNormalizer"/> (v1–v4.1): tabs and full-width spaces become spaces, English hyphens and dashes are
/// kept, and annotation tags (<c>[...]</c>, <c>&lt;tag&gt;</c>) can be preserved verbatim.
/// </summary>
public static partial class TextNormalizerV5
{
    // Same order as the Python dict (insertion order).
    private static readonly (string Old, string New)[] SimpleReplaceMap =
    [
        ("\t", " "),
        (@"\[n\]", ""),
        ("[n]", ""),
        ("　", " "),
        ("？", "?"),
        ("！", "!"),
        ("♥", "♡"),
        ("●", "○"),
        ("◯", "○"),
        ("〇", "○"),
    ];

    // U+E63E (a private-use character, as in Irodori-TTS) is written as an escape: it does not show.
    [GeneratedRegex("[▼♀♂《》≪≫①②③④⑤⑥\uE63E]")]
    private static partial Regex SymbolsRegex();

    [GeneratedRegex("[˗‐-‒⁃−]")]
    private static partial Regex HyphensRegex();

    [GeneratedRegex("[―⸺⸻]")]
    private static partial Regex DashesRegex();

    [GeneratedRegex("[⎯⏤─━]")]
    private static partial Regex LinesRegex();

    [GeneratedRegex("[～〜]")]
    private static partial Regex WaveDashRegex();

    [GeneratedRegex("…{3,}")]
    private static partial Regex LongEllipsisRegex();

    /// <summary>A complete <c>[description]</c> or <c>&lt;tag&gt;</c>, as written in the text.</summary>
    [GeneratedRegex(@"\[[^\[\]]*\]|<[^<>]*>")]
    public static partial Regex AnnotationTagRegex();

    /// <summary>Remove annotation syntax and descriptions, keeping the enclosed spoken text.</summary>
    public static string StripAnnotationTags(string text) => AnnotationTagRegex().Replace(text, "");

    /// <summary>The text without its tags, only when it had some and spoken text remains (else null).</summary>
    public static string? TagDropoutText(string text)
    {
        string stripped = StripAnnotationTags(text);
        return stripped != text && stripped.Trim().Length > 0 ? stripped : null;
    }

    /// <summary>Normalize reading text, optionally preserving complete annotation tags verbatim.</summary>
    public static string Normalize(string text, bool preserveTags)
    {
        var tags = new List<string>();
        string marker = "";
        if (preserveTags)
        {
            while (text.Contains(marker, StringComparison.Ordinal))
            {
                marker = char.ConvertFromUtf32(char.ConvertToUtf32(marker, 0) + 1);
            }
            text = AnnotationTagRegex().Replace(text, m =>
            {
                tags.Add(m.Value);
                return $"{marker}{tags.Count - 1}{marker}";
            });
        }
        foreach (var (oldValue, newValue) in SimpleReplaceMap)
        {
            text = text.Replace(oldValue, newValue, StringComparison.Ordinal);
        }
        text = SymbolsRegex().Replace(text, "");
        text = HyphensRegex().Replace(text, "-");
        text = DashesRegex().Replace(text, "—");
        text = LinesRegex().Replace(text, "");
        text = WaveDashRegex().Replace(text, "ー");
        text = LongEllipsisRegex().Replace(text, "……");
        text = TextNormalizer.StripOuterBrackets(text);
        text = text.Normalize(NormalizationForm.FormKC);
        text = text.Replace("...", "…", StringComparison.Ordinal);
        text = text.Replace("..", "…", StringComparison.Ordinal);
        for (int i = 0; i < tags.Count; i++)
        {
            text = text.Replace($"{marker}{i}{marker}", tags[i], StringComparison.Ordinal);
        }
        return text;
    }
}

/// <summary>Tokenization of the v5 text conditions (port of <c>encode_text_conditions</c> in <c>tokenizer.py</c>).</summary>
public sealed class TextConditionEncoderV5(TextTokenizer tokenizer)
{
    public TextTokenizer Tokenizer { get; } = tokenizer;

    /// <summary>
    /// Token ids (B, S), right-padded, and their mask. Nothing is truncated: a row with no token or with more than
    /// <paramref name="limit"/> tokens is an error.
    /// </summary>
    public (long[,] Ids, bool[,] Mask) EncodeStrict(IReadOnlyList<string> texts, int limit, string name)
    {
        if (limit <= 0) throw new ArgumentException($"{name} token limit must be positive");
        var encoded = texts.Select(t => Tokenizer.Encode(t)).ToList();
        for (int row = 0; row < encoded.Count; row++)
        {
            if (encoded[row].Count == 0 || encoded[row].Count > limit)
            {
                throw new ArgumentException($"{name} row {row}: {encoded[row].Count} tokens outside [1,{limit}]; truncation is disabled");
            }
        }
        int width = encoded.Max(e => e.Count);
        var ids = new long[encoded.Count, width];
        var mask = new bool[encoded.Count, width];
        for (int r = 0; r < encoded.Count; r++)
        {
            for (int c = 0; c < width; c++)
            {
                bool valid = c < encoded[r].Count;
                ids[r, c] = valid ? encoded[r][c] : Tokenizer.PadTokenId;
                mask[r, c] = valid;
            }
        }
        return (ids, mask);
    }

    /// <summary>
    /// A caption encoded behind its <c>"Voice: "</c> / <c>"Style: "</c> prefix; the mask row of an empty caption is
    /// all false.
    /// </summary>
    public (long[,] Ids, bool[,] Mask) EncodeCaption(IReadOnlyList<string> captions, string name, int limit)
    {
        string prefix = char.ToUpperInvariant(name[0]) + name[1..] + ": ";
        var (ids, mask) = EncodeStrict(captions.Select(c => prefix + c).ToList(), limit, name);
        for (int r = 0; r < captions.Count; r++)
        {
            if (captions[r].Trim().Length > 0) continue;
            for (int c = 0; c < mask.GetLength(1); c++) mask[r, c] = false;
        }
        return (ids, mask);
    }
}
