using System.Text;

namespace IrodoriTts.Server.Voicevox;

/// <summary>
/// Katakana morae and their phonemes, as VOICEVOX writes them (Open JTalk's phonemes: consonants k, ky, sh, ch, ts,
/// j…; vowels a i u e o, devoiced A I U E O, N for ン and cl for ッ).
/// </summary>
internal static class VoicevoxMoras
{
    /// <summary>The vowels a mora may have (VOICEVOX's; upper case: devoiced).</summary>
    public static readonly string[] Vowels = ["a", "i", "u", "e", "o", "A", "I", "U", "E", "O", "N", "cl"];

    private static readonly Dictionary<string, (string? Consonant, string Vowel)> FromKana = new();
    private static readonly Dictionary<(string?, string), string> ToKana = new();

    static VoicevoxMoras()
    {
        // The first spelling of a pair of phonemes is the one written for it (ジ before ヂ, ズ before ヅ, オ before ヲ).
        void Add(string? consonant, string vowels, params string[] kana)
        {
            var vs = vowels.Split(' ');
            for (int i = 0; i < kana.Length; i++)
            {
                if (kana[i].Length == 0) continue;
                FromKana.TryAdd(kana[i], (consonant, vs[i]));
                ToKana.TryAdd((consonant, vs[i]), kana[i]);
            }
        }
        const string aiueo = "a i u e o", auo = "a u e o";
        Add(null, aiueo, "ア", "イ", "ウ", "エ", "オ");
        Add("k", aiueo, "カ", "キ", "ク", "ケ", "コ");
        Add("ky", auo, "キャ", "キュ", "キェ", "キョ");
        Add("kw", "a", "クヮ");
        Add("kw", "a", "クァ");
        Add("g", aiueo, "ガ", "ギ", "グ", "ゲ", "ゴ");
        Add("gy", auo, "ギャ", "ギュ", "ギェ", "ギョ");
        Add("gw", "a", "グヮ");
        Add("gw", "a", "グァ");
        Add("s", aiueo, "サ", "スィ", "ス", "セ", "ソ");
        Add("sh", aiueo, "シャ", "シ", "シュ", "シェ", "ショ");
        Add("z", aiueo, "ザ", "ズィ", "ズ", "ゼ", "ゾ");
        Add("j", aiueo, "ジャ", "ジ", "ジュ", "ジェ", "ジョ");
        Add("t", aiueo, "タ", "ティ", "トゥ", "テ", "ト");
        Add("ty", auo, "テャ", "テュ", "テェ", "テョ");
        Add("ch", aiueo, "チャ", "チ", "チュ", "チェ", "チョ");
        Add("ts", aiueo, "ツァ", "ツィ", "ツ", "ツェ", "ツォ");
        Add("d", aiueo, "ダ", "ディ", "ドゥ", "デ", "ド");
        Add("dy", auo, "デャ", "デュ", "デェ", "デョ");
        Add("n", aiueo, "ナ", "ニ", "ヌ", "ネ", "ノ");
        Add("ny", auo, "ニャ", "ニュ", "ニェ", "ニョ");
        Add("h", "a i e o", "ハ", "ヒ", "ヘ", "ホ");
        Add("hy", auo, "ヒャ", "ヒュ", "ヒェ", "ヒョ");
        Add("f", aiueo, "ファ", "フィ", "フ", "フェ", "フォ");
        Add("fy", "u", "フュ");
        Add("b", aiueo, "バ", "ビ", "ブ", "ベ", "ボ");
        Add("by", auo, "ビャ", "ビュ", "ビェ", "ビョ");
        Add("p", aiueo, "パ", "ピ", "プ", "ペ", "ポ");
        Add("py", auo, "ピャ", "ピュ", "ピェ", "ピョ");
        Add("m", aiueo, "マ", "ミ", "ム", "メ", "モ");
        Add("my", auo, "ミャ", "ミュ", "ミェ", "ミョ");
        Add("y", "a u e o", "ヤ", "ユ", "イェ", "ヨ");
        Add("r", aiueo, "ラ", "リ", "ル", "レ", "ロ");
        Add("ry", auo, "リャ", "リュ", "リェ", "リョ");
        Add("w", "a i e o", "ワ", "ウィ", "ウェ", "ウォ");
        Add("v", aiueo, "ヴァ", "ヴィ", "ヴ", "ヴェ", "ヴォ");
        // Other spellings of the same sounds.
        Add("j", aiueo, "ヂャ", "ヂ", "ヂュ", "ヂェ", "ヂョ");
        Add("z", "u", "ヅ");
        Add(null, "o i e", "ヲ", "ヰ", "ヱ");
        Add("w", "a", "ヮ");
        Add("k", "a e", "ヵ", "ヶ");
        Add(null, aiueo, "ァ", "ィ", "ゥ", "ェ", "ォ");
        Add(null, "N", "ン");
        Add(null, "cl", "ッ");
    }

    /// <summary>Whether <paramref name="phoneme"/> is a vowel (or ン / ッ) of VOICEVOX's.</summary>
    public static bool IsVowel(string phoneme) => Array.IndexOf(Vowels, phoneme) >= 0;

    /// <summary>Hiragana in katakana (other characters unchanged).</summary>
    public static string ToKatakana(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (char c in text) sb.Append(c is >= 'ぁ' and <= 'ゖ' ? (char)(c + 0x60) : c);
        return sb.ToString();
    }

    /// <summary>
    /// The morae of <paramref name="kana"/> (katakana or hiragana) with their phonemes, longest spelling first; ー
    /// is the vowel of the mora before it. Null when something in it is not kana.
    /// </summary>
    public static List<(string Text, string? Consonant, string Vowel)>? Split(string kana)
    {
        kana = ToKatakana(kana);
        var list = new List<(string, string?, string)>();
        for (int i = 0; i < kana.Length;)
        {
            int read = Read(kana, i, list.Count > 0 ? list[^1].Item3 : null, out var mora);
            if (read == 0) return null;
            list.Add(mora);
            i += read;
        }
        return list;
    }

    /// <summary>
    /// The mora of katakana <paramref name="kana"/> at <paramref name="at"/> (the longest spelling there; ー is
    /// <paramref name="previousVowel"/>): how many characters it takes, 0 if none is there.
    /// </summary>
    public static int Read(string kana, int at, string? previousVowel, out (string Text, string? Consonant, string Vowel) mora)
    {
        mora = default;
        if (at >= kana.Length) return 0;
        if (kana[at] == 'ー')
        {
            if (previousVowel is null) return 0;
            mora = ("ー", null, previousVowel is "N" or "cl" ? previousVowel : previousVowel.ToLowerInvariant());
            return 1;
        }
        if (at + 1 < kana.Length && FromKana.TryGetValue(kana.Substring(at, 2), out var two))
        {
            mora = (kana.Substring(at, 2), two.Consonant, two.Vowel);
            return 2;
        }
        if (FromKana.TryGetValue(kana.Substring(at, 1), out var one))
        {
            mora = (kana.Substring(at, 1), one.Consonant, one.Vowel);
            return 1;
        }
        return 0;
    }

    /// <summary>
    /// How a mora of these phonemes is written: <paramref name="previousVowel"/> repeated is ー. Pairs no kana spells
    /// are written by their vowel.
    /// </summary>
    public static string Text(string? consonant, string vowel, string? previousVowel = null)
    {
        string v = vowel is "N" or "cl" ? vowel : vowel.ToLowerInvariant();
        if (consonant is null && previousVowel is not null && v is "a" or "i" or "u" or "e" or "o"
            && previousVowel.Equals(v, StringComparison.OrdinalIgnoreCase))
            return "ー";
        return ToKana.TryGetValue((consonant, v), out var kana) ? kana : ToKana.TryGetValue((null, v), out var plain) ? plain : "？";
    }
}
