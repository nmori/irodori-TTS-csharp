using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace IrodoriTts.Server.Voicevox;

/// <summary>
/// VOICEVOX's user dictionary (/user_dict, /user_dict_word, /import_user_dict), kept in user_dict.json next to the
/// voices folder. The editor keeps the dictionaries of all its engines in step (it adds a word to its first engine
/// and imports the merged dictionary into the others at every start), so the words come here whichever engine the
/// user edits them in.
/// <para>
/// Irodori-TTS reads the text itself, without a morphological analyser, so a word is applied by replacing its surface
/// in the text with its pronunciation (katakana) before the text becomes accent phrases: longer surfaces first, then
/// higher priority. Half-width and full-width letters match each other (VOICEVOX stores surfaces in full width). The
/// accent type is kept for the editor but does not change the reading.
/// </para>
/// </summary>
public sealed class VoicevoxUserDict
{
    /// <summary>Part of speech of each VOICEVOX word type (user_dict_word.py part_of_speech_data).</summary>
    private static readonly Dictionary<string, (string Pos, string D1, string D2, string D3, int ContextId)> WordTypes = new()
    {
        ["PROPER_NOUN"] = ("名詞", "固有名詞", "一般", "*", 1348),
        ["COMMON_NOUN"] = ("名詞", "一般", "*", "*", 1345),
        ["VERB"] = ("動詞", "自立", "*", "*", 642),
        ["ADJECTIVE"] = ("形容詞", "自立", "*", "*", 20),
        ["SUFFIX"] = ("名詞", "接尾", "一般", "*", 1358),
    };

    public const int MinPriority = 0;
    public const int MaxPriority = 10;

    /// <summary>Most words kept (a dictionary is a few hundred words; this bounds a bad import).</summary>
    public const int MaxWords = 10000;

    // Kana that form one mora together (text_utility.py _MORA_PATTERN), else one katakana is one mora.
    private static readonly Regex MoraPattern = new(
        "(?:[イ][ェ]|[ヴ][ャュョ]|[ウクグトド][ゥ]|[テデ][ィェャュョ]|[クグ][ヮ]" +
        "|[キシチニヒミリギジヂビピ][ェャュョ]|[キニヒミリギビピ][ィ]" +
        "|[クツフヴグ][ァ]|[ウクスツフヴグズ][ィ]|[ウクツフヴグ][ェォ]|[ァ-ヴー])", RegexOptions.CultureInvariant);

    private readonly object _gate = new();
    // Replaced whole by each change, once the file has it (see Commit).
    private Dictionary<string, JsonObject> _words = new(StringComparer.OrdinalIgnoreCase);
    private List<(string Surface, string Pronunciation, int Priority)>? _entries;

    /// <summary>The file the dictionary is kept in (null: in memory only).</summary>
    public string? FilePath { get; }

    /// <summary>
    /// What could not be read at start-up, or null: the whole file (the dictionary then starts empty) or some words
    /// (the others are used). Either way the file as it was is copied to <c>.bak</c> next to it first, since the next
    /// change writes the file without what could not be read.
    /// </summary>
    public string? LoadError { get; }

    public VoicevoxUserDict(string? filePath)
    {
        FilePath = filePath;
        if (filePath is null || !File.Exists(filePath)) return;
        var skipped = new List<string>();
        try
        {
            if (JsonNode.Parse(File.ReadAllText(filePath)) is not JsonObject stored) throw new JsonException("JSON のオブジェクトではありません。");
            foreach (var (id, node) in stored)
            {
                // A word that fails VOICEVOX's checks (a hand edit, or a check added since) is left out on its own.
                try
                {
                    _words[id] = node is JsonObject w ? Normalize(w) : throw new ArgumentException("オブジェクトではありません。");
                }
                catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
                {
                    skipped.Add($"{id}（{ex.Message}）");
                }
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or ArgumentException or InvalidOperationException)
        {
            _words.Clear();
            LoadError = $"ユーザー辞書 {filePath} を読めませんでした（空の辞書で始めます）: {ex.Message}{Backup(filePath)}";
            return;
        }
        if (skipped.Count > 0)
        {
            const int shown = 5;
            string list = string.Join("、", skipped.Take(shown)) + (skipped.Count > shown ? $" ほか {skipped.Count - shown} 語" : "");
            LoadError = $"ユーザー辞書 {filePath} の {skipped.Count} 語を読めませんでした（ほかの {_words.Count} 語は使います）: {list}{Backup(filePath)}";
        }
    }

    // Copy the file as it was read to .bak (the note for LoadError).
    private static string Backup(string filePath)
    {
        string backup = filePath + ".bak";
        try
        {
            File.Copy(filePath, backup, overwrite: true);
            return $"。元のファイルは {backup} に残しました";
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return $"。元のファイルを {backup} に残せませんでした（{ex.Message}）";
        }
    }

    /// <summary>GET /user_dict: the words by UUID.</summary>
    public JsonObject Read()
    {
        lock (_gate)
        {
            var all = new JsonObject();
            foreach (var (id, word) in _words.OrderBy(w => w.Value["yomi"]?.GetValue<string>(), StringComparer.Ordinal)) all[id] = word.DeepClone();
            return all;
        }
    }

    /// <summary>POST /user_dict_word: add a word and return its UUID.</summary>
    public string Add(string surface, string pronunciation, int accentType, string? wordType, int? priority)
    {
        var word = Create(surface, pronunciation, accentType, wordType, priority);
        lock (_gate)
        {
            if (_words.Count >= MaxWords) throw new ArgumentException($"ユーザー辞書に登録できる単語は {MaxWords} 語までです。");
            string id = Guid.NewGuid().ToString();
            var next = Copy();
            next[id] = word;
            Commit(next);
            return id;
        }
    }

    /// <summary>PUT /user_dict_word/{uuid}. False when there is no such word.</summary>
    public bool Rewrite(string id, string surface, string pronunciation, int accentType, string? wordType, int? priority)
    {
        var word = Create(surface, pronunciation, accentType, wordType, priority);
        lock (_gate)
        {
            if (!_words.ContainsKey(id)) return false;
            var next = Copy();
            next[id] = word;
            Commit(next);
            return true;
        }
    }

    /// <summary>DELETE /user_dict_word/{uuid}. False when there is no such word.</summary>
    public bool Delete(string id)
    {
        lock (_gate)
        {
            if (!_words.ContainsKey(id)) return false;
            var next = Copy();
            next.Remove(id);
            Commit(next);
            return true;
        }
    }

    /// <summary>
    /// POST /import_user_dict: add the words of another dictionary (UUID → UserDictWord); with
    /// <paramref name="overwrite"/> a word whose UUID is already here is replaced, else it is kept.
    /// </summary>
    public void Import(JsonObject words, bool overwrite)
    {
        var incoming = new List<(string Id, JsonObject Word)>();
        foreach (var (id, node) in words)
        {
            if (!Guid.TryParse(id, out _)) throw new ArgumentException($"単語の ID が UUID ではありません: {id}");
            if (node is not JsonObject w) throw new ArgumentException($"単語 {id} がオブジェクトではありません。");
            incoming.Add((id, Normalize(w)));
        }
        lock (_gate)
        {
            int added = incoming.Count(x => !_words.ContainsKey(x.Id));
            if (_words.Count + added > MaxWords) throw new ArgumentException($"ユーザー辞書に登録できる単語は {MaxWords} 語までです。");
            var next = Copy();
            foreach (var (id, word) in incoming)
            {
                if (overwrite || !next.ContainsKey(id)) next[id] = word;
            }
            Commit(next);
        }
    }

    /// <summary>The text with the dictionary's surfaces replaced by their pronunciations.</summary>
    public string Apply(string text) => Apply(text, int.MaxValue)!;

    /// <summary>
    /// The text with the dictionary's surfaces replaced by their pronunciations, or null when the readings make it
    /// longer than <paramref name="maxLength"/> (and than the text itself): a word with a long pronunciation would
    /// otherwise multiply the text, stopped here before anything is built from it.
    /// </summary>
    public string? Apply(string text, int maxLength)
    {
        int bound = Math.Max(maxLength, text.Length);
        List<(string Surface, string Pronunciation, int Priority)> entries;
        lock (_gate)
        {
            entries = _entries ??= _words.Values
                .Select(w => (Surface: w["surface"]!.GetValue<string>(), Pronunciation: w["pronunciation"]!.GetValue<string>(), Priority: w["priority"]!.GetValue<int>()))
                .Where(e => e.Surface.Length > 0)
                .OrderByDescending(e => e.Surface.Length).ThenByDescending(e => e.Priority).ThenBy(e => e.Surface, StringComparer.Ordinal)
                .ToList();
        }
        if (entries.Count == 0 || text.Length == 0) return text;
        var sb = new StringBuilder(text.Length);
        int i = 0;
        while (i < text.Length)
        {
            var match = entries.FirstOrDefault(e => MatchesAt(text, i, e.Surface));
            if (match.Surface is null)
            {
                sb.Append(text[i]);
                i++;
            }
            else
            {
                if (sb.Length + match.Pronunciation.Length > bound) return null;
                sb.Append(match.Pronunciation);
                i += match.Surface.Length;
            }
            if (sb.Length > bound) return null;
        }
        return sb.ToString();
    }

    private static bool MatchesAt(string text, int at, string zenkakuSurface)
    {
        if (at + zenkakuSurface.Length > text.Length) return false;
        for (int k = 0; k < zenkakuSurface.Length; k++)
        {
            if (Zenkaku(text[at + k]) != zenkakuSurface[k]) return false;
        }
        return true;
    }

    /// <summary>Half-width ASCII (! to ~) as full width, as VOICEVOX stores surfaces.</summary>
    public static char Zenkaku(char c) => c is >= '!' and <= '~' ? (char)(c + 0xFEE0) : c;

    public static string Zenkaku(string s) => string.Create(s.Length, s, (span, src) =>
    {
        for (int i = 0; i < src.Length; i++) span[i] = Zenkaku(src[i]);
    });

    /// <summary>Morae of a katakana pronunciation (VOICEVOX's count_mora).</summary>
    public static int CountMora(string pronunciation) => MoraPattern.Matches(pronunciation).Count;

    /// <summary>VOICEVOX's checks of a pronunciation (katakana only, no run of small kana); the error, or null.</summary>
    public static string? CheckPronunciation(string p)
    {
        if (p.Length == 0 || !p.All(c => c is >= 'ァ' and <= 'ヴ' or 'ー')) return "発音は有効なカタカナでなくてはいけません。";
        const string sutegana = "ァィゥェォャュョヮッ";
        for (int i = 0; i < p.Length; i++)
        {
            if (sutegana.Contains(p[i]) && i < p.Length - 1
                && (sutegana[..^1].Contains(p[i + 1]) || (p[i] == 'ッ' && p[i + 1] == 'ッ')))
                return "無効な発音です。(捨て仮名の連続)";
            if (p[i] == 'ヮ' && i != 0 && p[i - 1] is not ('ク' or 'グ')) return "無効な発音です。(「くゎ」「ぐゎ」以外の「ゎ」の使用)";
        }
        return null;
    }

    private static JsonObject Create(string surface, string pronunciation, int accentType, string? wordType, int? priority)
    {
        wordType = string.IsNullOrEmpty(wordType) ? "PROPER_NOUN" : wordType;
        if (!WordTypes.TryGetValue(wordType, out var pos)) throw new ArgumentException("不明な品詞です");
        int prio = priority ?? 5;
        if (prio is < MinPriority or > MaxPriority) throw new ArgumentException("優先度の値が無効です");
        return Normalize(new JsonObject
        {
            ["surface"] = surface,
            ["priority"] = prio,
            ["context_id"] = pos.ContextId,
            ["part_of_speech"] = pos.Pos,
            ["part_of_speech_detail_1"] = pos.D1,
            ["part_of_speech_detail_2"] = pos.D2,
            ["part_of_speech_detail_3"] = pos.D3,
            ["inflectional_type"] = "*",
            ["inflectional_form"] = "*",
            ["stem"] = "*",
            ["yomi"] = pronunciation,
            ["pronunciation"] = pronunciation,
            ["accent_type"] = accentType,
            ["mora_count"] = null,
            ["accent_associative_rule"] = "*",
        });
    }

    /// <summary>Check a UserDictWord as VOICEVOX does and fill in what it computes (full-width surface, mora count).</summary>
    private static JsonObject Normalize(JsonObject w)
    {
        static string Str(JsonObject w, string key, bool csvSafe = true)
        {
            string s = w[key] is JsonValue v && v.TryGetValue<string>(out var x) ? x : throw new ArgumentException($"{key} がありません。");
            if (s.Contains('\n') || s.Contains('\r')) throw new ArgumentException("ユーザー辞書データ内に改行が含まれています。");
            if (s.Contains('\0')) throw new ArgumentException("ユーザー辞書データ内にnull文字が含まれています。");
            if (csvSafe && (s.Contains(',') || s.Contains('"'))) throw new ArgumentException("ユーザー辞書データ内にカンマかダブルクォートが含まれています。");
            return s;
        }
        static int Int(JsonObject w, string key, int? fallback = null) =>
            w[key] is JsonValue v && v.TryGetValue<int>(out var x) ? x
            : w[key] is null && fallback is int f ? f
            : throw new ArgumentException($"{key} は整数で指定してください。");

        string surface = Zenkaku(Str(w, "surface", csvSafe: false));
        if (surface.Length == 0) throw new ArgumentException("表層形が空です。");
        string pronunciation = Str(w, "pronunciation");
        if (CheckPronunciation(pronunciation) is string error) throw new ArgumentException(error);
        int priority = Int(w, "priority");
        if (priority is < MinPriority or > MaxPriority) throw new ArgumentException("優先度の値が無効です");
        int moraCount = w["mora_count"] is null ? CountMora(pronunciation) : Int(w, "mora_count");
        int accentType = Int(w, "accent_type");
        if (accentType < 0 || accentType > moraCount)
            throw new ArgumentException($"誤ったアクセント型です({accentType})。 expect: 0 <= accent_type <= {moraCount}");
        return new JsonObject
        {
            ["surface"] = surface,
            ["priority"] = priority,
            ["context_id"] = Int(w, "context_id", 1348),
            ["part_of_speech"] = Str(w, "part_of_speech"),
            ["part_of_speech_detail_1"] = Str(w, "part_of_speech_detail_1"),
            ["part_of_speech_detail_2"] = Str(w, "part_of_speech_detail_2"),
            ["part_of_speech_detail_3"] = Str(w, "part_of_speech_detail_3"),
            ["inflectional_type"] = Str(w, "inflectional_type"),
            ["inflectional_form"] = Str(w, "inflectional_form"),
            ["stem"] = Str(w, "stem"),
            ["yomi"] = Str(w, "yomi"),
            ["pronunciation"] = pronunciation,
            ["accent_type"] = accentType,
            ["mora_count"] = moraCount,
            ["accent_associative_rule"] = Str(w, "accent_associative_rule"),
        };
    }

    // Called under _gate: the words to change (the words in use are not touched until the file has the change).
    private Dictionary<string, JsonObject> Copy() => new(_words, StringComparer.OrdinalIgnoreCase);

    // Called under _gate: write the changed words to the file whole (through a temporary file, so a crash leaves the
    // old dictionary rather than half of it), then use them. A failed write throws and changes nothing, so the
    // request that failed can be sent again.
    private void Commit(Dictionary<string, JsonObject> next)
    {
        if (FilePath is not null)
        {
            var all = new JsonObject();
            foreach (var (id, word) in next) all[id] = word.DeepClone();
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(FilePath))!);
            string temp = FilePath + ".tmp";
            File.WriteAllText(temp, all.ToJsonString(new JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
            File.Move(temp, FilePath, overwrite: true);
        }
        _words = next;
        _entries = null;
    }
}
