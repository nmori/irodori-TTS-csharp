using System.Text;
using System.Text.Json.Nodes;

namespace IrodoriTts.Server.Voicevox;

/// <summary>
/// Carries the text through VOICEVOX's AudioQuery. Irodori-TTS reads the sentence itself (kanji included) and has
/// no accent or mora model, so the "accent phrases" handed to the editor are the sentence cut at punctuation, one
/// "mora" per character. The editor sends them back with /synthesis, and joining the mora texts gives the sentence
/// again, also after the editor has merged or split phrases or the user has retyped a reading in kana.
/// </summary>
internal static class VoicevoxText
{
    /// <summary>Characters that end an accent phrase; they become its pause mora.</summary>
    private const string PauseChars = "、。，,．.！!？?…‥\n\r";

    /// <summary>The placeholder length and pitch of each mora (a character): the model has no morae.</summary>
    public const double MoraSeconds = 0.12, MoraPitch = 5.8;
    public const double PauseSeconds = 0.3;

    /// <summary>The accent phrases for <paramref name="text"/> (AquesTalk-like kana when <paramref name="isKana"/>).</summary>
    public static JsonArray ToAccentPhrases(string text, bool isKana = false)
    {
        if (isKana) text = text.Replace("'", "").Replace("_", "").Replace("/", "");
        var phrases = new JsonArray();
        var moras = new List<string>();
        var pause = new StringBuilder();

        void Close()
        {
            if (moras.Count == 0) return;
            string all = string.Concat(moras) + pause;
            var phrase = new JsonObject
            {
                ["moras"] = new JsonArray(moras.Select(m => (JsonNode)Mora(m)).ToArray()),
                ["accent"] = moras.Count,
                ["pause_mora"] = pause.Length > 0 ? PauseMora(pause.ToString()) : null,
                ["is_interrogative"] = all.TrimEnd().EndsWith('?') || all.TrimEnd().EndsWith('？'),
            };
            phrases.Add(phrase);
            moras.Clear();
            pause.Clear();
        }

        foreach (var element in TextElements(text))
        {
            bool isPause = element.Length == 1 && PauseChars.Contains(element[0]);
            bool isSpace = string.IsNullOrWhiteSpace(element) && !isPause;
            if (isPause && moras.Count > 0)
            {
                pause.Append(element);
            }
            else if (isSpace)
            {
                // Spaces matter between words of Latin text: keep them with what precedes them.
                if (pause.Length > 0) pause.Append(element);
                else if (moras.Count > 0) moras[^1] += element;
            }
            else
            {
                if (pause.Length > 0) Close();
                moras.Add(element);
            }
        }
        Close();
        return phrases;
    }

    /// <summary>The sentence carried by <paramref name="accentPhrases"/> (the inverse of <see cref="ToAccentPhrases"/>).</summary>
    public static string FromAccentPhrases(JsonNode? accentPhrases)
    {
        var sb = new StringBuilder();
        if (accentPhrases is not JsonArray phrases) return "";
        foreach (var phrase in phrases.OfType<JsonObject>())
        {
            if (phrase["moras"] is JsonArray moras)
            {
                foreach (var mora in moras.OfType<JsonObject>()) sb.Append(mora["text"]?.GetValue<string>());
            }
            if (phrase["pause_mora"] is JsonObject pauseMora) sb.Append(pauseMora["text"]?.GetValue<string>());
        }
        return Normalize(sb.ToString());
    }

    /// <summary>Text as it is synthesized: line breaks as spaces, trimmed.</summary>
    public static string Normalize(string text) => text.Replace("\r", "").Replace("\n", " ").Trim();

    /// <summary>The AquesTalk-like "kana" field of an AudioQuery: read-only for the editor, here simply the text.</summary>
    public static string Kana(JsonArray phrases) => FromAccentPhrases(phrases);

    private static JsonObject Mora(string text) => new()
    {
        ["text"] = text,
        ["consonant"] = null,
        ["consonant_length"] = null,
        ["vowel"] = "a",
        ["vowel_length"] = MoraSeconds,
        ["pitch"] = MoraPitch,
    };

    private static JsonObject PauseMora(string text) => new()
    {
        ["text"] = text,
        ["consonant"] = null,
        ["consonant_length"] = null,
        ["vowel"] = "pau",
        ["vowel_length"] = PauseSeconds,
        ["pitch"] = 0.0,
    };

    /// <summary>User-perceived characters, so an emoji or a combining mark stays one mora.</summary>
    private static IEnumerable<string> TextElements(string text)
    {
        var e = System.Globalization.StringInfo.GetTextElementEnumerator(text);
        while (e.MoveNext()) yield return (string)e.Current;
    }
}
