using System.Security.Cryptography;
using System.Text;

namespace IrodoriTts.Server.Voicevox;

/// <summary>A VOICEVOX style: one voice of the voices folder spoken by one of the server's models.</summary>
internal sealed record VoicevoxStyle(int Id, string Name, VoiceSpec Voice, string ModelId);

/// <summary>A VOICEVOX speaker (character): one voice of the voices folder, with a style per model.</summary>
internal sealed record VoicevoxSpeaker(string Uuid, string Name, VoiceSpec Voice, IReadOnlyList<VoicevoxStyle> Styles);

/// <summary>
/// Maps the voices folder and the served models onto VOICEVOX speakers and styles. Ids are derived from the
/// voice and model names, so they stay the same across restarts (VOICEVOX keeps style ids in projects and presets).
/// </summary>
internal static class VoicevoxCatalog
{
    /// <summary>Style names for the models this server serves by default.</summary>
    public static string StyleName(string modelId, string mainModelId) => modelId switch
    {
        _ when modelId == mainModelId => "v4",
        "irodori-tts-v5" => "v5",
        "irodori-tts-v5-mf" => "v5 高速",
        _ when modelId.StartsWith("irodori-tts-", StringComparison.Ordinal) => modelId["irodori-tts-".Length..],
        _ => modelId,
    };

    /// <summary>
    /// Speakers for <paramref name="voices"/>: every voice with a reference (the no-reference voice "none" speaks
    /// with a new voice each time, which does not fit a character list), with one style per model in
    /// <paramref name="modelIds"/> (the first is the main model).
    /// </summary>
    public static List<VoicevoxSpeaker> Build(IEnumerable<VoiceSpec> voices, IReadOnlyList<string> modelIds)
    {
        var used = new HashSet<int>();
        var speakers = new List<VoicevoxSpeaker>();
        foreach (var voice in voices.Where(v => !v.NoRef).OrderBy(v => v.Id, StringComparer.Ordinal))
        {
            var styles = new List<VoicevoxStyle>();
            foreach (var model in modelIds)
            {
                int id = StableId(voice.Id + "\0" + model);
                while (!used.Add(id)) id = (id + 1) & 0x3FFFFFFF;
                styles.Add(new VoicevoxStyle(id, StyleName(model, modelIds[0]), voice, model));
            }
            speakers.Add(new VoicevoxSpeaker(SpeakerUuid(voice.Id), voice.Id, voice, styles));
        }
        return speakers;
    }

    /// <summary>A positive 30-bit id from FNV-1a (small enough for every VOICEVOX client).</summary>
    public static int StableId(string key)
    {
        uint hash = 2166136261;
        foreach (byte b in Encoding.UTF8.GetBytes(key))
        {
            hash ^= b;
            hash *= 16777619;
        }
        return (int)(hash & 0x3FFFFFFF);
    }

    /// <summary>A name-based UUID (version 5 layout) for a voice id.</summary>
    public static string SpeakerUuid(string voiceId)
    {
        var hash = SHA1.HashData(Encoding.UTF8.GetBytes("irodori-tts-csharp/voicevox/speaker/" + voiceId));
        hash[6] = (byte)((hash[6] & 0x0F) | 0x50);
        hash[8] = (byte)((hash[8] & 0x3F) | 0x80);
        var hex = Convert.ToHexString(hash, 0, 16).ToLowerInvariant();
        return $"{hex[..8]}-{hex[8..12]}-{hex[12..16]}-{hex[16..20]}-{hex[20..32]}";
    }

    /// <summary>
    /// The seed for a sentence in a style: synthesis is random, and VOICEVOX expects the same query to give the same
    /// audio (it caches it and plays it again), so the seed comes from the text and the style.
    /// </summary>
    public static long StableSeed(string text, int styleId)
    {
        ulong hash = 14695981039346656037;
        foreach (byte b in Encoding.UTF8.GetBytes($"{styleId}\0{text}"))
        {
            hash ^= b;
            hash *= 1099511628211;
        }
        return (long)(hash & 0x7FFFFFFF);
    }
}
