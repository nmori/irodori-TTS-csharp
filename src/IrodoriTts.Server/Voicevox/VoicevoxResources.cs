using System.Collections.Concurrent;
using System.Security.Cryptography;

namespace IrodoriTts.Server.Voicevox;

/// <summary>
/// The files /speaker_info hands out as URLs (resource_format=url): pictures and voice samples, served by
/// GET /_resources/&lt;sha256 of the file&gt; as VOICEVOX ENGINE does. A file is registered when /speaker_info names it,
/// so only files the server already shows can be fetched.
/// </summary>
internal sealed class VoicevoxResources
{
    /// <summary>Files kept at most (a picture and a sample per voice); past it the oldest registrations go.</summary>
    public const int MaxEntries = 512;

    private readonly ConcurrentDictionary<string, (byte[] Bytes, string ContentType)> _files = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentQueue<string> _order = new();

    /// <summary>Register the voice's picture; its hash.</summary>
    public string AddPicture(string voicesDir, VoiceSpec voice) => Add(VoicevoxApi.Picture(voicesDir, voice), "image/png");

    /// <summary>Register the voice's samples; their hashes.</summary>
    public IEnumerable<string> AddSamples(VoiceSpec voice) =>
        VoicevoxApi.VoiceSample(voice) is { } wav ? [Add(wav, "audio/wav")] : [];

    public (byte[] Bytes, string ContentType)? Get(string hash) => _files.TryGetValue(hash, out var f) ? f : null;

    /// <summary>Register a file; its hash.</summary>
    public string Add(byte[] bytes, string contentType)
    {
        string hash = Convert.ToHexStringLower(SHA256.HashData(bytes));
        if (_files.TryAdd(hash, (bytes, contentType)))
        {
            _order.Enqueue(hash);
            while (_files.Count > MaxEntries && _order.TryDequeue(out var oldest)) _files.TryRemove(oldest, out _);
        }
        return hash;
    }
}
