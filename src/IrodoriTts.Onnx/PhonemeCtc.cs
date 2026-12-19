using System.Security.Cryptography;
using System.Text.Json;
using IrodoriTts.Audio;
using Microsoft.ML.OnnxRuntime;

namespace IrodoriTts.Onnx;

/// <summary>
/// Japanese phoneme recognition: japanese-hubert-base-phoneme-ctc-v4 (prj-beatrice, Apache-2.0; a fine-tuning of
/// rinna/japanese-hubert-base) as exported to ONNX with int8 MatMul weights (mikasa0231/japanese-hubert-base-phoneme-
/// ctc-v4-onnx). 16 kHz speech in, CTC log-probabilities of pyopenjtalk's phonemes out, every 20 ms.
/// </summary>
public sealed class PhonemeCtc : IPhonemeRecognizer, IDisposable
{
    /// <summary>The model on Hugging Face, at a fixed commit.</summary>
    public const string Repo = "mikasa0231/japanese-hubert-base-phoneme-ctc-v4-onnx";
    public const string Revision = "1d6391f253afc3cb43c1acf527f3018bd8d01419";
    public const string ModelFile = "phoneme_ctc.onnx";
    public const string VocabFile = "vocab.json";
    public const string ModelSha256 = "bd1e2e2459528f1c33be0e8fef98754334dbbad9c4403322667e2feca3b8c177";

    public const int SampleRate = 16000;

    /// <summary>Samples per frame (the feature encoder's stride) and its receptive field.</summary>
    private const int Hop = 320, Field = 400;

    /// <summary>
    /// Silence put before and after the speech: without it the model takes the first second or so of speech that
    /// starts at once for silence and misses its phonemes.
    /// </summary>
    public const double PadSeconds = 0.5;

    /// <summary>Frames read at once (self-attention grows with the square), and the context kept around them.</summary>
    private const int CoreFrames = 750, ContextFrames = 100;

    private readonly InferenceSession _session;
    private readonly string _input;
    private readonly string[] _tokens;

    public IReadOnlyList<string> Tokens => _tokens;

    public PhonemeCtc(string modelPath, string vocabPath, int? threads = null)
    {
        var vocab = JsonSerializer.Deserialize<Dictionary<string, int>>(File.ReadAllText(vocabPath))
            ?? throw new InvalidDataException($"{vocabPath}: not a vocabulary.");
        _tokens = new string[vocab.Values.Max() + 1];
        foreach (var (token, id) in vocab) _tokens[id] = token;
        if (_tokens[0] != "PAD") throw new InvalidDataException($"{vocabPath}: class 0 is not the CTC blank (PAD).");
        var so = OrtHelpers.CreateOptions(OnnxDevice.Cpu, "high-performance", threads ?? Math.Clamp(Environment.ProcessorCount / 2, 1, 4));
        _session = new InferenceSession(modelPath, so);
        _input = _session.InputMetadata.Keys.First();
        int classes = (int)_session.OutputMetadata.Values.First().Dimensions[^1];
        if (classes > 0 && classes != _tokens.Length) throw new InvalidDataException($"{vocabPath}: {_tokens.Length} tokens, the model has {classes} classes.");
    }

    /// <summary>Fetch the model (once; checked against <see cref="ModelSha256"/>) and load it.</summary>
    public static async Task<PhonemeCtc> LoadAsync(CancellationToken cancellationToken = default)
    {
        string model = await IrodoriTts.IO.HuggingFaceHub.DownloadAsync(Repo, ModelFile, Revision, cancellationToken: cancellationToken);
        string vocab = await IrodoriTts.IO.HuggingFaceHub.DownloadAsync(Repo, VocabFile, Revision, cancellationToken: cancellationToken);
        await using (var stream = File.OpenRead(model))
        {
            string hash = Convert.ToHexStringLower(await SHA256.HashDataAsync(stream, cancellationToken));
            if (hash != ModelSha256)
            {
                stream.Close();
                File.Delete(model);
                throw new InvalidDataException($"{ModelFile}: unexpected SHA-256 {hash} (deleted; it is fetched again next time).");
            }
        }
        return new PhonemeCtc(model, vocab);
    }

    /// <summary>
    /// Silence at least this long splits the speech into pieces read one at a time: with a long silence inside
    /// (between sentences, which the model makes digitally silent) the model misses all the phonemes before it.
    /// </summary>
    public const double SplitSilenceSeconds = 0.3;

    public PhonemeLattice Recognize(float[] mono, int sampleRate)
    {
        var x = sampleRate == SampleRate ? mono : AudioDsp.Resample(mono, sampleRate, SampleRate);
        int classes = _tokens.Length;
        int total = (x.Length + Hop - 1) / Hop;
        var logProbs = new float[total * classes];
        // Frame f of the result is centred on sample f × Hop + Field / 2 of the speech, as the model's own frames are.
        var cuts = Cuts(x);
        for (int i = 0; i + 1 < cuts.Count; i++)
        {
            int first = cuts[i] / Hop, last = cuts[i + 1] == x.Length ? total : cuts[i + 1] / Hop;
            var piece = Piece(x.AsSpan(cuts[i], cuts[i + 1] - cuts[i]));
            int frames = Math.Min(last - first, piece.Length / classes);
            piece.AsSpan(0, frames * classes).CopyTo(logProbs.AsSpan(first * classes));
            // Frames past the piece's end (it is shorter than its share): silence.
            for (int f = first + frames; f < last; f++) logProbs[f * classes] = 0;
            for (int f = first + frames; f < last; f++)
                for (int c = 1; c < classes; c++) logProbs[f * classes + c] = -30;
        }
        return new PhonemeLattice(logProbs, _tokens, Hop / (double)SampleRate, Field / 2.0 / SampleRate);
    }

    /// <summary>Where to split <paramref name="x"/>: 0, the middle of each long silence (a multiple of the hop), its length.</summary>
    private static List<int> Cuts(float[] x)
    {
        const int frame = SampleRate / 100;
        int frames = x.Length / frame;
        var level = new double[frames];
        double peak = 0;
        for (int f = 0; f < frames; f++)
        {
            double sum = 0;
            for (int i = f * frame; i < (f + 1) * frame; i++) sum += (double)x[i] * x[i];
            level[f] = Math.Sqrt(sum / frame);
            peak = Math.Max(peak, level[f]);
        }
        var cuts = new List<int> { 0 };
        int minFrames = (int)Math.Round(SplitSilenceSeconds * 100);
        for (int f = 0; f < frames;)
        {
            if (level[f] >= peak * 0.01 || peak == 0) { f++; continue; }
            int end = f;
            while (end < frames && level[end] < peak * 0.01) end++;
            if (f > 0 && end < frames && end - f >= minFrames)
            {
                int cut = (f + end) / 2 * frame / Hop * Hop;
                if (cut > cuts[^1]) cuts.Add(cut);
            }
            f = end;
        }
        cuts.Add(x.Length);
        return cuts;
    }

    /// <summary>The log-probabilities of a piece of speech, padded with silence, from its first frame on.</summary>
    private float[] Piece(ReadOnlySpan<float> speech)
    {
        int pad = (int)(PadSeconds * SampleRate);   // a whole number of frames
        var x = new float[speech.Length + 2 * pad];
        speech.CopyTo(x.AsSpan(pad));
        int classes = _tokens.Length;
        int total = x.Length < Field ? 0 : (x.Length - Field) / Hop + 1;
        var logProbs = new float[total * classes];
        for (int core = 0; core < total; core += CoreFrames)
        {
            int coreEnd = Math.Min(total, core + CoreFrames);
            int first = Math.Max(0, core - ContextFrames), last = Math.Min(total, coreEnd + ContextFrames);
            int start = first * Hop, length = Math.Min(x.Length - start, (last - first - 1) * Hop + Field);
            var window = x.AsSpan(start, length).ToArray();
            using var input = OrtValue.CreateTensorValueFromMemory(window, [1, window.Length]);
            using var runOptions = new RunOptions();
            using var results = _session.Run(runOptions, [_input], [input], [_session.OutputMetadata.Keys.First()]);
            var output = results[0].GetTensorDataAsSpan<float>();
            int frames = output.Length / classes;
            for (int j = 0; j < frames; j++)
            {
                int g = first + j;
                if (g < core || g >= coreEnd) continue;
                output.Slice(j * classes, classes).CopyTo(logProbs.AsSpan(g * classes, classes));
            }
        }
        int skip = pad / Hop;
        return skip * classes >= logProbs.Length ? [] : logProbs[(skip * classes)..];
    }

    public void Dispose() => _session.Dispose();
}
