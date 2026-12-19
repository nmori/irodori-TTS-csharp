using IrodoriTts.Audio;
using IrodoriTts.IO;
using IrodoriTts.Onnx;

namespace IrodoriTts.Tests;

/// <summary>
/// The phoneme recognizer on speech of the bundled voices. Runs when the model is in the Hugging Face cache
/// (<see cref="PhonemeCtc.Repo"/> at <see cref="PhonemeCtc.Revision"/>; the server fetches it with mora editing on).
/// </summary>
public class PhonemeCtcTests
{
    private static string CachePath(string file) =>
        Path.Combine(HuggingFaceHub.CacheRoot, PhonemeCtc.Repo.Replace('/', Path.DirectorySeparatorChar), PhonemeCtc.Revision, file);

    private static readonly Lazy<PhonemeCtc?> Model = new(() =>
        File.Exists(CachePath(PhonemeCtc.ModelFile)) && File.Exists(CachePath(PhonemeCtc.VocabFile))
            ? new PhonemeCtc(CachePath(PhonemeCtc.ModelFile), CachePath(PhonemeCtc.VocabFile)) : null);

    private static PhonemeCtc Need()
    {
        Assert.SkipWhen(Model.Value is null, "The phoneme recognizer is not in the Hugging Face cache.");
        return Model.Value!;
    }

    private static AudioData Voice()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string wav = Path.Combine(dir.FullName, "src", "IrodoriTts.Server", "voices", "女声1.wav");
            if (File.Exists(wav)) return WavFile.Read(File.OpenRead(wav));
        }
        throw new FileNotFoundException("src/IrodoriTts.Server/voices/女声1.wav");
    }

    private static List<string> Vowels(PhonemeLattice lattice, double from, double to)
    {
        var heard = new List<string>();
        int previous = 0;
        for (int f = 0; f < lattice.Frames; f++)
        {
            int best = 0;
            for (int c = 1; c < lattice.Classes; c++) if (lattice[f, c] > lattice[f, best]) best = c;
            double t = lattice.TimeOf(f);
            if (best != 0 && best != previous && t >= from && t < to && lattice.Tokens[best] is "a" or "i" or "u" or "e" or "o" or "N") heard.Add(lattice.Tokens[best]);
            previous = best;
        }
        return heard;
    }

    [Fact]
    public void ReadsBothSidesOfALongSilence()
    {
        var model = Need();
        var voice = Voice();
        var speech = voice.Samples[0];
        double seconds = speech.Length / (double)voice.SampleRate;
        // The same speech twice with 0.8 s of digital silence between, as the model leaves between sentences: read
        // at once, the first is missed.
        var twice = speech.Concat(new float[(int)(0.8 * voice.SampleRate)]).Concat(speech).ToArray();
        var lattice = model.Recognize(twice, voice.SampleRate);
        Assert.InRange(lattice.Frames * lattice.FrameSeconds, twice.Length / (double)voice.SampleRate - 0.05, twice.Length / (double)voice.SampleRate + 0.05);
        var first = Vowels(lattice, 0, seconds + 0.4);
        var second = Vowels(lattice, seconds + 0.4, 2 * seconds + 0.8);
        Assert.True(second.Count >= 5, $"{second.Count} vowels heard");
        Assert.InRange(first.Count, second.Count * 0.85, second.Count * 1.15);
    }
}
