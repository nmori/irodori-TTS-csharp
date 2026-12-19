namespace IrodoriTts.Audio;

/// <summary>
/// A phoneme recognizer's output for some speech: log-probabilities of each token for each frame (CTC; token 0 is the
/// blank).
/// </summary>
/// <param name="LogProbs">Frame-major: frame f's log-probabilities are [f × Tokens.Count, (f + 1) × Tokens.Count).</param>
/// <param name="Tokens">The token of each class (index 0: the CTC blank).</param>
/// <param name="FrameSeconds">Time between frames.</param>
/// <param name="OffsetSeconds">The time of frame 0's centre in the speech (negative when the speech was padded).</param>
public sealed record PhonemeLattice(float[] LogProbs, IReadOnlyList<string> Tokens, double FrameSeconds, double OffsetSeconds)
{
    public int Classes => Tokens.Count;
    public int Frames => Classes == 0 ? 0 : LogProbs.Length / Classes;

    /// <summary>Log-probability of class <paramref name="token"/> at frame <paramref name="frame"/>.</summary>
    public float this[int frame, int token] => LogProbs[frame * Classes + token];

    /// <summary>The time (seconds into the speech) of the centre of <paramref name="frame"/>.</summary>
    public double TimeOf(double frame) => OffsetSeconds + frame * FrameSeconds;

    /// <summary>The class of <paramref name="token"/>, or -1.</summary>
    public int IndexOf(string token)
    {
        for (int i = 0; i < Tokens.Count; i++) if (Tokens[i] == token) return i;
        return -1;
    }
}

/// <summary>Recognizes the phonemes of speech (see <see cref="PhonemeLattice"/>).</summary>
public interface IPhonemeRecognizer
{
    /// <summary>The phonemes of <paramref name="mono"/> (any rate; resampled as the model needs).</summary>
    PhonemeLattice Recognize(float[] mono, int sampleRate);
}
