using IrodoriTts.IO;
using IrodoriTts.Text;

namespace IrodoriTts.Tests;

/// <summary>
/// The kanalizer port against kanalizer 0.1.1 (VOICEVOX ENGINE's), whose outputs these are. Runs when the model is in
/// the Hugging Face cache (<see cref="Kanalizer.Repo"/> at <see cref="Kanalizer.Revision"/>; the server fetches it in
/// VOICEVOX mode).
/// </summary>
public class KanalizerTests
{
    private static readonly Lazy<Kanalizer?> Model = new(() =>
    {
        string path = Path.Combine(HuggingFaceHub.CacheRoot, Kanalizer.Repo.Replace('/', Path.DirectorySeparatorChar), Kanalizer.Revision,
            Kanalizer.FileName.Replace('/', Path.DirectorySeparatorChar));
        return File.Exists(path) ? new Kanalizer(path) : null;
    });

    private static Kanalizer Need()
    {
        Assert.SkipWhen(Model.Value is null, "The kanalizer model is not in the Hugging Face cache.");
        return Model.Value!;
    }

    [Theory]
    [InlineData("google", "グーグル")]
    [InlineData("slack", "スラック")]
    [InlineData("phone", "フォーン")]
    [InlineData("camera", "カメラ")]
    [InlineData("good", "グッド")]
    [InlineData("project", "プロジェクト")]
    [InlineData("deadline", "デッドライン")]
    [InlineData("friday", "フリデイ")]
    [InlineData("machine", "マシン")]
    [InlineData("learning", "ラーニング")]
    [InlineData("model", "モデル")]
    [InlineData("training", "トレイニング")]
    [InlineData("thank", "サンク")]
    [InlineData("you", "ユー")]
    [InlineData("very", "ヴェリー")]
    [InlineData("much", "マッチ")]
    [InlineData("for", "フォー")]
    [InlineData("your", "ユア")]
    [InlineData("help", "ヘルプ")]
    [InlineData("meeting", "ミーティング")]
    [InlineData("zoom", "ズーム")]
    [InlineData("voice", "ボイス")]
    [InlineData("vox", "ヴォックス")]
    [InlineData("hello", "ヘロ")]
    [InlineData("world", "ワールド")]
    [InlineData("irodori", "イロドリ")]
    [InlineData("strawberry", "ストローベリー")]
    [InlineData("xylophone", "ザイロフォン")]
    [InlineData("internationalization", "インターナショナリゼイション")]
    [InlineData("supercalifragilistic", "スーパーカリフラジリスティック")]
    [InlineData("queue", "クイー")]
    [InlineData("rhythm", "リズム")]
    public void Convert_MatchesKanalizer(string word, string expected) => Assert.Equal(expected, Need().Convert(word));

    [Theory]
    [InlineData("今日はGoogleで検索", "今日はグーグルで検索")]
    [InlineData("新しいiPhone", "新しいアイフォーン")]             // one letter, then a word (cut at capitals)
    [InlineData("NHKのニュース", "エヌエイチケーのニュース")]       // all capitals: letter by letter
    [InlineData("Thank you very much.", "サンクユーヴェリーマッチ.")] // the spaces between English words go
    [InlineData("ＺＯＯＭとzoom", "ズィーオーオーエムとズーム")]  // full width too
    [InlineData("日本語だけ", "日本語だけ")]
    public void Apply_ReadsTheEnglishOfASentence(string text, string expected) =>
        Assert.Equal(expected, KatakanaEnglish.Apply(text, Need()));
}
