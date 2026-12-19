using System.Text.Json.Nodes;

namespace IrodoriTts.Server.Voicevox;

/// <summary>
/// The engine manifest of the VOICEVOX package (for-voicevox/engine_manifest.json and its assets, embedded in the
/// server), turned into the response of GET /engine_manifest.
/// </summary>
internal static class VoicevoxManifest
{
    private static Stream Resource(string name) =>
        typeof(VoicevoxManifest).Assembly.GetManifestResourceStream("voicevox/" + name)
            ?? throw new InvalidOperationException($"voicevox/{name} is not embedded.");

    private static string ResourceText(string name)
    {
        using var reader = new StreamReader(Resource(name));
        return reader.ReadToEnd();
    }

    private static byte[] ResourceBytes(string name)
    {
        using var s = Resource(name);
        using var m = new MemoryStream();
        s.CopyTo(m);
        return m.ToArray();
    }

    /// <summary>engine_manifest.json as packaged (name, uuid, port, supported_features with type / value / name).</summary>
    public static JsonObject Packaged() => JsonNode.Parse(ResourceText("engine_manifest.json"))!.AsObject();

    /// <summary>The engine's icon (PNG).</summary>
    public static byte[] Icon() => ResourceBytes("icon.png");

    /// <summary>
    /// GET /engine_manifest: the packaged manifest with its files read in and the features as booleans. With
    /// <paramref name="settingsUrl"/>, the engine's URL is the settings page, and the terms start with a link to it
    /// (the editor has no menu item for an engine's settings; it opens both links in the browser). With
    /// <paramref name="moraEditing"/>, the morae's pitch and lengths can be adjusted; with <paramref name="song"/>, the
    /// engine sings (the editor asks /singers then).
    /// </summary>
    public static JsonObject Build(string licenseDir, string? settingsUrl = null, bool moraEditing = false, bool song = false)
    {
        var m = Packaged();
        var features = new JsonObject();
        foreach (var (key, value) in m["supported_features"]!.AsObject())
        {
            features[key] = value?["value"]?.GetValue<bool>() ?? false;
        }
        if (moraEditing)
        {
            features["adjust_mora_pitch"] = true;
            features["adjust_phoneme_length"] = true;
        }
        if (song) features["sing"] = true;
        return new JsonObject
        {
            ["manifest_version"] = m["manifest_version"]!.DeepClone(),
            ["name"] = m["name"]!.DeepClone(),
            ["brand_name"] = m["brand_name"]!.DeepClone(),
            ["uuid"] = m["uuid"]!.DeepClone(),
            ["url"] = settingsUrl ?? m["url"]!.GetValue<string>(),
            ["icon"] = Convert.ToBase64String(Icon()),
            ["default_sampling_rate"] = m["default_sampling_rate"]!.DeepClone(),
            ["frame_rate"] = m["frame_rate"]!.DeepClone(),
            ["terms_of_service"] = settingsUrl is null ? ResourceText("terms_of_service.md") : SettingsLink(settingsUrl) + ResourceText("terms_of_service.md"),
            ["update_infos"] = JsonNode.Parse(ResourceText("update_infos.json")),
            ["dependency_licenses"] = DependencyLicenses(licenseDir),
            ["supported_vvlib_manifest_version"] = VoicevoxLibraries.SupportedManifestVersion,
            ["supported_features"] = features,
        };
    }

    private static string SettingsLink(string settingsUrl) => $"""
        > **[エンジンの設定を開く]({settingsUrl})**（ブラウザーで開きます）
        > 音の品質、GPU の種類、計算の精度、CPU モードで使うモデルを変えられます。

        """;

    /// <summary>
    /// The licenses shipped in the package's license folder (the same texts as the server's distribution): the
    /// overview (README.txt) first, then one entry per file, named after it ("Concentus_BSD-3-Clause.txt" →
    /// name "Concentus", license "BSD-3-Clause").
    /// </summary>
    public static JsonArray DependencyLicenses(string licenseDir)
    {
        var list = new JsonArray();
        if (!Directory.Exists(licenseDir)) return list;
        var files = Directory.GetFiles(licenseDir, "*.txt").OrderBy(f => Path.GetFileName(f), StringComparer.OrdinalIgnoreCase).ToList();
        var readme = files.FirstOrDefault(f => Path.GetFileName(f).Equals("README.txt", StringComparison.OrdinalIgnoreCase));
        if (readme is not null)
        {
            files.Remove(readme);
            files.Insert(0, readme);
        }
        foreach (var file in files)
        {
            string stem = Path.GetFileNameWithoutExtension(file);
            string name = stem, license = "";
            if (readme == file)
            {
                name = "同梱物とライセンスの一覧";
            }
            else if (stem.IndexOf('_') is int i and > 0)
            {
                name = stem[..i];
                license = stem[(i + 1)..];
            }
            list.Add(new JsonObject
            {
                ["name"] = name,
                ["version"] = null,
                ["license"] = license.Length > 0 ? license : null,
                ["text"] = File.ReadAllText(file),
            });
        }
        return list;
    }
}
