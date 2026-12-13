<#
.SYNOPSIS
    Irodori-TTS の VOICEVOX 互換エンジンを VVPP ファイルにまとめる。

.DESCRIPTION
    1. irodori-tts-server を win-x64 の自己完結型（LibTorch は CPU 版。NVIDIA の PC では初回に CUDA 版を取得）で発行する
    2. engine_manifest.json（版はリポジトリの Directory.Build.props から）と engine_manifest_assets を入れる
    3. license\ のライセンス本文から dependency_licenses.json を作る
    4. ZIP にまとめて拡張子を .vvpp にする

    出力: out\voicevox\Irodori-TTS-<版>.vvpp（作業フォルダ out\voicevox\engine）

.EXAMPLE
    pwsh for-voicevox\build-vvpp.ps1
#>
[CmdletBinding()]
param(
    # 出力先フォルダ（既定: <リポジトリ>\out\voicevox）
    [string]$OutDir,
    # dotnet publish を省き、作業フォルダにある発行物をそのまま使う
    [switch]$SkipPublish
)

$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$repo = Split-Path $here -Parent
if (-not $OutDir) { $OutDir = Join-Path $repo 'out\voicevox' }
$engineDir = Join-Path $OutDir 'engine'

# 版: Directory.Build.props の <Version>
[xml]$props = Get-Content (Join-Path $repo 'Directory.Build.props') -Raw
$version = ($props.Project.PropertyGroup | ForEach-Object { $_.Version } | Where-Object { $_ } | Select-Object -First 1)
if (-not $version) { throw 'Directory.Build.props に <Version> がありません。' }
Write-Host "Irodori-TTS VOICEVOX engine $version"

if (-not $SkipPublish) {
    if (Test-Path $engineDir) { Remove-Item $engineDir -Recurse -Force }
    dotnet publish (Join-Path $repo 'src\IrodoriTts.Server') -c Release -r win-x64 --self-contained true `
        -p:TorchBackend=cpu -o $engineDir
    if ($LASTEXITCODE -ne 0) { throw "dotnet publish が失敗しました（終了コード $LASTEXITCODE）。" }
}
if (-not (Test-Path (Join-Path $engineDir 'irodori-tts-server.exe'))) { throw "$engineDir に irodori-tts-server.exe がありません。" }

# マニフェスト（版を合わせる）と付属ファイル
$manifest = Get-Content (Join-Path $here 'engine_manifest.json') -Raw -Encoding utf8 | ConvertFrom-Json
$manifest.version = $version
$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText((Join-Path $engineDir 'engine_manifest.json'), ($manifest | ConvertTo-Json -Depth 10), $utf8)
$assets = Join-Path $engineDir 'engine_manifest_assets'
New-Item -ItemType Directory -Force $assets | Out-Null
Copy-Item (Join-Path $here 'engine_manifest_assets\*') $assets -Force

# dependency_licenses.json: license\README.txt（一覧）と、各ライセンス本文（「名前_ライセンス.txt」）
$licenseDir = Join-Path $engineDir 'license'
$files = @(Get-ChildItem $licenseDir -Filter *.txt | Sort-Object Name)
$readme = $files | Where-Object Name -eq 'README.txt'
$ordered = @($readme) + @($files | Where-Object Name -ne 'README.txt') | Where-Object { $_ }
$licenses = foreach ($f in $ordered) {
    $stem = [IO.Path]::GetFileNameWithoutExtension($f.Name)
    $name = $stem; $license = $null
    if ($f.Name -eq 'README.txt') { $name = '同梱物とライセンスの一覧' }
    elseif ($stem.IndexOf('_') -gt 0) { $i = $stem.IndexOf('_'); $name = $stem.Substring(0, $i); $license = $stem.Substring($i + 1) }
    [ordered]@{ name = $name; version = $null; license = $license; text = [IO.File]::ReadAllText($f.FullName) }
}
[IO.File]::WriteAllText((Join-Path $assets 'dependency_licenses.json'), (ConvertTo-Json @($licenses) -Depth 5), $utf8)

# VOICEVOX 用のキャラクター作成と説明（サーバー単体用のものを置き換える）
Copy-Item (Join-Path $here 'package\キャラクター作成.cmd') $engineDir -Force
Copy-Item (Join-Path $here 'package\README.txt') $engineDir -Force

# ZIP → .vvpp（フォルダの中身をそのまま最上位に置く）
$vvpp = Join-Path $OutDir "Irodori-TTS-$version.vvpp"
if (Test-Path $vvpp) { Remove-Item $vvpp -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::CreateFromDirectory($engineDir, $vvpp, [IO.Compression.CompressionLevel]::Optimal, $false)
$size = (Get-Item $vvpp).Length / 1MB
Write-Host ("作成しました: {0}（{1:N0} MB）" -f $vvpp, $size)
