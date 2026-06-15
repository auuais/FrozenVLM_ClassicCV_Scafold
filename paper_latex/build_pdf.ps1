param(
    [switch]$ForceDownload,
    [switch]$OpenPdf
)

$ErrorActionPreference = "Stop"

$paperDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$toolsDir = Join-Path $paperDir ".tools"
$tectonicVersion = "0.16.9"
$archiveName = "tectonic-$tectonicVersion-x86_64-pc-windows-msvc.zip"
$downloadUrl = "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.16.9/$archiveName"
$archivePath = Join-Path $toolsDir $archiveName
$installDir = Join-Path $toolsDir "tectonic-$tectonicVersion"
$tectonicExe = Join-Path $installDir "tectonic.exe"
$cacheDir = Join-Path $paperDir ".tectonic-cache"

if ($ForceDownload -and (Test-Path $installDir)) {
    Remove-Item -LiteralPath $installDir -Recurse -Force
}

if (!(Test-Path $tectonicExe)) {
    New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
    Invoke-WebRequest -Uri $downloadUrl -OutFile $archivePath
    Expand-Archive -LiteralPath $archivePath -DestinationPath $installDir -Force
}

if (!(Test-Path $tectonicExe)) {
    throw "Tectonic executable not found after extraction: $tectonicExe"
}

New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null
$env:TECTONIC_CACHE_DIR = $cacheDir

Push-Location $paperDir
try {
    & $tectonicExe "--keep-logs" "--keep-intermediates" "main.tex"
    if ($LASTEXITCODE -ne 0) {
        throw "Tectonic failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

$pdfPath = Join-Path $paperDir "main.pdf"
if (!(Test-Path $pdfPath)) {
    throw "Expected output PDF was not created: $pdfPath"
}

Write-Host "Built PDF: $pdfPath"
Write-Host "Tectonic: $tectonicExe"
Write-Host "Cache: $cacheDir"

if ($OpenPdf) {
    Start-Process $pdfPath
}
