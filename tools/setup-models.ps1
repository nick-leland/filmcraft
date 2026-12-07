<#
.SYNOPSIS
    Sets up the optional local AI audio-separation workers for FilmCraft (custom-tools fork).
    Does NOT commit or bundle model weights — installs Python venvs via `uv` and prints model steps.

.EXAMPLE
    .\tools\setup-models.ps1
    .\tools\setup-models.ps1 -SamAudioModelDir "D:\models\sam-audio"
#>
param(
    [string]$SamAudioModelDir = "",
    [switch]$SkipAudioSeparator,
    [switch]$SkipSpeakerSeparator
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$AudioDir = Join-Path $PSScriptRoot "audio-separator"
$SpeakerDir = Join-Path $PSScriptRoot "speaker-separator"

Write-Host "=== FilmCraft AI Audio Workers Setup ===" -ForegroundColor Cyan

# 1. Check prerequisites
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "Missing `uv`. Install it from https://docs.astral.sh/uv/ (e.g. `winget install astral-sh.uv`) and re-run."
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -or -not (Get-Command ffprobe -ErrorAction SilentlyContinue)) {
    Write-Warning "FFmpeg / FFprobe not found on PATH. Install with: winget install Gyan.FFmpeg"
}

# 2. SAM-Audio (Voices & Game Audio separator)
if (-not $SkipAudioSeparator) {
    Write-Host "`n[1/2] Installing Voices & Game Audio separator (SAM-Audio)..." -ForegroundColor Yellow
    uv sync --directory $AudioDir
    if ($SamAudioModelDir -and (Test-Path $SamAudioModelDir)) {
        $DstModel = Join-Path $AudioDir "model"
        New-Item -ItemType Directory -Force -Path $DstModel | Out-Null
        Copy-Item (Join-Path $SamAudioModelDir "config.json") $DstModel -Force
        Copy-Item (Join-Path $SamAudioModelDir "checkpoint.pt") $DstModel -Force
        Write-Host "Copied local SAM-Audio checkpoint into $DstModel" -ForegroundColor Green
    } elseif (-not (Test-Path (Join-Path $AudioDir "model\checkpoint.pt"))) {
        Write-Host "Note: SAM-Audio weights are gated on Hugging Face." -ForegroundColor DarkYellow
        Write-Host "  Option A (local files): place config.json + checkpoint.pt in:"
        Write-Host "    $AudioDir\model\"
        Write-Host "  Option B (Hugging Face): request access to facebook/sam-audio-base (or -large), then run:"
        Write-Host "    uv run --directory `"$AudioDir`" hf auth login"
    }
}

# 3. Speaker Separator (MossFormer2_SS_16K + pyannote diarization)
if (-not $SkipSpeakerSeparator) {
    Write-Host "`n[2/2] Installing Individual Speaker separator (MossFormer2 + pyannote)..." -ForegroundColor Yellow
    uv sync --directory $SpeakerDir
    Write-Host "Note: MossFormer2_SS_16K (~670 MB) downloads automatically on first run." -ForegroundColor DarkYellow
    Write-Host "  For 3+ speaker auto-diarization (pyannote), accept instant terms on:"
    Write-Host "    https://huggingface.co/pyannote/speech-separation-ami-1.0"
    Write-Host "    https://huggingface.co/pyannote/separation-ami-1.0"
    Write-Host "  Then log in once with a Hugging Face read token:"
    Write-Host "    & `"$SpeakerDir\.venv\Scripts\huggingface-cli.exe`" login"
}

Write-Host "`nSetup complete! Launch FilmCraft with: cargo run --release -p filmcraft" -ForegroundColor Green
