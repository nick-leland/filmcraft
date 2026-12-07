# Gameplay Audio Separator

Batch-separates **voice chat / people talking** from **game audio** in a folder of recorded clips
using Meta's [SAM-Audio](https://github.com/facebookresearch/sam-audio), and writes one
Premiere Pro-ready `.mov` per clip:

```text
clip.mov
├── Video:   original gameplay (stream-copied, not re-encoded)
├── Audio 1: Voices  (stereo, 48 kHz, 24-bit PCM)
└── Audio 2: Game    (stereo, 48 kHz, 24-bit PCM)
```

The input folder structure and file names are mirrored in the output folder. Originals are never modified.

---

## Requirements

| | |
|---|---|
| OS | Windows 10/11 (native, no WSL needed). Linux also works. |
| GPU | NVIDIA, CUDA 12.8 capable driver. Built and tested on an RTX 5090 (32 GB). |
| VRAM | Measured on RTX 5090: 7.7 GiB for the loaded model, **16 GiB peak** with 20 s stereo chunks (12 GiB at 10 s, 24 GiB at 40 s). Lower `--chunk-seconds` on smaller GPUs; the tool also backs off automatically on OOM. |
| Speed | Measured ~**5x real-time** on an RTX 5090 (stereo, fp32): 1 hour of footage ≈ 12 minutes, plus ~40 s one-time model load. |
| Python | 3.11 or 3.12 (uv installs it for you) |
| Tools | [uv](https://docs.astral.sh/uv/), FFmpeg + FFprobe on `PATH` (`winget install Gyan.FFmpeg`), git |

## Installation

```powershell
cd gameplay-audio-separator
uv sync
```

This installs PyTorch 2.10 built for CUDA 12.8 (required for RTX 50-series / Blackwell) and SAM-Audio
from GitHub. Expect a few GB of downloads.

Version pins, and why they exist:

* `torch==2.10.0` and `xformers==0.0.34`: SAM-Audio's `perception_models` dependency imports xformers.
  Newer xformers (0.0.35+) needs `mslk`, which has no Windows build. 0.0.34 is the newest Windows wheel, and it requires torch 2.10.
* SAM-Audio's own `from_pretrained` is incompatible with `huggingface_hub` 1.x (required by
  transformers 5), so the checkpoint is loaded by this project directly (same steps).
* `torchcodec==0.10.*`: matched to torch 2.10. On Windows torchcodec also needs *shared* FFmpeg DLLs.
  This project never decodes through torchcodec (FFmpeg CLI does all decoding), so if those DLLs are
  missing a harmless stub is used (`src/_compat.py`).

Check the GPU is visible:

```powershell
uv run python -c "import torch; print(torch.cuda.get_device_name(0))"
```

## Getting the model

**Option A: local folder (what this setup uses).** Put the checkpoint files (`config.json` and
`checkpoint.pt`, as downloaded from the Hugging Face repo) in a folder named `model` either inside this
project or next to it (`../model`). It is picked up automatically. Or pass `--model C:\path	oolder`.
No Hugging Face login is needed for this, except for the public `t5-base` text encoder, which is downloaded
on first run.

Only the separation model itself is loaded. SAM-Audio's optional re-ranking models (CLAP,
`sam-audio-judge`, ImageBind) and its span predictor are built only when `--reranking-candidates > 1` /
`--predict-spans` are used. They are separate downloads (some gated) and would otherwise just occupy VRAM.

**Option B: download from Hugging Face.** SAM-Audio checkpoints are **gated**.

1. Sign in at huggingface.co and request access on the model page you'll use:
   [facebook/sam-audio-base](https://huggingface.co/facebook/sam-audio-base) (default) and/or
   [facebook/sam-audio-large](https://huggingface.co/facebook/sam-audio-large).
2. Wait for the approval email.
3. Create a **read** token at <https://huggingface.co/settings/tokens>.
4. Log in: `uv run hf auth login` (or set the `HF_TOKEN` environment variable).

The first run downloads the checkpoint plus its helper models (T5 text encoder, Perception Encoder) into
the Hugging Face cache. If access is missing the tool stops with instructions. It **never** silently
falls back to a different model.

## Usage

**Always start with one clip.** Run that, check it in Premiere (see below), then run the whole library.

```powershell
# 1. see what would happen (no model loaded, nothing written)
uv run python main.py --input "D:\clips" --output "D:\processed" --dry-run

# 2. process a single clip and check it in Premiere
uv run python main.py --input "D:\clips" --output "D:\processed" --limit 1

# 3. process everything (already-finished clips are skipped)
uv run python main.py --input "D:\clips" --output "D:\processed"
```

Interrupt any time with Ctrl+C. Rerunning the same command resumes. Finished clips are skipped, and an
unfinished clip is restarted from scratch (partial files are never left in place).

### Options

| Option | Default | Meaning |
|---|---|---|
| `--input`, `--output` | required | Folders. The output may not be the input. An output nested inside the input is excluded from scanning. |
| `--model` | `./model` or `../model` if present, else `facebook/sam-audio-base` | A local checkpoint folder or a HF repo id (`facebook/sam-audio-large`, `-small`, `-tv` variants) |
| `--prompt` | `people talking` | What to isolate into the *Voices* track. Short, lowercase noun/verb phrases work best. |
| `--chunk-seconds` | `20` | Inference window. Smaller uses less VRAM. |
| `--overlap-seconds` | `1` | Crossfaded overlap between windows (at most half a chunk) |
| `--device` | `cuda` | e.g. `cuda:1` |
| `--overwrite` | off | Reprocess clips that already have an output |
| `--dry-run` | off | Print the plan (codec copy vs re-encode, audio offsets) and exit |
| `--keep-stems` | off | Keep `voices.wav`, `game.wav`, `source_aligned.wav` in `<clip>_stems/` |
| `--limit N` | all | Process at most N clips (those not yet done) |
| `--precision` | `fp32` | `bf16` runs the diffusion transformer in bfloat16 (codec stays fp32). Measured: same quality and **no** speedup on an RTX 5090, so fp32 is the default. |
| `--game-track` | `residual` | Where the *Game* track comes from. `residual` = SAM-Audio's residual output. `subtract` = original mix minus *Voices*. See "Separation quality" below. |
| `--stereo-mode` | `dual` | `dual` separates L and R (keeps stereo, about 2x compute). `mono` separates the downmix (faster, mono stems). |
| `--predict-spans`, `--reranking-candidates N` | off, 1 | SAM-Audio quality options (slower, more VRAM) |
| `--layout` | `streams` | `streams`: two stereo tracks. `quad`: one 4-channel track (see Premiere section). |
| `--audio-codec` | `pcm_s24le` | `pcm_s16le`, `pcm_f32le` |
| `--include-original` | off | Add the untouched source mix as a 3rd stereo track |
| `--audio-stream N` | 0 | Which source audio stream to separate (OBS multi-track recordings) |
| `--video-fallback` | `prores` | Used only if the video codec can't be copied into MOV (e.g. VP9/AV1 WebM): `prores` (ProRes 422 HQ), `h264`, `h264_nvenc`, `hevc_nvenc`, or `none` (fail instead) |
| `--copy-codecs` | `dnxhd,h264,hevc,mjpeg,prores` | Video codecs that are stream-copied |
| `--backend test-split` | | Model-free frequency split for testing the pipeline and Premiere import before HF access. **Not** speech separation. |
| `--no-manifest`, `--manifest PATH` | `<output>/gas_manifest.sqlite` | Batch manifest |

### What happens to each clip

1. **Probe** with FFprobe: streams, codecs, durations, sample rate, channel layout, start times.
2. **Extract** the chosen audio stream with FFmpeg to 48 kHz float WAV (soxr resampler). `aresample=async=1`
   fills timestamp gaps from dropped packets, so the sample count tracks the timestamps and cannot drift.
   Decoder priming (AAC encoder delay, Opus pre-skip) is removed by FFmpeg's decoders.
3. **Align** to the video. The audio/video start offset from the container is applied by padding or
   trimming samples, so sample 0 = first video frame.
4. **Separate** with SAM-Audio in 20 s windows. The model is mono-only, so L and R are processed as a batch of two
   that share the same diffusion noise (consistent stereo image). Windows overlap and are joined with
   raised-cosine crossfades whose weights sum to exactly 1. The total length is preserved to the sample.
   On CUDA OOM only the failing window is retried in smaller pieces. The model stays loaded across
   windows and files.
5. **Package** into a temporary `.partial.mov`: video stream-copied (or the fallback encoder), the Voices and Game
   stereo PCM tracks, a zero-based timeline (no leading edit lists).
6. **Validate**. If any check fails the clip is marked failed and nothing is published.
7. **Finalise** with an atomic rename to `<name>.mov`, then temp files are removed.

### Validation performed on every output

* Readable by FFprobe; video stream(s) present with the same codec when copied.
* Video duration within 2 frames, and **packet/frame count identical** to the source for copied video.
* Exactly the expected audio tracks/channels, 48 kHz, chosen PCM codec.
* Audio and video start at the same time in the container (within 1 ms).
* Each audio track decoded from the MOV equals the separated stem **sample for sample** (within PCM
  quantisation). That proves muxing added no offset, padding or truncation, and that no NaN/Inf got through.
* Stem length equals the aligned source audio length.
* **Sync/drift**: cross-correlation of (Voices + Game) from the MOV against the source audio in several
  windows across the clip. The lag must be ≤ 5 ms everywhere, with ≤ 5 ms spread.
* **Reconstruction** (reported, not enforced): SNR of Voices + Game vs the source, RMS levels, peaks.
  SAM-Audio is generative, so the sum is *not* expected to match the source exactly. Low values mean
  the model added or removed content and deserve a listen. Samples above full scale are reported as
  a clipping warning (24-bit PCM can't store them. Use `--audio-codec pcm_f32le` to keep them).

Everything is stored per clip in the SQLite manifest (`gas_manifest.sqlite`): input/output path,
status, source fingerprint, all settings, processing time, errors, and the full validation report.

```powershell
uv run python -c "import sqlite3; [print(r) for r in sqlite3.connect(r'D:\processed\gas_manifest.sqlite').execute('select status, input_path, error from clips')]"
```

A detailed log is written to `<output>/gas.log`.

Passing validation means the file is technically correct. Whether the *separation* is good still
needs your ears.

## Separation quality: measured

Measured on a 40 s test clip with known ground truth: synthetic speech (Windows TTS) mixed about 6 dB under
busy game-like audio (gunfire, explosions, music, UI beeps). The metric is spectral-magnitude SNR against
the true stems (phase-insensitive, so fair to a generative model). Each value is a mean over 3 seeds.

| | Voices | Game |
|---|---|---|
| Unprocessed mix (baseline) | -5.5 dB | 6.6 dB |
| `--prompt "people talking"` (default), `--game-track residual` | 1.6 dB | 5.1 dB |
| `--prompt "people talking"`, `--game-track subtract` | 1.6 dB | **7.6 dB** |
| `--prompt "speech"`, `--game-track subtract` | **3.5 dB** | **9.3 dB** |
| `--prompt "people talking on a voice call"` | -1.6 dB | 2.9 dB (residual) |

What this means:

* Voices are clearly improved (+7 to 9 dB over the raw mix). Results vary by about ±1 dB between seeds.
* SAM-Audio regenerates its outputs through a neural audio codec. Even a plain encode/decode of the mix,
  with no separation, only reaches about 3 dB waveform SI-SDR on noisy game audio. So its **residual** Game track is a
  re-synthesis of the game audio that scored *below the untouched mix* here. `--game-track subtract`
  keeps the original game waveform and only removes the estimated speech, and it scored best.
* Prompts matter. Short generic prompts did best here, and longer, more specific ones did worse.
* This is one synthetic clip. Real voice chat (compressed Discord audio, several speakers) can behave
  differently, so A/B on your own footage: `--keep-stems` or `--include-original` make that easy.

Waveform sync was exact on all tests (0-sample lag between separated stems and the true stems).

## Importing into Premiere Pro

### Why the format is what it is

* **QuickTime MOV + PCM** is the most reliable container/codec pair for Premiere and keeps the audio
  lossless. MKV is not used for output. MXF (OP1a) also supports discrete PCM tracks, but it constrains
  video codecs (H.264/HEVC from game recorders can't be copied into it cleanly), so MOV is used.
* Each stem is written as its **own stereo audio track** (`--layout streams`) with the track name
  stored in the handler name ("Voices", "Game"). Premiere maps each MOV audio track to an audio clip
  channel group when the clip's channel format follows the file.
* `--layout quad` packs Voices L/R + Game L/R into one 4-channel track, for setups where separate
  tracks don't come through. You then tell Premiere how to split it (below).

Don't assume Premiere maps tracks the same way on every install. Check it once with the procedure below.

### Manual validation procedure (do this with the `--limit 1` clip)

1. *Preferences → Timeline → Default Audio Tracks*: make sure **Stereo Media** is set to **Use File**
   (or Stereo).
2. Import the `.mov`. Right-click it in the Project panel → **Modify → Audio Channels…**.
   * `streams` layout: you should see **2 audio clips**, each **Stereo**: Clip 1 = channels 1+2
     (Voices), Clip 2 = channels 3+4 (Game).
   * If it shows 4 mono clips or 1 clip, set *Clip Channel Format* = **Stereo**,
     *Number of Audio Clips* = **2**, and map Clip 1 → Ch 1 (L) / Ch 2 (R), Clip 2 → Ch 3 (L) / Ch 4 (R).
     Save it as a preset and apply it to all imported clips at once. This is also exactly the setup for
     `--layout quad`.
3. Drag the clip to a new sequence. It should create video V1 and audio tracks **A1 (Voices)** and
   **A2 (Game)**.
4. Solo/mute A1 and A2 independently and confirm A1 is speech and A2 is game sound.
5. Find a sharp visual + audio event (gunshot, ability, UI click) and confirm it lines up when scrubbing
   frame by frame. Then do the same near the end of the clip to rule out drift.
6. Only then process the full library.

## Testing

```powershell
uv run pytest
```

The suite covers folder traversal (Unicode, spaces, exclusions), output naming and collisions,
chunk planning/stitching/crossfades, OOM back-off, skip/resume and the manifest, the sync/drift metrics,
and end-to-end FFmpeg runs (via `--backend test-split`). The end-to-end runs put a flash and a click at the same
instant inside MP4/MKV/WebM/MOV containers with ±0.1 to 0.5 s audio/video start offsets, Opus/AAC priming,
B-frames, mono and VP9→ProRes fallback, then check that the click still lands on the flash frame in the
output.

You can do the same check on real footage, end to end in Premiere, before HF access is approved:

```powershell
uv run python main.py --input "D:\clips" --output "D:\processed_test" --limit 1 --backend test-split
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Access to 'facebook/sam-audio-…' is gated` / `401` | Request access on the model page, wait for approval, `uv run hf auth login`. |
| `CUDA is not available to PyTorch` | Update the NVIDIA driver; re-run `uv sync` (it installs the cu128 build). |
| `GPU out of memory even at …s chunks` | Close other GPU apps, use `--chunk-seconds 10`, or `sam-audio-base` instead of `-large`. |
| Video gets re-encoded | The dry run shows `vp9->prores` etc. Source is VP9/AV1, which Premiere can't take in MOV. Choose `--video-fallback h264_nvenc` for smaller files. |
| Voices track contains in-game character dialogue | Model limitation: in-game speech is also speech. Prompts change results noticeably (see below), so test on a clip that has both. |
| Game track sounds dull / smeared / "watery" | Try `--game-track subtract` (keeps the original game waveform). |
| Wrong mic/game track used from an OBS multi-track file | `--dry-run` lists streams. Pick one with `--audio-stream N`. |
| Clipping warning | Use `--audio-codec pcm_f32le` to keep over-full-scale peaks losslessly. |
| A clip failed | The message says which check failed. Temp files are kept in `<output>/.gas_tmp/` for inspection. Details are in `gas.log` and the manifest. Rerun to retry only failed and unfinished clips. |
| Lots of import warnings with `-v` | Harmless warnings from the SAM-Audio dependency stack. |
