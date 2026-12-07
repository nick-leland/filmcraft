"""Persistent JSON-lines stdio worker for FilmCraft multi-speaker separation.

Uses pyannote/speech-separation-ami-1.0 (joint diarization + overlapping speech
separation for arbitrary N speakers) with 48 kHz hybrid pass-through:
- Solo turns keep the crisp original 48 kHz stereo audio.
- Overlapping crosstalk uses the separated speaker waveform (resampled to 48 kHz
  and RMS-matched so volume never jumps).
- Non-speaking regions are gated cleanly to silence with smooth 15 ms fades.

Protocol (UTF-8 JSON, one object per line):
  -> {"cmd": "ping"}
  <- {"type": "result", "ok": true, "loaded": false}

  -> {"cmd": "separate_speakers", "input": "...", "output_dir": "...",
      "audio_stream": 0, "start_seconds": 0.0, "duration_seconds": 15.0,
      "backend": "pyannote", "stem_prefix": "clip_01"}
  <- {"type": "progress", "done": 0, "total": 100, "stage": "loading speaker model"}
  <- {"type": "result", "ok": true, "speakers": [
        {"name": "Speaker 1", "path": "..._speaker1.wav", "speaking_seconds": 6.4},
        {"name": "Speaker 2", "path": "..._speaker2.wav", "speaking_seconds": 4.2}
      ], "duration_seconds": 15.0, "loaded": true}

  -> {"cmd": "unload"}
  <- {"type": "result", "ok": true, "loaded": false}

  -> {"cmd": "quit"}
  <- {"type": "result", "ok": true}
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

# Reserve real stdout strictly for JSON-lines protocol; route library prints to stderr.
_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 48_000
PYANNOTE_SR = 16_000
DEFAULT_MODEL = "pyannote/speech-separation-ami-1.0"


def _ensure_ffmpeg_on_path() -> None:
    """Locate WinGet FFmpeg when launched from Explorer with a stale PATH."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    local_app = os.environ.get("LOCALAPPDATA")
    if not local_app:
        return
    candidates = [Path(local_app) / "Microsoft" / "WinGet" / "Links"]
    winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
    if winget_pkgs.is_dir():
        for exe in winget_pkgs.glob("*FFmpeg*/**/ffmpeg.exe"):
            candidates.append(exe.parent)
    for folder in candidates:
        if (folder / "ffmpeg.exe").is_file() and (folder / "ffprobe.exe").is_file():
            os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
            return


_ensure_ffmpeg_on_path()


def _emit(obj: dict) -> None:
    _PROTO_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)


def _safe_prefix(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return cleaned[:64] if cleaned else "clip"


def _load_config_overrides() -> dict:
    cfg_path = Path(__file__).resolve().parent / "worker_config.json"
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logging.warning("Ignoring unreadable worker_config.json: %s", exc)
        return {}


def _resolve_hf_token(req: dict) -> str | None:
    for key in ("hf_token",):
        v = req.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        v = os.environ.get(env_key)
        if v and v.strip():
            return v.strip()
    try:
        from huggingface_hub import get_token

        tok = get_token()
        if tok:
            return tok
    except Exception:
        pass
    return None


def _run_cmd(cmd: list[str], what: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        tail = "\n".join(err.splitlines()[-10:])
        raise RuntimeError(f"{what} failed (exit {proc.returncode}): {tail}")
    return proc


def _extract_stereo_48k(
    inp: Path,
    audio_stream: int | None,
    start_seconds: float | None,
    duration_seconds: float | None,
) -> np.ndarray:
    """Extract chosen audio stream at 48 kHz float32 stereo, aligned to video start, sliced to clip range."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg / FFprobe not found on PATH. Install FFmpeg (e.g. `winget install Gyan.FFmpeg`).")

    probe = _run_cmd(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(inp)],
        f"ffprobe of '{inp.name}'",
    )
    meta = json.loads(probe.stdout.decode("utf-8", "replace"))
    streams = meta.get("streams", [])
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    video_streams = [s for s in streams if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")]
    if not audio_streams:
        raise RuntimeError(f"'{inp.name}' has no audio stream.")
    s_idx = 0 if audio_stream is None else int(audio_stream)
    if not (0 <= s_idx < len(audio_streams)):
        raise RuntimeError(f"Audio stream {s_idx} out of range (file has {len(audio_streams)} audio streams).")
    astream = audio_streams[s_idx]

    fmt_start = float(meta.get("format", {}).get("start_time") or 0.0)
    a0 = float(astream["start_time"]) if astream.get("start_time") is not None else fmt_start
    v0 = float(video_streams[0]["start_time"]) if (video_streams and video_streams[0].get("start_time") is not None) else fmt_start
    offset_samples = int(round((a0 - v0) * TARGET_SR))

    with tempfile.TemporaryDirectory(prefix="fc_spk_") as tmp:
        wav_path = Path(tmp) / "src.wav"
        cmd = [
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(inp),
            "-map", f"0:{astream['index']}", "-vn", "-sn", "-dn",
            "-af", f"aresample={TARGET_SR}:async=1:resampler=soxr:precision=28",
            "-ac", "2", "-c:a", "pcm_f32le", str(wav_path),
        ]
        _run_cmd(cmd, f"audio extraction from '{inp.name}'")
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        if sr != TARGET_SR:
            raise RuntimeError(f"Unexpected extracted sample rate: {sr}")
        samples = np.ascontiguousarray(data.T)  # (2, n)

    if offset_samples > 0:
        pad = np.zeros((2, offset_samples), dtype=np.float32)
        samples = np.concatenate([pad, samples], axis=1)
    elif offset_samples < 0:
        trim = min(-offset_samples, samples.shape[1])
        samples = samples[:, trim:]

    total = samples.shape[1]
    start_idx = max(0, int(round((start_seconds or 0.0) * TARGET_SR)))
    want = max(1, int(round(duration_seconds * TARGET_SR))) if (duration_seconds and duration_seconds > 0) else max(1, total - start_idx)
    out = np.zeros((2, want), dtype=np.float32)
    if start_idx < total:
        avail = min(want, total - start_idx)
        out[:, :avail] = samples[:, start_idx : start_idx + avail]
    return out


def _smooth_mask(mask: np.ndarray, fade_samples: int) -> np.ndarray:
    """Apply short raised-cosine / box smoothing so speaker gating never clicks."""
    if fade_samples <= 1:
        return mask.astype(np.float32)
    win = np.hanning(fade_samples * 2 + 1).astype(np.float32)
    win_sum = float(win.sum())
    if win_sum <= 0:
        return mask.astype(np.float32)
    win /= win_sum
    padded = np.pad(mask.astype(np.float32), fade_samples, mode="edge")
    return np.convolve(padded, win, mode="valid")[: len(mask)]


def _fit_speaker_gains(seps: list[np.ndarray], mix: np.ndarray) -> list[float]:
    """Scale pyannote's unnormalized float64 sources (which can reach ±150) to match the input mix."""
    if not seps:
        return []
    # Joint non-negative least-squares-like fit (ordinary least squares clamped > 0).
    mat = np.stack(seps, axis=1).astype(np.float64)  # (N, K)
    target = mix.astype(np.float64)
    try:
        weights, *_ = np.linalg.lstsq(mat, target, rcond=None)
    except Exception:
        weights = np.zeros(len(seps), dtype=np.float64)
    mix_rms = float(np.sqrt(np.mean(target**2)) + 1e-8)
    gains: list[float] = []
    for i, sep in enumerate(seps):
        w = float(weights[i])
        sep_rms = float(np.sqrt(np.mean(sep.astype(np.float64) ** 2)) + 1e-8)
        if not np.isfinite(w) or w <= 0.0:
            # Fallback to RMS ratio (no artificial lower bound like 0.25!).
            w = mix_rms / sep_rms if sep_rms > 1e-6 else 0.0
        # Prevent any single scaled stem from blowing past the mix's peak.
        sep_peak = float(np.max(np.abs(sep)) + 1e-8)
        mix_peak = float(np.max(np.abs(target)) + 1e-8)
        max_safe = (mix_peak * 1.15) / sep_peak
        gains.append(float(min(w, max_safe)))
    return gains


def _wiener_separate_48k(
    stereo_48k: np.ndarray,
    scaled_seps_48k: list[np.ndarray],
    acts: list[np.ndarray],
    fade_samples: int,
    power: float = 2.0,
) -> list[np.ndarray]:
    """48 kHz band-extended STFT Wiener separation: exact original gain (0 dB shift), 0% clipping, crisp 48 kHz."""
    import torch

    n_samples = stereo_48k.shape[1]
    n_fft = min(2048, max(256, 1 << (n_samples.bit_length() - 1)))
    hop = max(64, n_fft // 4)
    window = torch.hann_window(n_fft, dtype=torch.float32)

    mix_t = torch.from_numpy(np.ascontiguousarray(stereo_48k, dtype=np.float32))
    stft_mix = torch.stft(mix_t, n_fft=n_fft, hop_length=hop, window=window, return_complex=True)  # (2, F, T)
    n_freqs, n_frames = stft_mix.shape[1], stft_mix.shape[2]

    # 16 kHz sources have valid spectral energy up to ~7.5 kHz; copy 4-7.5 kHz ratio to >7.5 kHz for crisp highs.
    nyquist_16k_bin = int(round(7500.0 * n_fft / TARGET_SR))
    ref_lo = max(1, int(round(4000.0 * n_fft / TARGET_SR)))
    ref_hi = min(n_freqs, max(ref_lo + 1, nyquist_16k_bin))

    energies: list[torch.Tensor] = []
    for sep, act in zip(scaled_seps_48k, acts, strict=True):
        gate = _smooth_mask(act, fade_samples)
        gated_sep = (sep * gate).astype(np.float32)
        s_t = torch.from_numpy(np.ascontiguousarray(gated_sep))
        mag = torch.stft(s_t, n_fft=n_fft, hop_length=hop, window=window, return_complex=True).abs()  # (F, T)
        mag = mag[:, :n_frames]
        p = mag.pow(power)
        if nyquist_16k_bin < n_freqs:
            hi_ref = p[ref_lo:ref_hi, :].mean(dim=0, keepdim=True)
            p[nyquist_16k_bin:, :] = hi_ref.expand(n_freqs - nyquist_16k_bin, n_frames)
        energies.append(p)

    denom = torch.stack(energies, dim=0).sum(dim=0) + 1e-8  # (F, T)

    tracks: list[np.ndarray] = []
    for p, act in zip(energies, acts, strict=True):
        mask = (p / denom).unsqueeze(0)  # (1, F, T)
        out = torch.istft(stft_mix * mask, n_fft=n_fft, hop_length=hop, window=window, length=n_samples)
        gate = _smooth_mask(act, fade_samples)
        tracks.append((out.numpy() * gate[None, :]).astype(np.float32))
    return tracks


def _write_wav_atomic(path: Path, samples: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.wav")
    clipped = np.clip(samples, -1.0, 1.0)
    sf.write(str(tmp), clipped.T, sr, subtype="PCM_24", format="WAV")
    os.replace(tmp, path)


def _unique_run_tag(out_dir: Path, prefix: str) -> str:
    if not any(out_dir.glob(f"{prefix}_speaker*.wav")):
        return prefix
    for n in range(2, 1000):
        cand = f"{prefix}_v{n}"
        if not any(out_dir.glob(f"{cand}_speaker*.wav")):
            return cand
    return prefix


def _patch_torch_for_pyannote() -> None:
    """Compatibility shims for pyannote.audio 3.3.2 on PyTorch / torchaudio 2.10+ (CUDA 12.8) & Windows.

    1. PyTorch 2.6+ defaults torch.load(weights_only=True); pyannote 3.3.2 checkpoints need False.
    2. torchaudio 2.10 dropped AudioMetaData & list_audio_backends; worker.py feeds waveforms
       directly in memory (never calling torchaudio I/O), so lightweight stubs satisfy imports.
    3. SpeechBrain calls os.symlink() into cache on Windows, which fails with WinError 1314
       without Developer Mode; fall back to copying the file cleanly.
    """
    import torch
    import torchaudio

    if os.name == "nt" and not getattr(os.symlink, "_fc_copy_fallback", False):
        _orig_symlink = os.symlink

        def _symlink_or_copy(src, dst, target_is_directory=False, *args, **kwargs):
            try:
                return _orig_symlink(src, dst, target_is_directory=target_is_directory, *args, **kwargs)
            except OSError as exc:
                if getattr(exc, "winerror", None) != 1314:
                    raise
                if os.path.isdir(src):
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, dst)

        _symlink_or_copy._fc_copy_fallback = True  # type: ignore[attr-defined]
        os.symlink = _symlink_or_copy

    if not hasattr(torchaudio, "AudioMetaData"):
        class _AudioMetaData:
            pass
        torchaudio.AudioMetaData = _AudioMetaData  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]

    if getattr(torch.load, "_fc_pyannote_patched", False):
        return
    orig_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return orig_load(*args, **kwargs)

    _patched_load._fc_pyannote_patched = True  # type: ignore[attr-defined]
    torch.load = _patched_load


class WarmSpeakerWorker:
    def __init__(self) -> None:
        self._pipeline = None
        self._loaded_key: tuple | None = None
        self._moss = None
        self._moss_device: str | None = None
        self._embedder = None
        self._embedder_device: str | None = None

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None or self._moss is not None

    def _get_mossformer(self, device: str, max_chunk_s: float = 8.0):
        """Load ClearerVoice MossFormer2_SS_16K (670 MB, ~1.2 GB VRAM with 8s chunking)."""
        if self._moss is not None and self._moss_device == device:
            self._moss.args.one_time_decode_length = float(max_chunk_s)
            self._moss.args.decode_window = float(min(max_chunk_s, 6.0))
            return self._moss

        _emit({"type": "progress", "done": 4, "total": 100, "stage": "loading MossFormer2_SS_16K"})
        _patch_torch_for_pyannote()
        import torch
        from clearvoice.network_wrapper import network_wrapper

        orig_cwd = os.getcwd()
        os.chdir(str(Path(__file__).resolve().parent))
        try:
            wrapper = network_wrapper()
            model = wrapper("speech_separation", "MossFormer2_SS_16K")
        finally:
            os.chdir(orig_cwd)

        target_dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        model.device = target_dev
        model.args.use_cuda = 1 if target_dev.type == "cuda" else 0
        model.args.one_time_decode_length = float(max_chunk_s)
        model.args.decode_window = float(min(max_chunk_s, 6.0))
        model.model.to(target_dev)
        model.model.eval()
        self._moss = model
        self._moss_device = device
        return model

    def _run_mossformer_16k(self, mono_16k: np.ndarray, device: str, max_chunk_s: float = 8.0) -> list[np.ndarray]:
        """Run MossFormer2_SS_16K on a 1D 16 kHz float32 waveform -> [spk0_1d, spk1_1d]."""
        import torch
        from clearvoice.utils.decode import decode_one_audio

        m = self._get_mossformer(device, max_chunk_s=max_chunk_s)
        inp = np.ascontiguousarray(mono_16k[None, :], dtype=np.float32)
        with torch.inference_mode():
            raw = decode_one_audio(m.model, m.device, inp, m.args)
        n = len(mono_16k)
        out: list[np.ndarray] = []
        for s in raw:
            arr = np.asarray(s, dtype=np.float32).reshape(-1)
            if len(arr) < n:
                arr = np.pad(arr, (0, n - len(arr)))
            else:
                arr = arr[:n]
            out.append(arr)
        return out

    def _get_embedder(self, device: str):
        """ECAPA-TDNN speaker embedder (already cached by pyannote) for matching MossFormer2 stems to speakers."""
        if self._embedder is not None and self._embedder_device == device:
            return self._embedder
        _patch_torch_for_pyannote()
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        savedir = Path.home() / ".cache" / "torch" / "pyannote" / "speechbrain"
        run_dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        enc = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(savedir),
            run_opts={"device": run_dev},
        )
        self._embedder = enc
        self._embedder_device = device
        return enc

    def _embed_16k(self, mono_16k: np.ndarray, device: str) -> np.ndarray | None:
        if len(mono_16k) < int(0.25 * PYANNOTE_SR):
            return None
        import torch

        enc = self._get_embedder(device)
        wav = torch.from_numpy(np.ascontiguousarray(mono_16k, dtype=np.float32)).unsqueeze(0)
        with torch.inference_mode():
            emb = enc.encode_batch(wav).squeeze().detach().cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(emb))
        return (emb / norm) if norm > 1e-8 else None

    def _get_pipeline(self, req: dict):
        model = req.get("model") or DEFAULT_MODEL
        device = req.get("device", "cuda")
        key = (model, device)
        if self._pipeline is not None and self._loaded_key == key:
            return self._pipeline

        self.unload()
        token = _resolve_hf_token(req)
        if not token:
            raise RuntimeError(
                "Hugging Face token required for pyannote/speech-separation-ami-1.0. "
                "Accept access on huggingface.co/pyannote/speech-separation-ami-1.0 and "
                "huggingface.co/pyannote/separation-ami-1.0, then set HF_TOKEN or run `huggingface-cli login`."
            )

        _emit({"type": "progress", "done": 2, "total": 100, "stage": "loading pyannote speaker model"})
        _patch_torch_for_pyannote()
        import torch
        from pyannote.audio import Pipeline

        try:
            pipe = Pipeline.from_pretrained(model, use_auth_token=token)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load '{model}': {exc}. "
                "Make sure you accepted the model terms on both pyannote/speech-separation-ami-1.0 "
                "and pyannote/separation-ami-1.0 with this Hugging Face token."
            ) from exc
        if pipe is None:
            raise RuntimeError(
                f"Could not access '{model}'. Accept access on both "
                "huggingface.co/pyannote/speech-separation-ami-1.0 and "
                "huggingface.co/pyannote/separation-ami-1.0 with your Hugging Face account."
            )

        target_dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        pipe.to(target_dev)
        self._pipeline = pipe
        self._loaded_key = key
        return self._pipeline

    def unload(self) -> None:
        had_any = self._pipeline is not None or self._moss is not None or self._embedder is not None
        self._pipeline = None
        self._loaded_key = None
        self._moss = None
        self._moss_device = None
        self._embedder = None
        self._embedder_device = None
        if had_any:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _separate_test_split(self, stereo_48k: np.ndarray, out_dir: Path, run_tag: str) -> list[dict]:
        """Model-free 2-speaker alternating split for automated pipeline tests."""
        n = stereo_48k.shape[1]
        mid = n // 2
        s1 = np.zeros_like(stereo_48k)
        s2 = np.zeros_like(stereo_48k)
        s1[:, :mid] = stereo_48k[:, :mid]
        s2[:, mid:] = stereo_48k[:, mid:]
        p1 = out_dir / f"{run_tag}_speaker1.wav"
        p2 = out_dir / f"{run_tag}_speaker2.wav"
        _write_wav_atomic(p1, s1, TARGET_SR)
        _write_wav_atomic(p2, s2, TARGET_SR)
        return [
            {"name": "Speaker 1", "path": str(p1), "speaking_seconds": round(mid / TARGET_SR, 2)},
            {"name": "Speaker 2", "path": str(p2), "speaking_seconds": round((n - mid) / TARGET_SR, 2)},
        ]

    def separate_speakers(self, req: dict) -> dict:
        eff = dict(req)
        if eff.get("backend", "pyannote") != "test-split":
            eff.update(_load_config_overrides())

        inp = Path(eff["input"]).expanduser()
        if not inp.is_file():
            raise FileNotFoundError(f"Source file not found: {inp}")

        out_dir = Path(eff["output_dir"]).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)

        audio_stream = eff.get("audio_stream")
        start_seconds = float(eff["start_seconds"]) if eff.get("start_seconds") is not None else None
        duration_seconds = float(eff["duration_seconds"]) if eff.get("duration_seconds") is not None else None
        prefix = _safe_prefix(eff.get("stem_prefix") or inp.stem)
        run_tag = _unique_run_tag(out_dir, prefix)
        quality_mode = eff.get("quality_mode", "wiener_48k")
        mask_power = float(eff.get("mask_power", 2.0))
        fade_samples = max(1, int(round(float(eff.get("fade_ms", 15.0)) * TARGET_SR / 1000.0)))
        min_spk_sec = float(eff.get("min_speaker_seconds", 0.25))
        max_speakers = int(eff.get("max_speakers", 8))

        _emit({"type": "progress", "done": 8, "total": 100, "stage": "extracting clip audio"})
        stereo_48k = _extract_stereo_48k(inp, audio_stream, start_seconds, duration_seconds)
        n_samples = stereo_48k.shape[1]

        if eff.get("backend") == "test-split":
            _emit({"type": "progress", "done": 60, "total": 100, "stage": "splitting test speakers"})
            speakers = self._separate_test_split(stereo_48k, out_dir, run_tag)
            _emit({"type": "progress", "done": 100, "total": 100, "stage": "done"})
            return {
                "type": "result",
                "ok": True,
                "speakers": speakers,
                "duration_seconds": n_samples / TARGET_SR,
                "loaded": self.loaded,
            }

        backend = eff.get("backend", "mossformer2")
        speaker_mode = eff.get("speaker_mode", "auto_n")
        device = eff.get("device", "cuda")
        max_chunk_s = float(eff.get("mossformer_max_chunk_seconds", 8.0))

        mono_48k = stereo_48k.mean(axis=0).astype(np.float32)
        mono_16k = resample_poly(mono_48k, 1, 3).astype(np.float32)

        if backend == "mossformer2" and speaker_mode == "2spk":
            return self._separate_mossformer_2spk(
                stereo_48k, mono_48k, mono_16k, out_dir, run_tag, device, max_chunk_s, quality_mode, mask_power, fade_samples
            )

        pipe = self._get_pipeline(eff)

        _emit({"type": "progress", "done": 20, "total": 100, "stage": "diarizing speakers"})
        import torch

        waveform = torch.from_numpy(mono_16k).unsqueeze(0)

        with torch.inference_mode():
            diarization, sources = pipe({"waveform": waveform, "sample_rate": PYANNOTE_SR})

        labels = list(diarization.labels())
        if not labels:
            if backend == "mossformer2":
                return self._separate_mossformer_2spk(
                    stereo_48k, mono_48k, mono_16k, out_dir, run_tag, device, max_chunk_s, quality_mode, mask_power, fade_samples
                )
            raise RuntimeError("No speakers detected in this clip.")

        # Build per-speaker activity masks at 48 kHz and total active speaker count per sample.
        activities: list[tuple[str, int, np.ndarray, float]] = []
        active_count = np.zeros(n_samples, dtype=np.int16)
        for idx, label in enumerate(labels):
            act = np.zeros(n_samples, dtype=np.float32)
            total_sec = 0.0
            for seg in diarization.label_timeline(label).support():
                a = max(0, int(round(seg.start * TARGET_SR)))
                b = min(n_samples, int(round(seg.end * TARGET_SR)))
                if b > a:
                    act[a:b] = 1.0
                    total_sec += (b - a) / TARGET_SR
            if total_sec >= min_spk_sec:
                activities.append((label, idx, act, total_sec))
                active_count += (act > 0.5).astype(np.int16)

        if not activities:
            for idx, label in enumerate(labels):
                act = np.ones(n_samples, dtype=np.float32)
                activities.append((label, idx, act, n_samples / TARGET_SR))
                active_count += 1

        activities.sort(key=lambda item: item[3], reverse=True)
        activities = activities[:max_speakers]

        if backend == "mossformer2":
            if len(activities) <= 2:
                # 1-2 speakers: pure MossFormer2_SS_16K across the whole clip (no diarization boundary cuts!).
                return self._separate_mossformer_2spk(
                    stereo_48k, mono_48k, mono_16k, out_dir, run_tag, device, max_chunk_s, quality_mode, mask_power, fade_samples
                )
            return self._separate_mossformer_multi(
                stereo_48k, mono_48k, mono_16k, activities, active_count, out_dir, run_tag, device, max_chunk_s, quality_mode, mask_power, fade_samples
            )

        _emit({"type": "progress", "done": 78, "total": 100, "stage": "reconstructing 48 kHz speaker tracks"})

        src_data = np.asarray(sources.data, dtype=np.float32)  # (T_16k, n_labels)

        # Upsample all speaker sources to 48 kHz and solve exact joint gain against mono_48k.
        raw_seps_48k: list[np.ndarray] = []
        acts_list: list[np.ndarray] = []
        for _label, src_idx, act, _speaking_sec in activities:
            if src_idx < src_data.shape[1]:
                sep_48k = resample_poly(src_data[:, src_idx], 3, 1).astype(np.float32)
                if len(sep_48k) < n_samples:
                    sep_48k = np.pad(sep_48k, (0, n_samples - len(sep_48k)))
                else:
                    sep_48k = sep_48k[:n_samples]
            else:
                sep_48k = mono_48k.copy()
            raw_seps_48k.append(sep_48k)
            acts_list.append(act)

        gains = _fit_speaker_gains(raw_seps_48k, mono_48k)
        scaled_seps_48k = [(s * g).astype(np.float32) for s, g in zip(raw_seps_48k, gains, strict=True)]

        if quality_mode == "wiener_48k":
            tracks_48k = _wiener_separate_48k(stereo_48k, scaled_seps_48k, acts_list, fade_samples, power=mask_power)
        else:
            tracks_48k = []
            for sep_48k, act in zip(scaled_seps_48k, acts_list, strict=True):
                sep_stereo = np.stack([sep_48k, sep_48k], axis=0)
                if quality_mode == "raw_separated":
                    gate = _smooth_mask(act, fade_samples)
                    tracks_48k.append((sep_stereo * gate[None, :]).astype(np.float32))
                elif quality_mode == "diarization_only":
                    gate = _smooth_mask(act, fade_samples)
                    tracks_48k.append((stereo_48k * gate[None, :]).astype(np.float32))
                else:
                    solo = ((act > 0.5) & (active_count == 1)).astype(np.float32)
                    overlap = ((act > 0.5) & (active_count > 1)).astype(np.float32)
                    solo_env = _smooth_mask(solo, fade_samples)
                    overlap_env = _smooth_mask(overlap, fade_samples)
                    tracks_48k.append((stereo_48k * solo_env[None, :] + sep_stereo * overlap_env[None, :]).astype(np.float32))

        results: list[dict] = []
        for out_num, ((_label, _src_idx, _act, speaking_sec), track) in enumerate(zip(activities, tracks_48k, strict=True), start=1):
            out_path = out_dir / f"{run_tag}_speaker{out_num}.wav"
            _write_wav_atomic(out_path, track.astype(np.float32), TARGET_SR)
            results.append(
                {
                    "name": f"Speaker {out_num}",
                    "path": str(out_path),
                    "speaking_seconds": round(speaking_sec, 2),
                }
            )

        _emit({"type": "progress", "done": 100, "total": 100, "stage": "done"})
        return {
            "type": "result",
            "ok": True,
            "speakers": results,
            "duration_seconds": n_samples / TARGET_SR,
            "loaded": self.loaded,
        }

    def _separate_mossformer_2spk(
        self,
        stereo_48k: np.ndarray,
        mono_48k: np.ndarray,
        mono_16k: np.ndarray,
        out_dir: Path,
        run_tag: str,
        device: str,
        max_chunk_s: float,
        quality_mode: str,
        mask_power: float,
        fade_samples: int,
    ) -> dict:
        n_samples = stereo_48k.shape[1]
        _emit({"type": "progress", "done": 25, "total": 100, "stage": "separating voices (MossFormer2)"})
        seps_16k = self._run_mossformer_16k(mono_16k, device=device, max_chunk_s=max_chunk_s)

        _emit({"type": "progress", "done": 80, "total": 100, "stage": "reconstructing 48 kHz tracks"})
        raw_seps_48k: list[np.ndarray] = []
        for s16 in seps_16k:
            s48 = resample_poly(s16, 3, 1).astype(np.float32)
            if len(s48) < n_samples:
                s48 = np.pad(s48, (0, n_samples - len(s48)))
            else:
                s48 = s48[:n_samples]
            raw_seps_48k.append(s48)

        gains = _fit_speaker_gains(raw_seps_48k, mono_48k)
        scaled = [(s * g).astype(np.float32) for s, g in zip(raw_seps_48k, gains, strict=True)]
        ones = [np.ones(n_samples, dtype=np.float32) for _ in scaled]

        if quality_mode == "raw_separated":
            tracks = [np.stack([s, s], axis=0) for s in scaled]
        else:
            tracks = _wiener_separate_48k(stereo_48k, scaled, ones, fade_samples=1, power=mask_power)

        # Sort louder / more active speaker first.
        scored = sorted(
            tracks,
            key=lambda tr: float(np.sqrt(np.mean(tr**2))),
            reverse=True,
        )
        results: list[dict] = []
        for out_num, tr in enumerate(scored, start=1):
            active_sec = float(np.mean(np.abs(tr) > 1e-3) * (n_samples / TARGET_SR))
            out_path = out_dir / f"{run_tag}_speaker{out_num}.wav"
            _write_wav_atomic(out_path, tr, TARGET_SR)
            results.append({"name": f"Speaker {out_num}", "path": str(out_path), "speaking_seconds": round(active_sec, 2)})

        _emit({"type": "progress", "done": 100, "total": 100, "stage": "done"})
        return {
            "type": "result",
            "ok": True,
            "speakers": results,
            "duration_seconds": n_samples / TARGET_SR,
            "loaded": self.loaded,
        }

    def _separate_mossformer_multi(
        self,
        stereo_48k: np.ndarray,
        mono_48k: np.ndarray,
        mono_16k: np.ndarray,
        activities: list[tuple[str, int, np.ndarray, float]],
        active_count: np.ndarray,
        out_dir: Path,
        run_tag: str,
        device: str,
        max_chunk_s: float,
        quality_mode: str,
        mask_power: float,
        fade_samples: int,
    ) -> dict:
        n_samples = stereo_48k.shape[1]
        n_spk = len(activities)
        tracks: list[np.ndarray] = [np.zeros((2, n_samples), dtype=np.float32) for _ in range(n_spk)]

        # 1. Solo segments keep crisp lossless 48 kHz original audio + build ECAPA speaker voiceprints.
        _emit({"type": "progress", "done": 35, "total": 100, "stage": "building speaker voiceprints"})
        voiceprints: list[np.ndarray | None] = []
        for i, (_label, _src_idx, act, _sec) in enumerate(activities):
            solo = ((act > 0.5) & (active_count == 1)).astype(np.float32)
            solo_env = _smooth_mask(solo, fade_samples)
            tracks[i] = (stereo_48k * solo_env[None, :]).astype(np.float32)

            # Gather up to 10s of solo 16 kHz audio for this speaker's voiceprint.
            solo_16 = solo[::3][: len(mono_16k)] > 0.5
            if solo_16.sum() >= int(0.4 * PYANNOTE_SR):
                vp_audio = mono_16k[solo_16][: 10 * PYANNOTE_SR]
            else:
                act_16 = act[::3][: len(mono_16k)] > 0.5
                vp_audio = mono_16k[act_16][: 10 * PYANNOTE_SR]
            voiceprints.append(self._embed_16k(vp_audio, device=device))

        # 2. Find contiguous overlap regions (merge gaps < 0.25s).
        ov_mask = active_count >= 2
        gap_merge = int(0.25 * TARGET_SR)
        regions: list[list[int]] = []
        idx = 0
        while idx < n_samples:
            if ov_mask[idx]:
                start = idx
                while idx < n_samples and ov_mask[idx]:
                    idx += 1
                end = idx
                if regions and start - regions[-1][1] <= gap_merge:
                    regions[-1][1] = end
                else:
                    regions.append([start, end])
            else:
                idx += 1

        # 3. Separate each overlap region with MossFormer2_SS_16K and assign via ECAPA cosine similarity.
        pad = int(0.4 * TARGET_SR)
        for r_i, (ov_a, ov_b) in enumerate(regions):
            pct = 45 + int(45.0 * (r_i + 1) / max(1, len(regions)))
            _emit({"type": "progress", "done": pct, "total": 100, "stage": f"separating overlap {r_i + 1}/{len(regions)} (MossFormer2)"})
            wa = max(0, ov_a - pad)
            wb = min(n_samples, ov_b + pad)
            a16 = wa // 3
            b16 = min(len(mono_16k), max(a16 + 1, wb // 3))
            seps_16k = self._run_mossformer_16k(mono_16k[a16:b16], device=device, max_chunk_s=max_chunk_s)

            # Pick the 2 most active speakers in this overlap region.
            spk_scores = [(float(activities[s][2][ov_a:ov_b].sum()), s) for s in range(n_spk)]
            spk_scores.sort(reverse=True)
            s_a, s_b = spk_scores[0][1], spk_scores[1][1]

            # Match MossFormer2 outputs [0, 1] -> (s_a, s_b) using ECAPA cosine similarity.
            e0 = self._embed_16k(seps_16k[0], device=device)
            e1 = self._embed_16k(seps_16k[1], device=device)
            vp_a, vp_b = voiceprints[s_a], voiceprints[s_b]
            if e0 is not None and e1 is not None and vp_a is not None and vp_b is not None:
                direct = float(np.dot(e0, vp_a) + np.dot(e1, vp_b))
                swapped = float(np.dot(e0, vp_b) + np.dot(e1, vp_a))
                if swapped > direct:
                    seps_16k = [seps_16k[1], seps_16k[0]]

            wlen = wb - wa
            seps_48k = []
            for s16 in seps_16k:
                s48 = resample_poly(s16, 3, 1).astype(np.float32)
                if len(s48) < wlen:
                    s48 = np.pad(s48, (0, wlen - len(s48)))
                else:
                    s48 = s48[:wlen]
                seps_48k.append(s48)

            gains = _fit_speaker_gains(seps_48k, mono_48k[wa:wb])
            scaled = [(s * g).astype(np.float32) for s, g in zip(seps_48k, gains, strict=True)]
            if quality_mode == "raw_separated":
                win_tracks = [np.stack([s, s], axis=0) for s in scaled]
            else:
                ones = [np.ones(wlen, dtype=np.float32), np.ones(wlen, dtype=np.float32)]
                win_tracks = _wiener_separate_48k(stereo_48k[:, wa:wb], scaled, ones, fade_samples=1, power=mask_power)

            # Blend smoothly only over the overlap region [ov_a, ov_b).
            ov_local = np.zeros(wlen, dtype=np.float32)
            ov_local[ov_a - wa : ov_b - wa] = 1.0
            ov_env = _smooth_mask(ov_local, fade_samples)
            for target_spk, w_tr in zip((s_a, s_b), win_tracks, strict=True):
                tracks[target_spk][:, wa:wb] += (w_tr * ov_env[None, :]).astype(np.float32)

        _emit({"type": "progress", "done": 94, "total": 100, "stage": "writing speaker WAVs"})
        results: list[dict] = []
        for out_num, ((_label, _src_idx, _act, speaking_sec), track) in enumerate(zip(activities, tracks, strict=True), start=1):
            out_path = out_dir / f"{run_tag}_speaker{out_num}.wav"
            _write_wav_atomic(out_path, track, TARGET_SR)
            results.append({"name": f"Speaker {out_num}", "path": str(out_path), "speaking_seconds": round(speaking_sec, 2)})

        _emit({"type": "progress", "done": 100, "total": 100, "stage": "done"})
        return {
            "type": "result",
            "ok": True,
            "speakers": results,
            "duration_seconds": n_samples / TARGET_SR,
            "loaded": self.loaded,
        }


def main() -> int:
    _setup_logging()
    worker = WarmSpeakerWorker()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "ping":
                _emit({"type": "result", "ok": True, "loaded": worker.loaded})
            elif cmd == "separate_speakers":
                _emit(worker.separate_speakers(req))
            elif cmd == "unload":
                worker.unload()
                _emit({"type": "result", "ok": True, "loaded": False})
            elif cmd == "quit":
                worker.unload()
                _emit({"type": "result", "ok": True})
                return 0
            else:
                _emit({"type": "result", "ok": False, "error": f"unknown command: {cmd!r}"})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            _emit({"type": "result", "ok": False, "error": str(exc)})
    worker.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
