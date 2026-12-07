"""Persistent JSON-lines stdio worker for FilmCraft audio separation.

Keeps SAM-Audio warm in VRAM between clip requests so only the first clip pays
the ~40s model load time. Every subsequent clip separates at ~5x real-time.

Protocol (UTF-8 JSON, one object per line):
  -> {"cmd": "ping"}
  <- {"type": "result", "ok": true, "loaded": false}

  -> {"cmd": "separate", "input": "...", "output_dir": "...",
      "audio_stream": 0, "start_seconds": 0.0, "duration_seconds": 15.0,
      "prompt": "speech", "game_track": "subtract", "stereo_mode": "dual",
      "backend": "sam-audio", "stem_prefix": "clip_01"}
  <- {"type": "progress", "done": 0, "total": 100, "stage": "loading model"}
  <- {"type": "progress", "done": 45, "total": 100, "stage": "separating"}
  <- {"type": "result", "ok": true, "voices": "..._voices.wav", "game": "..._game.wav",
      "duration_seconds": 15.0, "loaded": true}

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
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

# Keep real stdout strictly for JSON-lines protocol; route any library print() to stderr.
_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr

import numpy as np
import soundfile as sf

from src import video_processing as vp
from src.audio_separator import SeparationSettings, default_model


def _ensure_ffmpeg_on_path() -> None:
    """When launched from Windows Explorer, Explorer may have a stale PATH missing WinGet tools."""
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
    return cleaned[:80] if cleaned else "clip"


def _write_wav_atomic(path: Path, samples: np.ndarray, sr: int) -> None:
    """Write (channels, n) float32 array to 24-bit PCM WAV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.wav")
    clipped = np.clip(samples, -1.0, 1.0)
    sf.write(str(tmp), clipped.T, sr, subtype="PCM_24", format="WAV")
    os.replace(tmp, path)


def _unique_stem_paths(out_dir: Path, prefix: str, mode_tag: str) -> tuple[Path, Path]:
    """Return non-colliding (voices, game) WAV paths so A/B runs never overwrite cached stems."""
    base = f"{prefix}_{mode_tag}"
    voices = out_dir / f"{base}_voices.wav"
    game = out_dir / f"{base}_game.wav"
    if not voices.exists() and not game.exists():
        return voices, game
    for n in range(2, 1000):
        voices = out_dir / f"{base}_v{n}_voices.wav"
        game = out_dir / f"{base}_v{n}_game.wav"
        if not voices.exists() and not game.exists():
            return voices, game
    return out_dir / f"{base}_voices.wav", out_dir / f"{base}_game.wav"


def _wiener_mask_game(
    mix: np.ndarray,
    voices: np.ndarray,
    residual: np.ndarray,
    power: float = 2.0,
    voices_bias: float = 1.5,
) -> np.ndarray:
    """Phase-insensitive STFT Wiener mask: keeps original mix crispness while suppressing voices."""
    import torch

    n_samples = mix.shape[1]
    n_fft = min(2048, max(256, 1 << (n_samples.bit_length() - 1)))
    hop = max(64, n_fft // 4)
    window = torch.hann_window(n_fft, dtype=torch.float32)

    m_t = torch.from_numpy(np.ascontiguousarray(mix, dtype=np.float32))
    v_t = torch.from_numpy(np.ascontiguousarray(voices, dtype=np.float32))
    r_t = torch.from_numpy(np.ascontiguousarray(residual, dtype=np.float32))

    stft_m = torch.stft(m_t, n_fft=n_fft, hop_length=hop, window=window, return_complex=True)
    mag_v = torch.stft(v_t, n_fft=n_fft, hop_length=hop, window=window, return_complex=True).abs().clamp_min(0.0)
    mag_r = torch.stft(r_t, n_fft=n_fft, hop_length=hop, window=window, return_complex=True).abs().clamp_min(0.0)

    pv = mag_v.pow(power) * float(voices_bias)
    pr = mag_r.pow(power)
    mask = pr / (pr + pv + 1e-8)

    out = torch.istft(stft_m * mask, n_fft=n_fft, hop_length=hop, window=window, length=n_samples)
    return out.numpy().astype(np.float32)


def _load_config_overrides() -> dict:
    """Read optional worker_config.json next to worker.py on every call (live A/B tuning)."""
    cfg_path = Path(__file__).resolve().parent / "worker_config.json"
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logging.warning("Ignoring unreadable worker_config.json: %s", exc)
        return {}


def _slice_range(
    samples: np.ndarray,
    sr: int,
    start_seconds: float | None,
    duration_seconds: float | None,
) -> np.ndarray:
    """Slice (channels, n) to [start, start + duration) at 48 kHz, zero-padding if past ends."""
    channels, total = samples.shape
    start_idx = max(0, int(round((start_seconds or 0.0) * sr)))
    if duration_seconds is not None and duration_seconds > 0:
        want = max(1, int(round(duration_seconds * sr)))
    else:
        want = max(1, total - start_idx)

    out = np.zeros((channels, want), dtype=np.float32)
    if start_idx < total:
        avail = min(want, total - start_idx)
        out[:, :avail] = samples[:, start_idx : start_idx + avail]
    return out


class WarmWorker:
    def __init__(self) -> None:
        self._separator = None
        self._loaded_key: tuple | None = None

    @property
    def loaded(self) -> bool:
        return self._separator is not None

    def _get_separator(self, req: dict):
        backend = req.get("backend", "sam-audio")
        model = req.get("model") or default_model()
        device = req.get("device", "cuda")
        precision = req.get("precision", "fp32")
        stereo_mode = req.get("stereo_mode", "dual")
        prompt = req.get("prompt", "speech")
        chunk_seconds = float(req.get("chunk_seconds", 20.0))
        overlap_seconds = float(req.get("overlap_seconds", 1.0))

        key = (backend, model, device, precision)
        if self._separator is not None and self._loaded_key == key:
            # Update lightweight runtime settings without reloading VRAM weights.
            s = self._separator.settings
            s.prompt = prompt
            s.stereo_mode = stereo_mode
            s.chunk_seconds = chunk_seconds
            s.overlap_seconds = overlap_seconds
            return self._separator

        self.unload()
        settings = SeparationSettings(
            model=model,
            prompt=prompt,
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
            device=device,
            precision=precision,
            stereo_mode=stereo_mode,
        )
        _emit({"type": "progress", "done": 0, "total": 100, "stage": "loading SAM-Audio model"})
        if backend == "test-split":
            from src.audio_separator import TestSplitSeparator

            self._separator = TestSplitSeparator(settings)
        else:
            from src.audio_separator import SamAudioSeparator

            self._separator = SamAudioSeparator(settings)
        self._loaded_key = key
        return self._separator

    def unload(self) -> None:
        if self._separator is not None:
            self._separator = None
            self._loaded_key = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def separate(self, req: dict) -> dict:
        vp.require_tools()
        # Merge live worker_config.json overrides on top of request defaults (unless test-split).
        eff = dict(req)
        if eff.get("backend", "sam-audio") != "test-split":
            eff.update(_load_config_overrides())

        inp = Path(eff["input"]).expanduser()
        if not inp.is_file():
            raise FileNotFoundError(f"Source file not found: {inp}")

        out_dir = Path(eff["output_dir"]).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)

        audio_stream = eff.get("audio_stream")
        if audio_stream is not None:
            audio_stream = int(audio_stream)
        start_seconds = eff.get("start_seconds")
        if start_seconds is not None:
            start_seconds = float(start_seconds)
        duration_seconds = eff.get("duration_seconds")
        if duration_seconds is not None:
            duration_seconds = float(duration_seconds)
        game_track = eff.get("game_track", "residual")
        mask_power = float(eff.get("mask_power", 2.0))
        mask_voices_bias = float(eff.get("mask_voices_bias", 1.5))
        prefix = _safe_prefix(eff.get("stem_prefix") or inp.stem)

        sep = self._get_separator(eff)

        _emit({"type": "progress", "done": 5, "total": 100, "stage": "extracting audio"})
        info = vp.probe(inp)
        stream = vp.select_audio_stream(info, audio_stream)

        with tempfile.TemporaryDirectory(prefix="fc_gas_") as tmp:
            extracted = vp.extract_audio(info, stream, Path(tmp) / "source.wav")

        clip_audio = _slice_range(
            extracted.samples,
            extracted.sample_rate,
            start_seconds,
            duration_seconds,
        )
        total_samples = max(1, clip_audio.shape[1])

        last_pct = 8
        _emit({"type": "progress", "done": last_pct, "total": 100, "stage": "separating audio"})

        def _on_progress(done_samples: int) -> None:
            nonlocal last_pct
            pct = 8 + int(round(87.0 * min(done_samples, total_samples) / total_samples))
            if pct > last_pct:
                last_pct = pct
                _emit({"type": "progress", "done": pct, "total": 100, "stage": "separating audio"})

        target, residual = sep.separate(clip_audio, progress=_on_progress)

        _emit({"type": "progress", "done": 96, "total": 100, "stage": "writing stems"})
        voices = vp.as_stereo(target)
        mix_stereo = vp.as_stereo(clip_audio)
        residual_stereo = vp.as_stereo(residual)
        if game_track == "subtract":
            game = (mix_stereo - voices).astype(np.float32)
        elif game_track == "mask":
            game = _wiener_mask_game(mix_stereo, voices, residual_stereo, power=mask_power, voices_bias=mask_voices_bias)
        else:
            game = residual_stereo

        voices_path, game_path = _unique_stem_paths(out_dir, prefix, game_track)
        _write_wav_atomic(voices_path, voices, extracted.sample_rate)
        _write_wav_atomic(game_path, game, extracted.sample_rate)

        _emit({"type": "progress", "done": 100, "total": 100, "stage": "done"})
        return {
            "type": "result",
            "ok": True,
            "voices": str(voices_path),
            "game": str(game_path),
            "duration_seconds": total_samples / extracted.sample_rate,
            "loaded": self.loaded,
        }


def main() -> int:
    _setup_logging()
    worker = WarmWorker()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "ping":
                _emit({"type": "result", "ok": True, "loaded": worker.loaded})
            elif cmd == "separate":
                _emit(worker.separate(req))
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
