"""Output validation: stream structure, durations, sample-exact audio, sync/drift, reconstruction."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import video_processing as vp

log = logging.getLogger(__name__)

SYNC_TOLERANCE_S = 0.005        # max allowed |lag| between separated sum and source
DRIFT_TOLERANCE_S = 0.005       # max allowed spread of lags across the clip
START_TOLERANCE_S = 0.001       # audio vs video start time in the output container
MIN_CORRELATION = 0.5           # a sync window only counts if the match is this clear


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    fatal: bool = True          # non-fatal checks are reported as warnings


@dataclass
class ValidationReport:
    checks: list[Check] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def add(self, name: str, passed: bool, detail: str, fatal: bool = True) -> None:
        self.checks.append(Check(name, bool(passed), detail, fatal))

    @property
    def ok(self) -> bool:
        return all(c.passed for c in self.checks if c.fatal)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.fatal]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and not c.fatal]

    def to_dict(self) -> dict:
        return {"ok": self.ok, "checks": [asdict(c) for c in self.checks], "metrics": self.metrics}


# --------------------------------------------------------------------------- signal metrics


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=0) if x.ndim == 2 else x


def measure_lag(ref: np.ndarray, sig: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag (samples) at which `sig` best matches `ref`; positive = sig is late.

    Returns (lag, normalised correlation at that lag). Inputs are 1-D, equal length.
    """
    n = min(len(ref), len(sig))
    ref = ref[:n].astype(np.float64) - ref[:n].mean()
    sig = sig[:n].astype(np.float64) - sig[:n].mean()
    denom = np.sqrt(np.dot(ref, ref) * np.dot(sig, sig))
    if denom <= 1e-12:
        return 0, 0.0
    size = 1 << int(np.ceil(np.log2(2 * n)))
    xc = np.fft.irfft(np.fft.rfft(sig, size) * np.conj(np.fft.rfft(ref, size)), size)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([xc[: max_lag + 1], xc[-max_lag:]])
    best = int(np.argmax(vals))
    return int(lags[best]), float(vals[best] / denom)


def sync_profile(ref: np.ndarray, sig: np.ndarray, sr: int, windows: int = 6,
                 window_s: float = 3.0, max_lag_s: float = 0.25) -> list[dict]:
    """Measure lag in several windows spread across the clip (start .. end) to detect offset and drift."""
    ref, sig = to_mono(ref), to_mono(sig)
    n = min(len(ref), len(sig))
    win = min(int(window_s * sr), n)
    if win < sr // 4:
        return []
    starts = np.linspace(0, n - win, num=max(1, min(windows, n // win if n >= win else 1))).astype(int)
    out = []
    for s in starts:
        r, t = ref[s : s + win], sig[s : s + win]
        if np.sqrt(np.mean(r.astype(np.float64) ** 2)) < 1e-4:  # ~ -80 dBFS: silence, skip
            continue
        lag, corr = measure_lag(r, t, int(max_lag_s * sr))
        out.append({"t": round(s / sr, 3), "lag_ms": round(1000 * lag / sr, 3), "corr": round(corr, 4)})
    return out


def db(x: float) -> float:
    return float(10 * np.log10(max(x, 1e-20)))


def reconstruction_metrics(source: np.ndarray, target: np.ndarray, residual: np.ndarray) -> dict:
    """Compare target + residual with the source. SAM-Audio is generative, so expect imperfection."""
    n = min(source.shape[1], target.shape[1], residual.shape[1])
    src = source[:, :n].astype(np.float64)
    if src.shape[0] != target.shape[0]:
        src = np.repeat(src.mean(axis=0, keepdims=True), target.shape[0], axis=0)
    recon = target[:, :n].astype(np.float64) + residual[:, :n]
    err = src - recon
    p_src, p_err = float(np.mean(src**2)), float(np.mean(err**2))
    return {
        "reconstruction_snr_db": round(db(p_src) - db(p_err), 2) if p_src > 0 else None,
        "reconstruction_max_abs_err": round(float(np.max(np.abs(err))) if err.size else 0.0, 5),
        "source_rms_dbfs": round(db(p_src), 2),
        "voices_rms_dbfs": round(db(float(np.mean(target[:, :n].astype(np.float64) ** 2))), 2),
        "game_rms_dbfs": round(db(float(np.mean(residual[:, :n].astype(np.float64) ** 2))), 2),
        "voices_peak": round(float(np.max(np.abs(target))) if target.size else 0.0, 4),
        "game_peak": round(float(np.max(np.abs(residual))) if residual.size else 0.0, 4),
    }


def quantization_step(audio_codec: str) -> float:
    return {"pcm_s16le": 2.0**-15, "pcm_s24le": 2.0**-23, "pcm_f32le": 1e-7}[audio_codec]


# --------------------------------------------------------------------------- output validation


@dataclass
class Expected:
    source: vp.MediaInfo
    video_plan: list[tuple[vp.StreamInfo, list[str]]]
    stems: list[tuple[str, np.ndarray]]      # [(title, (2, n) float32)], in track order
    source_audio: np.ndarray                 # aligned source audio, (channels, n)
    layout: str
    audio_codec: str
    sample_rate: int = vp.TARGET_SAMPLE_RATE


def validate_output(path: Path, exp: Expected) -> ValidationReport:
    rep = ValidationReport()
    sr = exp.sample_rate

    # 1. readable ------------------------------------------------------------------------
    try:
        out = vp.probe(path)
    except vp.MediaError as e:
        rep.add("ffprobe_readable", False, str(e))
        return rep
    rep.add("ffprobe_readable", True, out.summary())

    # 2. video streams preserved -----------------------------------------------------------
    ov = out.video_streams
    rep.add("video_stream_present", len(ov) == len(exp.video_plan),
            f"{len(ov)} video stream(s) in output, {len(exp.video_plan)} expected")
    for k, ((src_s, args), out_s) in enumerate(zip(exp.video_plan, ov, strict=False)):
        copied = "copy" in args
        if copied:
            rep.add(f"video{k}_codec", out_s.codec_name == src_s.codec_name,
                    f"{src_s.codec_name} -> {out_s.codec_name} (stream copy)")
        src_dur = src_s.duration or exp.source.duration
        out_dur = out_s.duration or out.duration
        fps = src_s.avg_frame_rate or 30.0
        tol = max(2.0 / fps, 0.05)
        if src_dur and out_dur:
            rep.add(f"video{k}_duration", abs(src_dur - out_dur) <= tol,
                    f"source {src_dur:.4f}s, output {out_dur:.4f}s (tol {tol:.3f}s)")
        try:
            n_src = vp.count_packets(exp.source.path, src_s.index)
            n_out = vp.count_packets(path, out_s.index)
            rep.metrics[f"video{k}_frames"] = {"source": n_src, "output": n_out}
            if copied:
                rep.add(f"video{k}_frame_count", n_src == n_out, f"source {n_src} packets, output {n_out}")
            else:
                ok = n_src is not None and n_out is not None and abs(n_src - n_out) <= 1
                rep.add(f"video{k}_frame_count", ok, f"source {n_src} frames, re-encoded output {n_out}")
        except vp.MediaError as e:
            rep.add(f"video{k}_frame_count", False, f"could not count frames: {e}")

    # 3. audio structure -------------------------------------------------------------------
    oa = out.audio_streams
    if exp.layout == "streams":
        ok = len(oa) == len(exp.stems) and all(s.channels == 2 for s in oa)
        detail = f"{len(oa)} audio stream(s) with channels {[s.channels for s in oa]}; expected {len(exp.stems)} x stereo"
    else:
        ok = len(oa) == 1 and oa[0].channels == 2 * len(exp.stems)
        detail = f"{len(oa)} audio stream(s) with channels {[s.channels for s in oa]}; expected 1 x {2 * len(exp.stems)}ch"
    rep.add("audio_layout", ok, detail)
    rep.add("audio_sample_rate", all(s.sample_rate == sr for s in oa), f"{[s.sample_rate for s in oa]} Hz")
    rep.add("audio_codec", all(s.codec_name == exp.audio_codec for s in oa), f"{[s.codec_name for s in oa]}")
    if not ok:
        return rep

    # 4. start alignment inside the container ------------------------------------------------
    v0 = (ov[0].start_time or 0.0) if ov else 0.0
    starts = [s.start_time or 0.0 for s in oa]
    rep.add("audio_video_start", all(abs(a - v0) <= START_TOLERANCE_S for a in starts),
            f"video starts {v0:.6f}s, audio {[round(a, 6) for a in starts]}")

    # 5. decoded audio == stems (sample exact up to PCM quantisation) -------------------------
    expected_tracks = [st for _, st in exp.stems] if exp.layout == "streams" else [np.concatenate([st for _, st in exp.stems])]
    n_expected = exp.stems[0][1].shape[1]
    q = quantization_step(exp.audio_codec)
    decoded: list[np.ndarray] = []
    for i, ref in enumerate(expected_tracks):
        try:
            got = vp.decode_audio_stream(path, i)
        except vp.MediaError as e:
            rep.add(f"audio{i}_decode", False, str(e))
            return rep
        decoded.append(got)
        rep.add(f"audio{i}_finite", bool(np.isfinite(got).all()), "no NaN/Inf samples")
        rep.add(f"audio{i}_length", got.shape[1] == n_expected,
                f"{got.shape[1]} samples ({got.shape[1] / sr:.4f}s), expected {n_expected} ({n_expected / sr:.4f}s)")
        m = min(got.shape[1], ref.shape[1])
        clipped = np.clip(ref[:, :m], -1.0, 1.0 - q) if exp.audio_codec != "pcm_f32le" else ref[:, :m]
        diff = float(np.max(np.abs(got[:, :m] - clipped))) if m else 0.0
        rep.add(f"audio{i}_matches_stem", diff <= 1.01 * q,
                f"max |output - stem| = {diff:.3g} (quantisation step {q:.3g})")
        clip_frac = float(np.mean(np.abs(ref) > 1.0))
        if exp.audio_codec != "pcm_f32le":
            rep.add(f"audio{i}_no_clipping", clip_frac == 0.0,
                    f"{clip_frac * 100:.4f}% of samples exceed full scale (clipped by integer PCM)", fatal=False)

    # 6. durations vs source ------------------------------------------------------------------
    src_n = exp.source_audio.shape[1]
    rep.add("audio_duration_vs_source", n_expected == src_n,
            f"stems {n_expected} samples vs aligned source audio {src_n} samples")
    vdur = (ov[0].duration or out.duration) if ov else None
    if vdur:
        diff = n_expected / sr - vdur
        rep.metrics["audio_minus_video_s"] = round(diff, 4)
        rep.add("audio_covers_video", abs(diff) <= 0.1,
                f"audio {n_expected / sr:.3f}s vs video {vdur:.3f}s ({diff:+.3f}s)", fatal=False)

    # 7. sync / drift: separated sum vs the source, measured from the *muxed* file -------------
    if exp.layout == "streams":
        out_sum = decoded[0] + decoded[1]
    else:
        out_sum = decoded[0][0:2] + decoded[0][2:4]
    prof = sync_profile(exp.source_audio, out_sum, sr)
    rep.metrics["sync_profile"] = prof
    good = [p for p in prof if p["corr"] >= MIN_CORRELATION]
    if good:
        lags = [p["lag_ms"] for p in good]
        worst, spread = max(abs(x) for x in lags), max(lags) - min(lags)
        rep.add("sync_offset", worst <= SYNC_TOLERANCE_S * 1000,
                f"lag over {len(good)} windows: {lags} ms (tol {SYNC_TOLERANCE_S * 1000:.0f} ms)")
        rep.add("sync_drift", spread <= DRIFT_TOLERANCE_S * 1000, f"lag spread {spread:.3f} ms")
    else:
        rep.add("sync_offset", False, "inconclusive: no window correlated clearly (silent or heavily altered audio)",
                fatal=False)

    # 8. reconstruction (report, don't fail) ------------------------------------------------------
    stems = dict(exp.stems)
    names = [t for t, _ in exp.stems]
    rm = reconstruction_metrics(exp.source_audio, stems[names[0]], stems[names[1]])
    rep.metrics.update(rm)
    snr = rm["reconstruction_snr_db"]
    rep.add("reconstruction", snr is None or snr >= 3.0,
            f"source vs voices+game SNR {snr} dB (generative model: not expected to be exact)", fatal=False)
    return rep
