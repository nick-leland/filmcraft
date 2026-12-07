"""FFprobe / FFmpeg helpers: probing, audio extraction and Premiere-ready muxing.

Timeline convention used throughout the project
-----------------------------------------------
All audio arrays handled in Python are aligned to the *primary video stream's
start time*: sample 0 of every stem corresponds to the first presented video
frame. Extraction pads or trims the decoded source audio by the measured
audio/video start offset, and muxing places the stems at the video's start.
This keeps speech, game audio and picture locked together without relying on
MOV edit lists, which Premiere handles inconsistently.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf

log = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 48_000
SUPPORTED_EXTENSIONS = frozenset({".mp4", ".m4v", ".mkv", ".mov", ".webm"})

# Video codecs that can be stream-copied into QuickTime MOV and that Premiere Pro
# imports reliably. Anything else is re-encoded with the configured fallback.
DEFAULT_COPY_CODECS = frozenset({"h264", "hevc", "prores", "dnxhd", "mjpeg"})

# Fallback encoders, used only when a source video codec cannot be stream-copied.
VIDEO_FALLBACKS: dict[str, list[str]] = {
    # ProRes 422 HQ: visually lossless, native to Premiere, large files.
    "prores": ["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-pix_fmt", "yuv422p10le"],
    # High-quality H.264 (CPU). Much smaller, still a good editing codec.
    "h264": ["-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p"],
    # NVENC H.264 / HEVC on the GPU: fast, near-transparent at these settings.
    "h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p7", "-rc", "vbr", "-cq", "16", "-b:v", "0", "-pix_fmt", "yuv420p"],
    "hevc_nvenc": ["-c:v", "hevc_nvenc", "-preset", "p7", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-tag:v", "hvc1"],
}

AUDIO_CODECS = ("pcm_s24le", "pcm_s16le", "pcm_f32le")
AUDIO_LAYOUTS = ("streams", "quad")


class MediaError(RuntimeError):
    """A probe/extract/mux step failed. The message is meant for the user."""


# --------------------------------------------------------------------------- tools


def require_tools() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise MediaError(
            f"Required tool(s) not found on PATH: {', '.join(missing)}. "
            "Install FFmpeg (e.g. `winget install Gyan.FFmpeg`) and reopen the terminal."
        )


def _run(cmd: Sequence[str], what: str) -> subprocess.CompletedProcess:
    log.debug("run: %s", subprocess.list2cmdline(cmd))
    proc = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        tail = "\n".join(err.splitlines()[-15:])
        raise MediaError(f"{what} failed (exit {proc.returncode}):\n{tail}")
    return proc


# --------------------------------------------------------------------------- probing


def _float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _parse_rate(v: str | None) -> float | None:
    if not v or v in ("0/0", "0/1"):
        return None
    if "/" in v:
        num, den = v.split("/", 1)
        try:
            return float(num) / float(den) if float(den) else None
        except ValueError:
            return None
    return _float(v)


def _tag_duration(tags: dict) -> float | None:
    # MKV stores per-stream durations as a tag like "00:01:02.345000000".
    for key, val in (tags or {}).items():
        if key.upper() == "DURATION" and isinstance(val, str):
            try:
                h, m, s = val.split(":")
                return int(h) * 3600 + int(m) * 60 + float(s)
            except ValueError:
                return None
    return None


@dataclass
class StreamInfo:
    index: int
    codec_type: str
    codec_name: str
    start_time: float | None
    duration: float | None
    time_base: str | None = None
    # video
    width: int | None = None
    height: int | None = None
    pix_fmt: str | None = None
    avg_frame_rate: float | None = None
    nb_frames: int | None = None
    attached_pic: bool = False
    # audio
    sample_rate: int | None = None
    channels: int | None = None
    channel_layout: str | None = None
    sample_fmt: str | None = None
    tags: dict = field(default_factory=dict)

    @classmethod
    def from_ffprobe(cls, s: dict) -> "StreamInfo":
        disp = s.get("disposition") or {}
        nb = s.get("nb_frames")
        return cls(
            index=int(s["index"]),
            codec_type=s.get("codec_type", ""),
            codec_name=s.get("codec_name", "unknown"),
            start_time=_float(s.get("start_time")),
            duration=_float(s.get("duration")) or _tag_duration(s.get("tags", {})),
            time_base=s.get("time_base"),
            width=s.get("width"),
            height=s.get("height"),
            pix_fmt=s.get("pix_fmt"),
            avg_frame_rate=_parse_rate(s.get("avg_frame_rate")),
            nb_frames=int(nb) if str(nb or "").isdigit() else None,
            attached_pic=bool(disp.get("attached_pic")),
            sample_rate=int(s["sample_rate"]) if s.get("sample_rate") else None,
            channels=s.get("channels"),
            channel_layout=s.get("channel_layout"),
            sample_fmt=s.get("sample_fmt"),
            tags=s.get("tags") or {},
        )


@dataclass
class MediaInfo:
    path: Path
    format_name: str
    duration: float | None
    start_time: float | None
    streams: list[StreamInfo]

    @property
    def video_streams(self) -> list[StreamInfo]:
        """Real video streams (cover art / attached pictures excluded)."""
        return [s for s in self.streams if s.codec_type == "video" and not s.attached_pic]

    @property
    def audio_streams(self) -> list[StreamInfo]:
        return [s for s in self.streams if s.codec_type == "audio"]

    @property
    def primary_video(self) -> StreamInfo | None:
        v = self.video_streams
        return v[0] if v else None

    def summary(self) -> str:
        parts = [f"{self.format_name}, {self.duration or 0:.2f}s"]
        for s in self.video_streams:
            fps = f"{s.avg_frame_rate:.3f}fps" if s.avg_frame_rate else "?fps"
            parts.append(f"v#{s.index} {s.codec_name} {s.width}x{s.height} {fps} start={s.start_time}")
        for s in self.audio_streams:
            parts.append(
                f"a#{s.index} {s.codec_name} {s.sample_rate}Hz {s.channels}ch "
                f"{s.channel_layout or ''} start={s.start_time}".replace("  ", " ")
            )
        return " | ".join(parts)


def probe(path: Path) -> MediaInfo:
    proc = _run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        f"ffprobe of '{path}'",
    )
    try:
        data = json.loads(proc.stdout.decode("utf-8", "replace"))
    except json.JSONDecodeError as e:
        raise MediaError(f"ffprobe returned unreadable output for '{path}': {e}") from e
    fmt = data.get("format") or {}
    streams = [StreamInfo.from_ffprobe(s) for s in data.get("streams", [])]
    return MediaInfo(
        path=Path(path),
        format_name=fmt.get("format_name", "unknown"),
        duration=_float(fmt.get("duration")),
        start_time=_float(fmt.get("start_time")),
        streams=streams,
    )


def count_packets(path: Path, stream_index: int) -> int | None:
    """Count packets of one stream without decoding (fast frame count for copied video)."""
    proc = _run(
        ["ffprobe", "-v", "error", "-select_streams", str(stream_index), "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        f"packet count of '{path}'",
    )
    txt = proc.stdout.decode().strip().split(",")[0]
    return int(txt) if txt.isdigit() else None


def select_audio_stream(info: MediaInfo, audio_stream: int | None) -> StreamInfo:
    streams = info.audio_streams
    if not streams:
        raise MediaError(f"'{info.path.name}' has no audio stream; nothing to separate.")
    if audio_stream is None:
        return streams[0]
    if not 0 <= audio_stream < len(streams):
        raise MediaError(
            f"--audio-stream {audio_stream} requested but '{info.path.name}' has "
            f"{len(streams)} audio stream(s) (0-{len(streams) - 1})."
        )
    return streams[audio_stream]


def video_plan(info: MediaInfo, copy_codecs: frozenset[str], fallback: str) -> list[tuple[StreamInfo, list[str]]]:
    """For each video stream decide stream copy or fallback encode. Returns ffmpeg codec args per stream."""
    if not info.video_streams:
        raise MediaError(f"'{info.path.name}' has no video stream.")
    plan = []
    for s in info.video_streams:
        if s.codec_name in copy_codecs:
            args = ["-c:v", "copy"]
            if s.codec_name == "hevc":
                args += ["-tag:v", "hvc1"]  # QuickTime/Premiere-friendly HEVC tag
            plan.append((s, args))
        elif fallback == "none":
            raise MediaError(
                f"Video codec '{s.codec_name}' (stream #{s.index}) cannot be stream-copied into MOV "
                "and --video-fallback is 'none'. Choose a fallback encoder (e.g. --video-fallback prores)."
            )
        else:
            plan.append((s, list(VIDEO_FALLBACKS[fallback])))
    return plan


# --------------------------------------------------------------------------- extraction


@dataclass
class ExtractedAudio:
    samples: np.ndarray        # float32, shape (channels, n), aligned to video start
    sample_rate: int
    offset_samples: int        # samples padded (+) / trimmed (-) at the start for alignment
    source_channels: int
    downmixed: bool

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[1])


def av_start_offset(info: MediaInfo, audio: StreamInfo) -> float:
    """Seconds by which the audio starts after the primary video (negative = before)."""
    video = info.primary_video
    a0 = audio.start_time if audio.start_time is not None else (info.start_time or 0.0)
    v0 = video.start_time if video and video.start_time is not None else (info.start_time or 0.0)
    return a0 - v0


def extract_audio(info: MediaInfo, audio: StreamInfo, wav_path: Path) -> ExtractedAudio:
    """Decode one audio stream to 48 kHz float WAV, aligned to the video start.

    * aresample async=1 fills timestamp gaps (dropped packets are common in game
      recordings) so the sample clock never drifts from the stream timestamps.
    * Decoder priming / encoder delay is removed by FFmpeg's decoders (edit lists,
      skip_samples, Opus pre-skip), so sample 0 is the true first audio sample.
    * Stereo is preserved; mono stays mono; >2 channels are downmixed to stereo
      because the separation model and the output layout are stereo.
    """
    ch = audio.channels or 2
    downmix = ch > 2
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(info.path),
           "-map", f"0:{audio.index}", "-vn", "-sn", "-dn",
           "-af", f"aresample={TARGET_SAMPLE_RATE}:async=1:resampler=soxr:precision=28",
           "-c:a", "pcm_f32le"]
    if downmix:
        cmd += ["-ac", "2"]
    cmd += [str(wav_path)]
    _run(cmd, f"audio extraction from '{info.path.name}'")

    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if sr != TARGET_SAMPLE_RATE:
        raise MediaError(f"Extracted audio has unexpected rate {sr} Hz")
    samples = np.ascontiguousarray(data.T)

    offset = int(round(av_start_offset(info, audio) * TARGET_SAMPLE_RATE))
    if offset > 0:
        samples = np.concatenate([np.zeros((samples.shape[0], offset), np.float32), samples], axis=1)
    elif offset < 0:
        samples = samples[:, -offset:]
    if offset:
        log.info("Audio starts %+.4fs relative to video; aligned by %+d samples", offset / TARGET_SAMPLE_RATE, offset)
    if downmix:
        log.warning("Source audio has %d channels; downmixed to stereo for separation.", ch)
    return ExtractedAudio(samples, TARGET_SAMPLE_RATE, offset, ch, downmix)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
    """Write (channels, n) float32 as 32-bit float WAV (lossless intermediate)."""
    sf.write(str(path), np.ascontiguousarray(samples.T), sample_rate, subtype="FLOAT")


def as_stereo(samples: np.ndarray) -> np.ndarray:
    if samples.shape[0] == 2:
        return samples
    if samples.shape[0] == 1:
        return np.repeat(samples, 2, axis=0)
    raise ValueError(f"expected 1 or 2 channels, got {samples.shape[0]}")


# --------------------------------------------------------------------------- muxing


@dataclass
class AudioTrack:
    title: str
    wav: Path


def _per_video_stream(args: list[str], k: int) -> list[str]:
    """Scope encoder options ('-c:v', '-preset', ...) to the k-th output video stream ('-c:v:k')."""
    out = []
    for i, a in enumerate(args):
        is_opt = a.startswith("-") and i % 2 == 0
        out.append(f"{a.removesuffix(':v')}:v:{k}" if is_opt else a)
    return out


def mux_premiere_mov(
    info: MediaInfo,
    video_args: list[tuple[StreamInfo, list[str]]],
    tracks: list[AudioTrack],
    out_path: Path,
    layout: str = "streams",
    audio_codec: str = "pcm_s24le",
) -> list[str]:
    """Package the original video with separated stereo tracks into a QuickTime MOV.

    layout="streams": one stereo PCM track per stem (Audio 1 = Voices, Audio 2 = Game).
                      Premiere imports each MOV audio track as its own stereo clip channel.
    layout="quad":    one 4-channel PCM track (Voices L/R, Game L/R) for workflows that
                      want a single track; set Modify > Audio Channels to 2 stereo clips.

    Stem WAVs are offset to the primary video's start so both begin together.
    Returns the command that was run (for logging/manifest).
    """
    if layout not in AUDIO_LAYOUTS:
        raise ValueError(f"unknown layout {layout}")
    if audio_codec not in AUDIO_CODECS:
        raise ValueError(f"unknown audio codec {audio_codec}")

    video = info.primary_video
    # FFmpeg shifts each input so the file's earliest timestamp (often an audio
    # stream we don't map) lands at 0, which would leave the video starting late.
    # Shift the source back by that gap so the video starts at exactly 0, matching
    # the stems (whose sample 0 is the first video frame). Both copy and re-encode
    # then produce a zero-based timeline with no leading empty edits.
    v_rel = (video.start_time or 0.0) - (info.start_time or 0.0) if video else 0.0
    v_rel = max(0.0, v_rel)

    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error"]
    if v_rel > 0:
        cmd += ["-itsoffset", f"{-v_rel:.6f}"]
    cmd += ["-i", str(info.path)]
    for t in tracks:
        cmd += ["-i", str(t.wav)]

    # video first (output stream 0), then audio tracks in order
    for s, _ in video_args:
        cmd += ["-map", f"0:{s.index}"]

    filter_args: list[str] = []
    if layout == "streams":
        for i, _ in enumerate(tracks, start=1):
            cmd += ["-map", f"{i}:a:0"]
    else:
        if len(tracks) != 2:
            raise ValueError("quad layout needs exactly two stereo tracks")
        # explicit 1:1 channel routing (no remixing): Voices L/R -> ch1/2, Game L/R -> ch3/4
        filter_args = ["-filter_complex",
                       "[1:a:0][2:a:0]join=inputs=2:channel_layout=quad:map=0.0-FL|0.1-FR|1.0-BL|1.1-BR[aq]"]
        cmd += filter_args + ["-map", "[aq]"]

    # codec settings per output stream
    n_audio = len(tracks) if layout == "streams" else 1
    cmd += ["-c:a", audio_codec]
    for k, (_, args) in enumerate(video_args):
        cmd += _per_video_stream(args, k)

    # track names: Premiere shows these in the Project panel metadata
    if layout == "streams":
        for i, t in enumerate(tracks):
            cmd += [f"-metadata:s:a:{i}", f"title={t.title}", f"-metadata:s:a:{i}", f"handler_name={t.title}"]
        cmd += ["-disposition:a:0", "default"] + sum(
            ([f"-disposition:a:{i}", "0"] for i in range(1, n_audio)), []
        )
    else:
        title = " + ".join(f"{t.title} L/R" for t in tracks)
        cmd += ["-metadata:s:a:0", f"title={title}", "-metadata:s:a:0", f"handler_name={title}"]

    cmd += ["-map_metadata", "0", "-map_chapters", "-1", "-fps_mode", "passthrough",
            "-f", "mov", str(out_path)]
    _run(cmd, f"muxing '{out_path.name}'")
    return cmd


def decode_audio_stream(path: Path, audio_index: int) -> np.ndarray:
    """Decode the n-th audio stream of a file to float32 (channels, n) at its native rate."""
    info = probe(path)
    streams = info.audio_streams
    s = streams[audio_index]
    proc = _run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", f"0:{s.index}",
         "-f", "f32le", "-c:a", "pcm_f32le", "-"],
        f"decoding audio stream {audio_index} of '{path.name}'",
    )
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    ch = s.channels or 1
    return data.reshape(-1, ch).T.copy()
