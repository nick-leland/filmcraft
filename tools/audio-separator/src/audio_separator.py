"""SAM-Audio wrapper: chunked, stereo-preserving, OOM-resilient text-prompted separation.

Key facts about SAM-Audio that shape this module (verified against the source):
* It runs at 48 kHz and internally *downmixes each input to mono* (`wav.mean(0)`).
  To keep stereo we feed L and R as two batch items and give both the same
  diffusion noise, so the two channels are generated consistently.
* It is a generative (flow-matching) model: `target` and `residual` are decoded
  independently and are not guaranteed to sum to the input exactly.
* Output length is rounded up to the codec hop (1920 samples); we trim back.

The chunking/stitching math lives in pure-numpy functions (`plan_chunks`,
`crossfade_weights`, `stitch`) so it can be unit-tested without a GPU.
"""

from __future__ import annotations

import gc
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

MODEL_ALIASES = {
    "sam-audio-small": "facebook/sam-audio-small",
    "sam-audio-base": "facebook/sam-audio-base",
    "sam-audio-large": "facebook/sam-audio-large",
    "sam-audio-small-tv": "facebook/sam-audio-small-tv",
    "sam-audio-base-tv": "facebook/sam-audio-base-tv",
    "sam-audio-large-tv": "facebook/sam-audio-large-tv",
}
DEFAULT_MODEL = "facebook/sam-audio-base"
PRECISIONS = ("bf16", "fp32")
STEREO_MODES = ("dual", "mono")


class ModelAccessError(RuntimeError):
    """The checkpoint could not be downloaded (gated / not logged in / wrong name)."""


PROJECT_DIR = Path(__file__).resolve().parent.parent
# Folders checked (in order) for a manually downloaded checkpoint when --model isn't given.
LOCAL_MODEL_DIRS = (PROJECT_DIR / "model", PROJECT_DIR.parent / "model")


def find_local_model() -> str | None:
    for d in LOCAL_MODEL_DIRS:
        if (d / "config.json").is_file() and (d / "checkpoint.pt").is_file():
            return str(d)
    return None


def default_model() -> str:
    return find_local_model() or DEFAULT_MODEL


def resolve_model_name(name: str) -> str:
    if Path(name).expanduser().is_dir():
        return str(Path(name).expanduser().resolve())
    return MODEL_ALIASES.get(name, name)


# --------------------------------------------------------------------------- chunk math


def plan_chunks(n: int, chunk: int, overlap: int) -> list[tuple[int, int]]:
    """Split [0, n) into equal-length windows of `chunk` samples, overlapping by >= `overlap`.

    Windows are spread evenly so the last one is never a tiny tail (which would give
    the model too little context). Returns [(start, end), ...] covering [0, n) exactly.
    """
    if n <= 0:
        return []
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    overlap = max(0, min(overlap, chunk // 2))
    if n <= chunk:
        return [(0, n)]
    step = chunk - overlap
    count = math.ceil((n - chunk) / step) + 1
    span = n - chunk
    starts = [round(i * span / (count - 1)) for i in range(count)]
    return [(s, s + chunk) for s in starts]


def _ramp(length: int) -> np.ndarray:
    """Raised-cosine fade-in of `length` samples, strictly positive, ending just below 1."""
    if length <= 0:
        return np.ones(0, np.float64)
    t = (np.arange(length, dtype=np.float64) + 0.5) / length
    return np.sin(0.5 * np.pi * t) ** 2


def crossfade_weights(chunks: list[tuple[int, int]]) -> list[np.ndarray]:
    """Per-chunk weights: fade in over the overlap with the previous window, fade out over the
    overlap with the next. Two neighbouring ramps over the same region sum to exactly 1."""
    weights = []
    for i, (s, e) in enumerate(chunks):
        w = np.ones(e - s, np.float64)
        if i > 0:
            fade_in = max(0, chunks[i - 1][1] - s)
            w[:fade_in] *= _ramp(fade_in)
        if i + 1 < len(chunks):
            fade_out = max(0, e - chunks[i + 1][0])
            if fade_out:
                w[-fade_out:] *= _ramp(fade_out)[::-1]
        weights.append(w)
    return weights


def stitch(pieces: list[np.ndarray], chunks: list[tuple[int, int]], n: int) -> np.ndarray:
    """Overlap-add (channels, len) pieces with crossfades, normalised by the summed weights.

    Normalisation makes the result exact even where three windows overlap, and means a
    signal that every chunk reproduces perfectly is reproduced perfectly by the stitch.
    """
    if not pieces:
        raise ValueError("nothing to stitch")
    channels = pieces[0].shape[0]
    acc = np.zeros((channels, n), np.float64)
    norm = np.zeros(n, np.float64)
    for piece, (s, e), w in zip(pieces, chunks, crossfade_weights(chunks), strict=True):
        if piece.shape != (channels, e - s):
            raise ValueError(f"piece shape {piece.shape} != {(channels, e - s)}")
        acc[:, s:e] += piece * w
        norm[s:e] += w
    if np.any(norm <= 0):
        raise ValueError("chunks do not cover the whole signal")
    return (acc / norm).astype(np.float32)


def separate_chunked(
    audio: np.ndarray,
    run_chunk: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]],
    chunk: int,
    overlap: int,
    min_chunk: int,
    is_oom: Callable[[BaseException], bool],
    on_oom: Callable[[], None] = lambda: None,
    progress: Callable[[int], None] | None = None,
    _seed_base: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate (channels, n) audio chunk by chunk; on OOM, re-split the failing chunk smaller.

    `run_chunk(x, seed)` returns (target, residual) with the same shape as x. Chunks are
    processed sequentially. Only the chunk that ran out of memory is retried; work already
    done is kept. `progress(pos)` receives the input sample position reached so far.
    """
    n = audio.shape[1]
    chunks = plan_chunks(n, chunk, overlap)
    targets, residuals = [], []
    for i, (s, e) in enumerate(chunks):
        x = audio[:, s:e]
        seed = _seed_base * 1000 + i
        try:
            t, r = run_chunk(x, seed)
        except BaseException as exc:  # noqa: BLE001 - re-raised unless it is an OOM
            if not is_oom(exc):
                raise
            on_oom()
            smaller = chunk // 2
            if smaller < min_chunk or e - s <= min_chunk:
                raise MemoryError(
                    f"GPU out of memory even at {(e - s) / 48000:.1f}s chunks; "
                    "use a smaller model or free GPU memory."
                ) from exc
            log.warning("CUDA OOM on a %.1fs chunk; retrying it as %.1fs sub-chunks.",
                        (e - s) / 48000, smaller / 48000)
            t, r = separate_chunked(x, run_chunk, smaller, min(overlap, smaller // 4), min_chunk,
                                    is_oom, on_oom, None, _seed_base=seed + 1)
        targets.append(t)
        residuals.append(r)
        if progress:
            progress(e)
    return stitch(targets, chunks, n), stitch(residuals, chunks, n)


# --------------------------------------------------------------------------- model wrapper


@dataclass
class SeparationSettings:
    model: str = DEFAULT_MODEL
    prompt: str = "people talking"
    chunk_seconds: float = 20.0
    overlap_seconds: float = 1.0
    min_chunk_seconds: float = 2.5
    device: str = "cuda"
    precision: str = "fp32"
    stereo_mode: str = "dual"
    predict_spans: bool = False
    reranking_candidates: int = 1
    seed: int = 0


class TestSplitSeparator:
    """Model-free stand-in for pipeline testing (`--backend test-split`).

    'Voices' = 300-3400 Hz band, 'Game' = everything else, computed per chunk through the
    same chunking/stitching path as the real model. It exercises extraction, stitching,
    muxing, sync and validation end-to-end (reconstruction is exact by construction), so
    the Premiere import can be checked before Hugging Face access is granted.
    It is NOT a speech separator.
    """

    sample_rate = 48_000

    def __init__(self, settings: SeparationSettings):
        self.settings = settings

    @staticmethod
    def _run_chunk(x: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        spec = np.fft.rfft(x, axis=1)
        freqs = np.fft.rfftfreq(x.shape[1], 1 / 48_000)
        band = (freqs >= 300) & (freqs <= 3400)
        target = np.fft.irfft(spec * band, n=x.shape[1], axis=1).astype(np.float32)
        return target, (x - target).astype(np.float32)

    def separate(self, audio: np.ndarray, progress: Callable[[int], None] | None = None):
        s, sr = self.settings, self.sample_rate
        return separate_chunked(audio, self._run_chunk, int(s.chunk_seconds * sr), int(s.overlap_seconds * sr),
                                int(s.min_chunk_seconds * sr), is_oom=lambda e: False, progress=progress)


class SamAudioSeparator:
    """Loads SAM-Audio once and keeps it resident across chunks and files."""

    def __init__(self, settings: SeparationSettings):
        import torch

        self.settings = settings
        self.torch = torch
        self.model_name = resolve_model_name(settings.model)
        if settings.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available to PyTorch. Check the NVIDIA driver and that the CUDA "
                "build of torch is installed (`uv sync`)."
            )
        self.device = torch.device(settings.device)
        self._check_access()
        self._load()

    # -- loading ---------------------------------------------------------------------------

    def _check_access(self) -> None:
        """Fail early with an actionable message instead of a stack trace from deep in HF."""
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
        )

        repo = self.model_name
        if Path(repo).is_dir():
            missing = [f for f in ("config.json", "checkpoint.pt") if not (Path(repo) / f).is_file()]
            if missing:
                raise ModelAccessError(
                    f"Local model folder '{repo}' is missing {', '.join(missing)}. It should contain the "
                    "files from the Hugging Face repo (config.json and checkpoint.pt)."
                )
            return
        try:
            hf_hub_download(repo_id=repo, filename="config.json")
        except GatedRepoError as e:
            raise ModelAccessError(
                f"Access to '{repo}' is gated and this account has not been approved (or you are "
                f"not logged in).\n  1. Request access at https://huggingface.co/{repo}\n"
                "  2. Wait for approval, create a read token at https://huggingface.co/settings/tokens\n"
                "  3. Run `uv run hf auth login` (or set HF_TOKEN) and retry.\n"
                "The model will NOT be swapped for another one automatically."
            ) from e
        except RepositoryNotFoundError as e:
            raise ModelAccessError(
                f"Model repo '{repo}' was not found. Check --model (e.g. facebook/sam-audio-base). "
                "Gated repos also report 'not found' when no token is configured: run `uv run hf auth login`."
            ) from e
        except LocalEntryNotFoundError as e:
            raise ModelAccessError(f"Could not reach Hugging Face to download '{repo}' and it is not cached: {e}") from e
        except HfHubHTTPError as e:
            raise ModelAccessError(f"Hugging Face download of '{repo}' failed: {e}") from e

    def _load(self) -> None:
        torch = self.torch
        from ._compat import ensure_torchcodec

        ensure_torchcodec()
        from sam_audio import SAMAudio, SAMAudioProcessor

        s = self.settings
        # Only build the optional sub-models that will actually run. Each one is a separate
        # (partly gated) download plus VRAM, and none take part in plain text-prompted
        # separation. Their weights are not in checkpoint.pt, so skipping them is lossless.
        overrides: dict = {"visual_ranker": None}             # video prompting is not used
        if s.reranking_candidates <= 1:
            overrides["text_ranker"] = None                   # CLAP + sam-audio-judge
        if not s.predict_spans:
            overrides["span_predictor"] = None                # pe-a-frame-large
        log.info("Loading %s (skipping unused: %s) ...", self.model_name, ", ".join(overrides))
        model_dir = self._model_dir()
        self.processor = SAMAudioProcessor.from_pretrained(model_dir)
        model = self._build_model(SAMAudio, model_dir, overrides)
        self.model = model.eval().to(self.device)
        self.sample_rate = int(self.processor.audio_sampling_rate)
        self.hop = int(self.processor.audio_hop_length)
        # noise tensor width; SAMAudio.proj consumes [noisy, zeros, features] -> 3x this
        self.noise_dim = self.model.proj.in_features // 3
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if self.settings.precision == "bf16":
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
                self._wrap_transformer_bf16()
            else:
                log.warning("bf16 not supported on %s; using fp32.", self.device)
        if self.device.type == "cuda":
            gb = torch.cuda.memory_allocated(self.device) / 2**30
            log.info("Model loaded on %s (%.1f GiB allocated, %s, %d Hz).", torch.cuda.get_device_name(self.device),
                     gb, self.settings.precision, self.sample_rate)

    def _model_dir(self) -> str:
        if Path(self.model_name).is_dir():
            return self.model_name
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id=self.model_name, allow_patterns=["config.json", "checkpoint.pt"])

    def _build_model(self, cls, model_dir: str, overrides: dict):
        """Equivalent of SAMAudio.from_pretrained for a local folder.

        SAM-Audio's own from_pretrained goes through huggingface_hub's ModelHubMixin, whose
        call signature changed in huggingface_hub 1.x (required by transformers 5), so it
        fails with "missing 'proxies' and 'resume_download'". This does the same steps.
        """
        import json

        torch = self.torch
        with open(Path(model_dir) / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
        cfg.update({k: v for k, v in overrides.items() if k in cfg})
        model = cls(cls.config_cls(**cfg))
        state = torch.load(Path(model_dir) / "checkpoint.pt", map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True)  # SAM-Audio skips text/ranker/span keys itself
        del state
        return model

    def _wrap_transformer_bf16(self) -> None:
        """Run only the diffusion transformer under bf16 autocast.

        The DiT is where nearly all compute goes. The DAC-VAE codec (which produces the
        final waveforms) stays in fp32 so bf16 rounding never lands on the output audio.
        """
        torch = self.torch
        transformer = self.model.transformer
        original = transformer.forward

        def forward(*args, **kwargs):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = original(*args, **kwargs)
            return out.float()

        transformer.forward = forward

    # -- inference -------------------------------------------------------------------------

    def _run_chunk(self, x: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Separate one (channels, L) chunk. Channels are batched; all share the same noise."""
        torch = self.torch
        channels, length = x.shape
        audios = [torch.from_numpy(np.ascontiguousarray(x[c : c + 1])) for c in range(channels)]
        batch = self.processor(audios=audios, descriptions=[self.settings.prompt] * channels).to(self.device)

        frames = math.ceil(length / self.hop)
        gen = torch.Generator(device=self.device).manual_seed(self.settings.seed * 1_000_003 + seed)
        noise = torch.randn((1, frames, self.noise_dim), generator=gen, device=self.device)
        noise = noise.expand(channels, -1, -1).contiguous()

        with torch.inference_mode():
            result = self.model.separate(
                batch,
                noise=noise,
                predict_spans=self.settings.predict_spans,
                reranking_candidates=self.settings.reranking_candidates,
            )

        def collect(wavs) -> np.ndarray:
            out = np.zeros((channels, length), np.float32)
            for c, w in enumerate(wavs):
                w = w.float().reshape(-1).cpu().numpy()
                k = min(length, w.shape[0])
                out[c, :k] = w[:k]
                if w.shape[0] < length:
                    log.warning("Model returned %d samples for a %d-sample chunk; zero-padded.", w.shape[0], length)
            return out

        return collect(result.target), collect(result.residual)

    def _is_oom(self, exc: BaseException) -> bool:
        torch = self.torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def _free(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    def separate(self, audio: np.ndarray, progress: Callable[[int], None] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Separate (channels, n) float32 48 kHz audio -> (target, residual), same shape."""
        if audio.ndim != 2:
            raise ValueError("audio must be (channels, samples)")
        s = self.settings
        work = audio
        if s.stereo_mode == "mono" and audio.shape[0] > 1:
            work = audio.mean(axis=0, keepdims=True)
        sr = self.sample_rate
        target, residual = separate_chunked(
            work,
            self._run_chunk,
            chunk=int(round(s.chunk_seconds * sr)),
            overlap=int(round(s.overlap_seconds * sr)),
            min_chunk=int(round(s.min_chunk_seconds * sr)),
            is_oom=self._is_oom,
            on_oom=self._free,
            progress=progress,
        )
        if work.shape[0] != audio.shape[0]:  # mono mode: same stem on both channels
            target = np.repeat(target, audio.shape[0], axis=0)
            residual = np.repeat(residual, audio.shape[0], axis=0)
        if not (np.isfinite(target).all() and np.isfinite(residual).all()):
            raise FloatingPointError("Model produced NaN/Inf samples.")
        return target, residual
