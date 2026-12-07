"""Batch gameplay audio separation -> Premiere Pro-ready MOV files.

    uv run python main.py --input "D:/clips" --output "D:/processed" --limit 1
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

from src import video_processing as vp
from src.audio_separator import PRECISIONS, STEREO_MODES, SeparationSettings, default_model
from src.batch_processor import MANIFEST_NAME, BatchSettings, run_batch


def positive_float(v: str) -> float:
    f = float(v)
    if f <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return f


def non_negative_float(v: str) -> float:
    f = float(v)
    if f < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return f


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Separate voice chat from game audio in a folder of clips and write Premiere-ready MOVs "
                    "(original video + 'Voices' and 'Game' stereo tracks).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    io = p.add_argument_group("input / output")
    io.add_argument("--input", required=True, type=Path, help="Input directory (scanned recursively)")
    io.add_argument("--output", required=True, type=Path, help="Output directory (mirrors the input tree)")
    io.add_argument("--overwrite", action="store_true", help="Replace existing processed outputs")
    io.add_argument("--dry-run", action="store_true", help="Print the intended processing plan and exit")
    io.add_argument("--keep-stems", action="store_true",
                    help="Keep intermediate WAVs in '<clip>_stems/' next to each output")
    io.add_argument("--limit", type=int, default=None, help="Maximum number of clips to process (try 1 first)")
    io.add_argument("--manifest", type=Path, default=None,
                    help=f"SQLite manifest path (default: <output>/{MANIFEST_NAME})")
    io.add_argument("--no-manifest", action="store_true", help="Don't record a batch manifest")

    sep = p.add_argument_group("separation")
    sep.add_argument("--model", default=default_model(),
                     help="SAM-Audio checkpoint: a local folder with config.json + checkpoint.pt (auto-detected in ./model or ../model) or a HF repo id")
    sep.add_argument("--prompt", default="people talking", help="Text description of the sound to isolate")
    sep.add_argument("--chunk-seconds", type=positive_float, default=20.0, help="Inference window length")
    sep.add_argument("--overlap-seconds", type=non_negative_float, default=1.0,
                     help="Crossfaded overlap between windows")
    sep.add_argument("--min-chunk-seconds", type=positive_float, default=2.5,
                     help="Smallest window tried when recovering from CUDA out-of-memory")
    sep.add_argument("--device", default="cuda", help="Torch device, e.g. cuda, cuda:1")
    sep.add_argument("--precision", choices=PRECISIONS, default="fp32",
                     help="fp32 (TF32 matmuls) = default; bf16 = diffusion transformer in bfloat16 "
                          "(measured: no speedup on RTX 5090, same quality)")
    sep.add_argument("--game-track", choices=("residual", "subtract"), default="residual",
                     help="residual = SAM-Audio's residual output; subtract = original mix minus Voices "
                          "(keeps original game waveform; measured better on test material)")
    sep.add_argument("--stereo-mode", choices=STEREO_MODES, default="dual",
                     help="dual = separate L and R (keeps stereo, ~2x compute); mono = separate the downmix")
    sep.add_argument("--predict-spans", action="store_true",
                     help="SAM-Audio span prediction (better quality, slower)")
    sep.add_argument("--reranking-candidates", type=int, default=1,
                     help="Generate N candidates per chunk and keep the best (slower, more VRAM)")
    sep.add_argument("--seed", type=int, default=0, help="Seed for reproducible separation")
    sep.add_argument("--backend", choices=("sam-audio", "test-split"), default="sam-audio",
                     help="test-split = model-free frequency split for testing the pipeline/Premiere import")

    out = p.add_argument_group("output format")
    out.add_argument("--layout", choices=vp.AUDIO_LAYOUTS, default="streams",
                     help="streams = separate stereo tracks (Voices, Game); quad = one 4-channel track")
    out.add_argument("--audio-codec", choices=vp.AUDIO_CODECS, default="pcm_s24le", help="PCM format")
    out.add_argument("--include-original", action="store_true",
                     help="Add the original mixed audio as a third stereo track (streams layout only)")
    out.add_argument("--audio-stream", type=int, default=None,
                     help="Which source audio stream to separate (0-based; default: first)")
    out.add_argument("--video-fallback", choices=[*vp.VIDEO_FALLBACKS, "none"], default="prores",
                     help="Encoder used only when the source video codec can't be copied into MOV")
    out.add_argument("--copy-codecs", default=",".join(sorted(vp.DEFAULT_COPY_CODECS)),
                     help="Video codecs to stream-copy (comma separated)")

    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return p


def setup_logging(console: Console, verbose: bool, log_file: Path | None) -> None:
    handlers: list[logging.Handler] = [RichHandler(console=console, show_path=False, markup=False)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        fh.setLevel(logging.DEBUG)
        handlers.append(fh)
    quiet = ("xformers", "httpx", "httpcore", "urllib3", "huggingface_hub", "filelock", "PIL", "matplotlib", "numba", "fsspec")

    class _ThirdPartyFilter(logging.Filter):
        # level-based silencing gets undone by libraries that configure their own
        # loggers on import (huggingface_hub -> httpx), so filter at the handler
        def filter(self, record: logging.LogRecord) -> bool:
            if record.name.startswith("xformers"):  # optional-kernel notices (no Triton on Windows)
                return record.levelno >= logging.ERROR
            return record.levelno >= logging.WARNING or not record.name.startswith(quiet)

    for h in handlers:
        h.addFilter(_ThirdPartyFilter())
    logging.basicConfig(level=logging.DEBUG, handlers=handlers, format="%(message)s", force=True)
    handlers[0].setLevel(logging.DEBUG if verbose else logging.INFO)
    # third-party packages in the SAM-Audio stack emit a lot of import-time warnings
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module=r"(imagebind|torchvision|pytorchvideo|timm|transformers).*")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    console = Console()
    if args.layout == "quad" and args.include_original:
        console.print("[red]--include-original requires --layout streams[/]")
        return 2
    if args.overlap_seconds * 2 > args.chunk_seconds:
        console.print("[red]--overlap-seconds must be at most half of --chunk-seconds[/]")
        return 2
    if args.limit is not None and args.limit < 1:
        console.print("[red]--limit must be >= 1[/]")
        return 2

    input_dir, output_dir = args.input.expanduser(), args.output.expanduser()
    setup_logging(console, args.verbose, None if args.dry_run else output_dir / "gas.log")

    settings = BatchSettings(
        input_dir=input_dir,
        output_dir=output_dir,
        separation=SeparationSettings(
            model=args.model, prompt=args.prompt, chunk_seconds=args.chunk_seconds,
            overlap_seconds=args.overlap_seconds, min_chunk_seconds=args.min_chunk_seconds,
            device=args.device, precision=args.precision, stereo_mode=args.stereo_mode,
            predict_spans=args.predict_spans, reranking_candidates=args.reranking_candidates, seed=args.seed,
        ),
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        keep_stems=args.keep_stems,
        limit=args.limit,
        layout=args.layout,
        audio_codec=args.audio_codec,
        video_fallback=args.video_fallback,
        copy_codecs=frozenset(c.strip() for c in args.copy_codecs.split(",") if c.strip()),
        audio_stream=args.audio_stream,
        include_original=args.include_original,
        manifest_path=None if args.no_manifest else (args.manifest or output_dir / MANIFEST_NAME),
        backend=args.backend,
        game_track=args.game_track,
    )
    try:
        return run_batch(settings, console)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted. Finished clips are kept; rerun the same command to resume.[/]")
        return 130
    except vp.MediaError as e:
        console.print(f"[red]{e}[/]")
        return 2


if __name__ == "__main__":
    sys.exit(main())
