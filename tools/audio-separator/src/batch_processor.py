"""Batch orchestration: discovery, output naming, skip/resume, per-clip pipeline, atomic finalisation."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import time
import traceback
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table

from . import video_processing as vp
from .audio_separator import SeparationSettings
from .manifest import Manifest, fingerprint
from .validation import Expected, ValidationReport, validate_output

log = logging.getLogger(__name__)

TMP_DIR_NAME = ".gas_tmp"
MANIFEST_NAME = "gas_manifest.sqlite"
PARTIAL_SUFFIX = ".partial.mov"


@dataclass
class BatchSettings:
    input_dir: Path
    output_dir: Path
    separation: SeparationSettings = field(default_factory=SeparationSettings)
    overwrite: bool = False
    dry_run: bool = False
    keep_stems: bool = False
    limit: int | None = None
    layout: str = "streams"
    audio_codec: str = "pcm_s24le"
    video_fallback: str = "prores"
    copy_codecs: frozenset[str] = vp.DEFAULT_COPY_CODECS
    audio_stream: int | None = None
    include_original: bool = False
    manifest_path: Path | None = None       # None disables the manifest
    backend: str = "sam-audio"              # or "test-split" (pipeline test, no model)
    game_track: str = "residual"            # or "subtract": game = source - voices

    def snapshot(self) -> dict:
        """Settings that affect the output, recorded in the manifest."""
        d = asdict(self.separation)
        d.update(backend=self.backend, game_track=self.game_track, layout=self.layout, audio_codec=self.audio_codec, video_fallback=self.video_fallback,
                 audio_stream=self.audio_stream, include_original=self.include_original)
        return d


@dataclass
class Job:
    input: Path
    output: Path
    rel: Path


# --------------------------------------------------------------------------- discovery & naming


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def discover_inputs(input_dir: Path, exclude: list[Path] | None = None) -> list[Path]:
    """Recursively find supported videos, sorted for a deterministic order.

    Directories under `exclude` (e.g. an output folder nested inside the input) are
    pruned so outputs are never re-ingested. Hidden files/dirs and macOS '._' files are skipped.
    """
    exclude_resolved = [p.resolve() for p in (exclude or [])]
    found: list[Path] = []
    for root, dirs, files in os.walk(input_dir):
        root_p = Path(root)
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith(".") and (root_p / d).resolve() not in exclude_resolved
            and not any(_is_within(root_p / d, ex) for ex in exclude_resolved)
        )
        for name in sorted(files):
            if name.startswith(".") or name.startswith("._"):
                continue
            if Path(name).suffix.lower() in vp.SUPPORTED_EXTENSIONS:
                found.append(root_p / name)
    return found


def plan_outputs(inputs: list[Path], input_root: Path, output_root: Path) -> list[Job]:
    """Map inputs to `<output_root>/<same relative dir>/<stem>.mov`.

    If two inputs in one folder share a stem (clip.mp4 + clip.mkv) both would map to
    clip.mov; those get the source extension appended (clip_mp4.mov, clip_mkv.mov) so
    nothing is overwritten. Comparison is case-insensitive (Windows/macOS filesystems).
    """
    targets: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for p in inputs:
        rel = p.relative_to(input_root)
        out = output_root / rel.parent / f"{rel.stem}.mov"
        targets[os.path.normcase(str(out)).lower()].append((p, rel))
    jobs = []
    for group in targets.values():
        for p, rel in group:
            if len(group) == 1:
                name = f"{rel.stem}.mov"
            else:
                name = f"{rel.stem}_{rel.suffix.lstrip('.').lower()}.mov"
            jobs.append(Job(p, output_root / rel.parent / name, rel))
    jobs.sort(key=lambda j: str(j.rel).lower())
    return jobs


def check_dirs(input_dir: Path, output_dir: Path) -> list[Path]:
    """Validate the directory pair; returns paths to exclude from scanning."""
    if not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_dir}")
    if input_dir.resolve() == output_dir.resolve():
        raise SystemExit("Output directory must differ from the input directory.")
    if _is_within(input_dir, output_dir):
        raise SystemExit("Input directory must not be inside the output directory.")
    if _is_within(output_dir, input_dir):
        log.warning("Output directory is inside the input tree; it will be excluded from scanning.")
        return [output_dir]
    return []


def skip_reason(job: Job, manifest: Manifest, overwrite: bool) -> str | None:
    """Return why a job can be skipped, or None if it must be processed."""
    if overwrite or not job.output.exists():
        return None
    rec = manifest.get(job.input)
    if rec and rec["status"] == "done" and rec["fingerprint"]:
        try:
            if fingerprint(job.input) != rec["fingerprint"]:
                log.info("Source changed since it was processed; reprocessing %s", job.rel)
                return None
        except OSError:
            pass
        return "already processed"
    # Outputs only ever appear in place after passing validation (atomic rename),
    # so an existing final file is a finished result even without a manifest row.
    return "output exists"


# --------------------------------------------------------------------------- per-clip pipeline


class ClipProcessor:
    def __init__(self, settings: BatchSettings, console: Console):
        self.s = settings
        self.console = console
        self._separator = None

    @property
    def separator(self):
        """Load the model on first use, then keep it resident for every later clip."""
        if self._separator is None:
            if self.s.backend == "test-split":
                from .audio_separator import TestSplitSeparator
                log.warning("Using the 'test-split' backend: a frequency split for pipeline testing, "
                            "NOT speech separation.")
                self._separator = TestSplitSeparator(self.s.separation)
            else:
                from .audio_separator import SamAudioSeparator
                self._separator = SamAudioSeparator(self.s.separation)
        return self._separator

    def tmp_dir_for(self, job: Job) -> Path:
        key = hashlib.sha1(str(job.rel).encode("utf-8")).hexdigest()[:12]
        return self.s.output_dir / TMP_DIR_NAME / key

    def process(self, job: Job, progress: Progress | None = None) -> ValidationReport:
        s = self.s
        tmp = self.tmp_dir_for(job)
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        job.output.parent.mkdir(parents=True, exist_ok=True)
        partial = job.output.parent / f".{job.output.stem}{PARTIAL_SUFFIX}"

        # 1. probe
        info = vp.probe(job.input)
        log.info("Probe: %s", info.summary())
        audio = vp.select_audio_stream(info, s.audio_stream)
        if len(info.audio_streams) > 1:
            log.info("Using audio stream %d of %d (see --audio-stream).",
                     info.audio_streams.index(audio), len(info.audio_streams))
        plan = vp.video_plan(info, s.copy_codecs, s.video_fallback)
        for st, args in plan:
            if "copy" not in args:
                log.warning("Video codec '%s' can't be stream-copied into MOV; re-encoding with '%s'.",
                            st.codec_name, s.video_fallback)

        # 2-3. extract + align
        src = vp.extract_audio(info, audio, tmp / "source.wav")
        n = src.n_samples
        log.info("Audio: %d ch, %.2fs (%d samples @ %d Hz)", src.samples.shape[0], n / src.sample_rate, n, src.sample_rate)

        # 4. separate
        task = progress.add_task(f"  separating {job.rel.name}", total=n) if progress else None
        try:
            target, residual = self.separator.separate(
                src.samples, progress=(lambda pos: progress.update(task, completed=pos)) if progress else None)
        finally:
            if progress and task is not None:
                progress.remove_task(task)

        # 5-7. temporary WAVs at 48 kHz, stereo, aligned to the video start
        voices = vp.as_stereo(target)
        if s.game_track == "subtract":
            # Game = original mix minus the separated speech. Keeps the game audio's original
            # waveform (the model's residual is re-synthesised through its codec, which cannot
            # reproduce noisy game sounds sample-accurately). Voices + Game == source exactly.
            game = (vp.as_stereo(src.samples) - voices).astype(np.float32)
        else:
            game = vp.as_stereo(residual)
        stems = [("Voices", voices), ("Game", game)]
        if s.include_original:
            stems.append(("Original", vp.as_stereo(src.samples)))
        tracks = []
        for title, data in stems:
            wav = tmp / f"{title.lower()}.wav"
            vp.write_wav(wav, data)
            tracks.append(vp.AudioTrack(title, wav))

        # 8. package
        vp.mux_premiere_mov(info, plan, tracks, partial, layout=s.layout, audio_codec=s.audio_codec)

        # 9. validate
        report = validate_output(partial, Expected(
            source=info, video_plan=plan, stems=stems, source_audio=src.samples,
            layout=s.layout, audio_codec=s.audio_codec))
        report.metrics["av_offset_samples"] = src.offset_samples
        if not report.ok:
            raise ValidationFailed(report)

        # 10. finalise atomically, then clean up
        os.replace(partial, job.output)
        if s.keep_stems:
            stem_dir = job.output.parent / f"{job.output.stem}_stems"
            stem_dir.mkdir(exist_ok=True)
            for t in tracks:
                shutil.move(str(t.wav), stem_dir / t.wav.name)
            shutil.move(str(tmp / "source.wav"), stem_dir / "source_aligned.wav")
        shutil.rmtree(tmp, ignore_errors=True)
        _cleanup_empty(tmp.parent)
        return report


class ValidationFailed(RuntimeError):
    def __init__(self, report: ValidationReport):
        self.report = report
        msgs = "; ".join(f"{c.name}: {c.detail}" for c in report.failures)
        super().__init__(f"Output validation failed: {msgs}")


def _cleanup_empty(d: Path) -> None:
    try:
        d.rmdir()
    except OSError:
        pass


# --------------------------------------------------------------------------- batch driver


def print_plan(console: Console, jobs: list[Job], manifest: Manifest, s: BatchSettings) -> None:
    table = Table(title="Processing plan (dry run)", show_lines=False)
    for col in ("#", "Input", "Output", "Action", "Video", "Audio"):
        table.add_column(col, overflow="fold")
    for i, job in enumerate(jobs, 1):
        reason = skip_reason(job, manifest, s.overwrite)
        action = f"skip ({reason})" if reason else "process"
        try:
            info = vp.probe(job.input)
            vplan = vp.video_plan(info, s.copy_codecs, s.video_fallback)
            video = ", ".join(f"{st.codec_name}->{'copy' if 'copy' in a else s.video_fallback}" for st, a in vplan)
            a = vp.select_audio_stream(info, s.audio_stream)
            audio = f"{a.codec_name} {a.channels}ch {a.sample_rate}Hz, {info.duration or 0:.1f}s"
            off = vp.av_start_offset(info, a)
            if abs(off) > 1e-4:
                audio += f", offset {off:+.3f}s"
        except vp.MediaError as e:
            video, audio, action = "?", str(e).splitlines()[0], "will fail"
        table.add_row(str(i), str(job.rel), str(job.output.relative_to(s.output_dir)), action, video, audio)
    console.print(table)
    console.print(f"Model: {s.separation.model} | prompt: '{s.separation.prompt}' | chunks "
                  f"{s.separation.chunk_seconds}s / overlap {s.separation.overlap_seconds}s | "
                  f"layout: {s.layout} ({s.audio_codec})")


def run_batch(s: BatchSettings, console: Console | None = None) -> int:
    """Process the library. Returns a process exit code (0 = no failures)."""
    console = console or Console()
    vp.require_tools()
    exclude = check_dirs(s.input_dir, s.output_dir)
    inputs = discover_inputs(s.input_dir, exclude)
    jobs = plan_outputs(inputs, s.input_dir, s.output_dir)
    console.print(f"Found {len(jobs)} video file(s) under {s.input_dir}")

    manifest = Manifest(None if s.dry_run else s.manifest_path)
    try:
        if s.dry_run:
            if s.manifest_path and s.manifest_path.exists():
                manifest = Manifest(s.manifest_path)  # read-only use for skip decisions
            shown = jobs if s.limit is None else _limited(jobs, manifest, s)
            print_plan(console, shown, manifest, s)
            return 0

        todo, skipped = [], 0
        for job in jobs:
            reason = skip_reason(job, manifest, s.overwrite)
            if reason:
                skipped += 1
                log.debug("skip %s (%s)", job.rel, reason)
            else:
                todo.append(job)
        if s.limit is not None:
            todo = todo[: s.limit]
        console.print(f"{len(todo)} to process, {skipped} already done" +
                      (f" (limited to {s.limit})" if s.limit is not None else ""))
        if not todo:
            return 0

        proc = ClipProcessor(s, console)
        done, failed = 0, []
        columns = (TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(),
                   TimeElapsedColumn(), TimeRemainingColumn())
        with Progress(*columns, console=console, transient=False) as progress:
            overall = progress.add_task("clips", total=len(todo))
            for job in todo:
                progress.update(overall, description=f"[bold]{job.rel}")
                t0 = time.time()
                try:
                    fp = fingerprint(job.input)
                    manifest.start(job.input, job.output, fp, s.snapshot())
                    report = proc.process(job, progress)
                    manifest.finish(job.input, "done", time.time() - t0, validation=report.to_dict())
                    done += 1
                    m = report.metrics
                    warn = "; ".join(c.detail for c in report.warnings)
                    console.print(
                        f"[green]OK[/] {job.rel} -> {job.output.relative_to(s.output_dir)} "
                        f"({time.time() - t0:.1f}s, recon SNR {m.get('reconstruction_snr_db')} dB)"
                        + (f"\n   [yellow]warning:[/] {warn}" if warn else ""))
                except KeyboardInterrupt:
                    manifest.finish(job.input, "failed", time.time() - t0, error="interrupted")
                    _remove_partial(job)
                    raise
                except Exception as e:  # noqa: BLE001 - one bad clip must not stop the batch
                    from .audio_separator import ModelAccessError
                    if isinstance(e, ModelAccessError):
                        manifest.finish(job.input, "failed", time.time() - t0, error=str(e))
                        console.print(f"[red]Model unavailable:[/] {e}")
                        return 2  # every clip would fail the same way
                    validation = e.report.to_dict() if isinstance(e, ValidationFailed) else None
                    manifest.finish(job.input, "failed", time.time() - t0, error=str(e), validation=validation)
                    _remove_partial(job)
                    failed.append((job, e))
                    log.debug("traceback for %s:\n%s", job.rel, traceback.format_exc())
                    console.print(f"[red]FAILED[/] {job.rel}: {e}\n   temp files kept in {proc.tmp_dir_for(job)}")
                progress.advance(overall)

        console.print(f"\nDone: {done} processed, {skipped} skipped, {len(failed)} failed.")
        for job, e in failed:
            console.print(f"  [red]x[/] {job.rel}: {str(e).splitlines()[0]}")
        return 1 if failed else 0
    finally:
        manifest.close()


def _limited(jobs: list[Job], manifest: Manifest, s: BatchSettings) -> list[Job]:
    out = []
    for j in jobs:
        if skip_reason(j, manifest, s.overwrite) is None:
            out.append(j)
        if len(out) >= (s.limit or 0):
            break
    return out


def _remove_partial(job: Job) -> None:
    partial = job.output.parent / f".{job.output.stem}{PARTIAL_SUFFIX}"
    try:
        partial.unlink(missing_ok=True)
    except OSError:
        pass
