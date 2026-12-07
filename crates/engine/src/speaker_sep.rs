//! Clip ▸ Separate Individual Speakers (pyannote warm worker integration).
//!
//! Spawns a persistent local Python worker (`speaker-separator/worker.py`) on first use
//! running `pyannote/speech-separation-ami-1.0` with 48 kHz hybrid pass-through so each
//! individual speaker talking on an audio clip (including overlapping Discord crosstalk)
//! is placed onto its own dedicated audio track (`Speaker 1`, `Speaker 2`, …) in one Undo step.
//!
//! Command: `clip.separateSpeakers` (unloaded alongside SAM-Audio by `clip.unloadAudioSeparator`).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use filmcraft_project::{ClipId, ItemId, Label, MediaRef, TrackId, TrackKind};
use filmcraft_time::{TICKS_PER_SECOND, Tick, TimeRange};
use serde_json::{Value, json};

use crate::audio_sep::{discover_worker_dir, find_free_audio_track, find_or_create_bin, resolve_target_ids, sanitize_prefix};
use crate::commands::{CommandSpec, NamedKeys, bad, bool_p, clips_p, has_seq, str_p};
use crate::{EngineError, Result, Session};

/// Relative subdirectory under `tools/` for the speaker-separator worker (overridable with
/// `FILMCRAFT_SPEAKER_SEP_DIR` or the command's `workerDir` parameter).
pub const DEFAULT_WORKER_SUBDIR: &str = "speaker-separator";

/// Distinct clip label colors cycled across separated speakers.
const SPEAKER_LABELS: [Label; 8] = [Label::Lavender, Label::Rose, Label::Mango, Label::Blue, Label::Teal, Label::Yellow, Label::Green, Label::Violet];

#[derive(Clone, Debug)]
struct SpeakerTarget {
    clip: ClipId,
    mute_original: bool,
    name: String,
    source_path: String,
    audio_stream: u32,
    start_seconds: f64,
    duration_seconds: f64,
    timeline_start: Tick,
    timeline_duration: Tick,
    speed: f64,
    reverse: bool,
    source_track: TrackId,
    output_dir: String,
    stem_prefix: String,
}

#[derive(Clone, Debug)]
pub struct SpeakerStem {
    pub name: String,
    pub path: String,
    pub speaking_seconds: f64,
}

#[derive(Clone, Debug)]
pub struct SeparatedSpeakersClip {
    pub original_clip: ClipId,
    pub mute_original: bool,
    pub source_track: TrackId,
    pub name: String,
    pub timeline_start: Tick,
    pub timeline_duration: Tick,
    pub speed: f64,
    pub reverse: bool,
    pub speakers: Vec<SpeakerStem>,
}

/// A running speaker-separation background job; applied by [`poll`] when it finishes.
pub struct PendingSpeakerSep {
    pub job: u64,
    pub seq: ItemId,
    pub results: Arc<Mutex<Option<Vec<SeparatedSpeakersClip>>>>,
    pub epoch: u64,
}

#[derive(Clone, Debug)]
struct SpeakerOptions {
    backend: String,
    worker_dir: String,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: "clip.separateSpeakers",
        label: "Separate Individual Speakers",
        menu: &["Clip"],
        shortcut: None,
        params: r#"{"clips":[id]?,"backend":"pyannote"|"test-split"="pyannote","workerDir":str?,"wait":bool=false}"#,
        enabled: has_audio_selection,
        run: separate_cmd,
        journal: true,
        named: NamedKeys::CLIPS,
    }]
}

fn has_audio_selection(s: &Session) -> std::result::Result<(), String> {
    has_seq(s)?;
    if resolve_target_ids(s, &s.state.selection).is_empty() { Err("select an audio clip (or a video clip with audio) in the timeline".into()) } else { Ok(()) }
}

fn stems_output_dir(s: &Session, source_path: &str) -> String {
    if let Some(dir) = s.path.as_deref().and_then(|p| Path::new(p).parent()).filter(|d| !d.as_os_str().is_empty()) {
        return dir.join("Separated Speakers").to_string_lossy().into_owned();
    }
    if let Some(dir) = Path::new(source_path).parent().filter(|d| !d.as_os_str().is_empty()) {
        return dir.join("Separated Speakers").to_string_lossy().into_owned();
    }
    crate::temp_dir().join("FilmCraft Separated Speakers").to_string_lossy().into_owned()
}

fn build_targets(s: &Session, ids: &[ClipId]) -> Result<Vec<SpeakerTarget>> {
    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let mut targets = Vec::new();
    for &cid in ids {
        let Some((tid, it)) = seq.find_item(cid) else { continue };
        let Some((_, media, _)) = s.project.resolve_media(it.item) else {
            return Err(bad("clip.separateSpeakers", format!("`{}` is not backed by a media file", it.name)));
        };
        let MediaRef::File { path } = &media.media else {
            return Err(bad("clip.separateSpeakers", format!("`{}` is not a file-based media clip", it.name)));
        };
        let resolved = s.media.follow(path).unwrap_or_else(|_| path.clone());
        let is_audio_clip = seq.track(tid).is_some_and(|t| t.kind == TrackKind::Audio);
        let start_s = (it.source_in.0.max(0) as f64) / (TICKS_PER_SECOND as f64);
        let dur_s = ((it.duration.0.max(1) as f64) * it.speed.abs().max(1e-6)) / (TICKS_PER_SECOND as f64);
        let start_ms = (start_s * 1000.0).round() as u64;
        let dur_ms = (dur_s * 1000.0).round() as u64;
        let prefix = format!("{}_s{}_{}ms_{}ms", sanitize_prefix(&it.name), it.audio_stream, start_ms, dur_ms);
        let output_dir = stems_output_dir(s, &resolved);
        targets.push(SpeakerTarget {
            clip: cid,
            mute_original: is_audio_clip,
            name: it.name.clone(),
            source_path: resolved,
            audio_stream: it.audio_stream as u32,
            start_seconds: start_s,
            duration_seconds: dur_s,
            timeline_start: it.start,
            timeline_duration: it.duration,
            speed: it.speed,
            reverse: it.reverse,
            source_track: tid,
            output_dir,
            stem_prefix: prefix,
        });
    }
    if targets.is_empty() {
        return Err(bad("clip.separateSpeakers", "select an audio clip (or a video clip with audio)"));
    }
    Ok(targets)
}

fn parse_options(s: &Session, p: &Value) -> Result<SpeakerOptions> {
    let backend = str_p(p, "backend").unwrap_or("pyannote").to_string();
    if !matches!(backend.as_str(), "pyannote" | "test-split") {
        return Err(bad("clip.separateSpeakers", "`backend` must be `pyannote` or `test-split`"));
    }
    let worker_dir = str_p(p, "workerDir").map(str::to_string).unwrap_or_else(|| discover_worker_dir(s, "FILMCRAFT_SPEAKER_SEP_DIR", DEFAULT_WORKER_SUBDIR));
    Ok(SpeakerOptions { backend, worker_dir })
}

#[cfg(target_arch = "wasm32")]
fn separate_cmd(_s: &mut Session, _p: &Value) -> Result<Value> {
    Err(bad("clip.separateSpeakers", "Speaker separation is only available in the desktop build"))
}

#[cfg(not(target_arch = "wasm32"))]
fn separate_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    use std::sync::atomic::Ordering;

    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let opts = parse_options(s, p)?;
    let worker_script = PathBuf::from(&opts.worker_dir).join("worker.py");
    if !worker_script.is_file() {
        return Err(bad(
            "clip.separateSpeakers",
            format!("speaker worker script not found at {} (run `tools/setup-models.ps1` or set FILMCRAFT_SPEAKER_SEP_DIR)", worker_script.display()),
        ));
    }
    let chosen = resolve_target_ids(s, &clips_p(s, p));
    let targets = build_targets(s, &chosen)?;

    let id = s.jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
    let total = (targets.len() as u64).saturating_mul(100);
    let label = if targets.len() == 1 { format!("Separate Speakers ({})", targets[0].name) } else { format!("Separate Speakers ({} clips)", targets.len()) };
    let job = crate::Job { id, label, progress: Default::default(), result: Default::default() };
    job.progress.total.store(total, Ordering::Relaxed);
    let (prog, res) = (job.progress.clone(), job.result.clone());
    let results: Arc<Mutex<Option<Vec<SeparatedSpeakersClip>>>> = Arc::new(Mutex::new(None));
    let out_slot = results.clone();

    let run = move || {
        let t0 = std::time::Instant::now();
        let mut separated = Vec::with_capacity(targets.len());
        let mut err: Option<String> = None;

        for (idx, target) in targets.iter().enumerate() {
            if prog.cancel.load(Ordering::Relaxed) {
                err = Some("stopped".into());
                break;
            }
            let base = (idx as u64).saturating_mul(100);
            *lock(&prog.status) = format!("{}: starting speaker separation...", target.name);
            match native_worker::run_separate_speakers(target, &opts, &prog, base) {
                Ok(speakers) => {
                    prog.done.store(base + 100, Ordering::Relaxed);
                    separated.push(SeparatedSpeakersClip {
                        original_clip: target.clip,
                        mute_original: target.mute_original,
                        source_track: target.source_track,
                        name: target.name.clone(),
                        timeline_start: target.timeline_start,
                        timeline_duration: target.timeline_duration,
                        speed: target.speed,
                        reverse: target.reverse,
                        speakers,
                    });
                }
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }

        let secs = t0.elapsed().as_secs_f64();
        *lock(&prog.status) = match &err {
            Some(e) if e == "stopped" => "Stopped: nothing was changed".into(),
            Some(e) => e.clone(),
            None => format!("Separated speakers for {} clip(s) in {secs:.1}s", separated.len()),
        };
        let done = prog.done.load(Ordering::Relaxed);
        let outcome = match err {
            Some(e) => Err(e),
            None => {
                *lock(&out_slot) = Some(separated);
                Ok(filmcraft_export::Report { path: String::new(), frames: done, seconds: secs, bytes: 0, render_fps: 0.0, ..Default::default() })
            }
        };
        *lock(&res) = Some(outcome);
        prog.finished.store(true, Ordering::Relaxed);
    };

    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    s.jobs.push(job);
    s.speaker_sep_jobs.push(PendingSpeakerSep { job: id, seq: seq_id, results: results.clone(), epoch: s.document_epoch });

    let wait = bool_p(p, "wait").unwrap_or(false);
    let mut reply = json!({"job": id, "clips": chosen.iter().map(|c| c.0).collect::<Vec<_>>()});
    if wait {
        run();
        if let Some(items) = lock(&results).as_ref() {
            reply["results"] = json!(
                items
                    .iter()
                    .map(|c| {
                        json!({
                            "clip": c.original_clip.0,
                            "speakers": c.speakers.iter().map(|sp| json!({"name": sp.name, "path": sp.path, "speakingSeconds": sp.speaking_seconds})).collect::<Vec<_>>(),
                        })
                    })
                    .collect::<Vec<_>>()
            );
        }
        poll(s);
    } else {
        s.toast("Separating individual speakers… (see Progress)");
        std::thread::Builder::new().name("filmcraft-speaker-sep".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
    }
    if let Some(Err(e)) = s.jobs.iter().find(|j| j.id == id).and_then(|j| lock(&j.result).clone()) {
        return Err(EngineError::Other(e));
    }
    Ok(reply)
}

/// Whether the speaker-separator worker is currently loaded/alive.
pub(crate) fn is_loaded() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        native_worker::is_loaded()
    }
}

/// Unload / shut down any warm speaker-separator worker cleanly. Returns `true` if one was running.
pub fn shutdown_worker() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        native_worker::unload()
    }
}

/// Apply finished speaker-separation jobs (one undo step each). Called once per UI frame from
/// [`Session::poll_persistence`] and after synchronous runs.
pub fn poll(s: &mut Session) {
    use std::sync::atomic::Ordering;
    let mut i = 0;
    while i < s.speaker_sep_jobs.len() {
        let job = s.jobs.iter().find(|j| j.id == s.speaker_sep_jobs[i].job);
        let finished = job.is_none_or(|j| j.progress.finished.load(Ordering::Relaxed));
        let cancelled = job.is_some_and(|j| j.progress.cancel.load(Ordering::Relaxed));
        if !finished {
            i += 1;
            continue;
        }
        let job_err = job.and_then(|j| lock(&j.result).as_ref().and_then(|r| r.as_ref().err().cloned()));
        let pj = s.speaker_sep_jobs.remove(i);
        if cancelled {
            continue;
        }
        if let Some(err) = job_err {
            log::error!("clip.separateSpeakers failed: {err}");
            s.error_toast("clip.separateSpeakers", format!("Separate Speakers failed: {err}"));
            continue;
        }
        let Some(results) = lock(&pj.results).take() else { continue };
        if pj.epoch != s.document_epoch {
            s.error_toast("clip.separateSpeakers", "Separate Speakers: the project was replaced; nothing was changed");
            continue;
        }
        if let Err(e) = apply_results(s, pj.seq, results) {
            s.error_toast("clip.separateSpeakers", format!("Separate Speakers: {e}"));
        }
    }
}

fn apply_results(s: &mut Session, seq_id: ItemId, results: Vec<SeparatedSpeakersClip>) -> Result<()> {
    if results.is_empty() {
        return Ok(());
    }
    let total_speakers: usize = results.iter().map(|r| r.speakers.len()).sum();
    let media = s.media.clone();
    s.edit_group("Separate Individual Speakers", |s| {
        let bin = find_or_create_bin(s, "Separated Speakers")?;
        let mut imported: Vec<(SeparatedSpeakersClip, Vec<(SpeakerStem, ItemId)>)> = Vec::with_capacity(results.len());
        for r in &results {
            let paths: Vec<&str> = r.speakers.iter().map(|sp| sp.path.as_str()).collect();
            let imp = s.execute("file.import", json!({"paths": paths, "bin": bin.0}))?;
            let items = imp.get("items").and_then(Value::as_array).ok_or_else(|| EngineError::Other("failed to import separated speaker stems".into()))?;
            let mut pairs = Vec::with_capacity(r.speakers.len());
            for (idx, sp) in r.speakers.iter().enumerate() {
                let item_id =
                    items.get(idx).and_then(Value::as_u64).map(ItemId).ok_or_else(|| EngineError::Other(format!("missing WAV item for {}", sp.name)))?;
                pairs.push((sp.clone(), item_id));
            }
            imported.push((r.clone(), pairs));
        }

        s.edit("Place Separated Speaker Stems", move |pr, st| {
            let snapshot = Arc::new(pr.clone());
            let rate = pr.sequence(seq_id).ok_or(EngineError::NoSequence)?.settings.frame_rate;
            let mut placed_ids = Vec::new();

            for (r, pairs) in &imported {
                let end = r.timeline_start + r.timeline_duration;
                let mut next = pr.next_id;
                let mut chosen_tracks: Vec<TrackId> = Vec::with_capacity(pairs.len());
                {
                    let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
                    for (sp, _) in pairs {
                        let tid = find_free_audio_track(seq, &mut next, r.timeline_start, end, &sp.name, r.source_track, &chosen_tracks);
                        chosen_tracks.push(tid);
                    }
                }
                pr.next_id = next;

                let mut placements = Vec::with_capacity(pairs.len());
                for (idx, ((sp, item_id), &tid)) in pairs.iter().zip(&chosen_tracks).enumerate() {
                    let mut clip = pr
                        .make_track_item(*item_id, TrackKind::Audio, r.timeline_start, TimeRange::new(Tick::ZERO, r.timeline_duration), rate)
                        .ok_or_else(|| EngineError::Other(format!("could not create clip for {}", sp.name)))?;
                    clip.name = format!("{} [{}]", r.name, sp.name);
                    clip.label = SPEAKER_LABELS[idx % SPEAKER_LABELS.len()];
                    clip.speed = r.speed;
                    clip.reverse = r.reverse;
                    placements.push((tid, clip));
                }

                let durations = |id: ItemId| crate::media_duration(&snapshot, &media, id);
                let starts = |id: ItemId| crate::media_start(&snapshot, id);
                let mut next2 = pr.next_id;
                let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
                if r.mute_original
                    && let Some((_, orig)) = seq.find_item_mut(r.original_clip)
                {
                    orig.enabled = false;
                }
                let mut ctx =
                    filmcraft_edit::EditCtx { next_id: &mut next2, media_duration: &durations, media_start: &starts, min_duration: rate.frame_duration() };
                let ids = filmcraft_edit::overwrite(seq, placements, &mut ctx)?;
                pr.next_id = next2;
                placed_ids.extend(ids);
            }
            if !placed_ids.is_empty() {
                st.selection = placed_ids;
            }
            Ok(())
        })?;
        Ok(())
    })?;
    s.toast(format!("Separated into {total_speakers} speaker track(s) (original muted)"));
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
mod native_worker {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use serde_json::{Value, json};

    use super::{SpeakerOptions, SpeakerStem, SpeakerTarget, lock};

    static WORKER_LOADED: AtomicBool = AtomicBool::new(false);

    struct LiveWorker {
        dir: String,
        child: Child,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
    }

    impl LiveWorker {
        fn spawn(dir: &str) -> Result<Self, String> {
            let venv_python = crate::audio_sep::venv_python_path(std::path::Path::new(dir));
            let mut cmd = if venv_python.is_file() {
                let mut c = Command::new(&venv_python);
                c.arg("worker.py").current_dir(dir);
                c
            } else {
                let mut c = Command::new("uv");
                c.args(["run", "--directory", dir, "python", "worker.py"]);
                c
            };
            let stderr_cfg = std::fs::File::create(std::path::Path::new(dir).join("worker_last.log")).map(Stdio::from).unwrap_or_else(|_| Stdio::null());
            cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(stderr_cfg);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            let mut child = cmd.spawn().map_err(|e| format!("could not launch speaker separator worker in {dir}: {e}"))?;
            let stdin = child.stdin.take().ok_or_else(|| "speaker worker stdin unavailable".to_string())?;
            let stdout = child.stdout.take().ok_or_else(|| "speaker worker stdout unavailable".to_string())?;
            Ok(Self { dir: dir.to_string(), child, stdin, stdout: BufReader::new(stdout) })
        }

        fn is_alive(&mut self) -> bool {
            matches!(self.child.try_wait(), Ok(None))
        }

        fn shutdown(mut self) {
            let _ = writeln!(self.stdin, r#"{{"cmd":"quit"}}"#);
            let _ = self.stdin.flush();
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    fn slot() -> &'static Mutex<Option<LiveWorker>> {
        static WORKER: OnceLock<Mutex<Option<LiveWorker>>> = OnceLock::new();
        WORKER.get_or_init(|| Mutex::new(None))
    }

    fn clear_slot(guard: &mut Option<LiveWorker>) {
        WORKER_LOADED.store(false, Ordering::Relaxed);
        if let Some(dead) = guard.take() {
            dead.shutdown();
        }
    }

    pub(super) fn is_loaded() -> bool {
        match slot().try_lock() {
            Ok(mut guard) => {
                let alive = guard.as_mut().is_some_and(LiveWorker::is_alive);
                if alive {
                    WORKER_LOADED.store(true, Ordering::Relaxed);
                    true
                } else {
                    clear_slot(&mut guard);
                    false
                }
            }
            Err(std::sync::TryLockError::WouldBlock) => WORKER_LOADED.load(Ordering::Relaxed),
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut guard = e.into_inner();
                let alive = guard.as_mut().is_some_and(LiveWorker::is_alive);
                if alive {
                    true
                } else {
                    clear_slot(&mut guard);
                    false
                }
            }
        }
    }

    pub(super) fn unload() -> bool {
        let mut guard = lock(slot());
        WORKER_LOADED.store(false, Ordering::Relaxed);
        if let Some(mut worker) = guard.take() {
            let was_alive = worker.is_alive();
            worker.shutdown();
            was_alive
        } else {
            false
        }
    }

    fn parse_speakers(msg: &Value) -> Result<Vec<SpeakerStem>, String> {
        let arr = msg.get("speakers").and_then(Value::as_array).ok_or_else(|| "missing `speakers` list in worker reply".to_string())?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let name = item.get("name").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| format!("Speaker {}", i + 1));
            let path = item.get("path").and_then(Value::as_str).ok_or_else(|| format!("missing path for {name}"))?.to_string();
            let speaking_seconds = item.get("speaking_seconds").and_then(Value::as_f64).unwrap_or(0.0);
            out.push(SpeakerStem { name, path, speaking_seconds });
        }
        if out.is_empty() {
            return Err("no speakers detected in this clip".into());
        }
        Ok(out)
    }

    pub(super) fn run_separate_speakers(
        target: &SpeakerTarget,
        opts: &SpeakerOptions,
        prog: &Arc<filmcraft_export::Progress>,
        base_progress: u64,
    ) -> Result<Vec<SpeakerStem>, String> {
        let mut guard = lock(slot());
        let needs_spawn = match guard.as_mut() {
            Some(w) => w.dir != opts.worker_dir || !w.is_alive(),
            None => true,
        };
        if needs_spawn {
            clear_slot(&mut guard);
            *guard = Some(LiveWorker::spawn(&opts.worker_dir)?);
            WORKER_LOADED.store(true, Ordering::Relaxed);
        }

        let req = json!({
            "cmd": "separate_speakers",
            "input": target.source_path,
            "output_dir": target.output_dir,
            "audio_stream": target.audio_stream,
            "start_seconds": target.start_seconds,
            "duration_seconds": target.duration_seconds,
            "backend": opts.backend,
            "stem_prefix": target.stem_prefix,
        });

        let worker = guard.as_mut().ok_or_else(|| "speaker worker failed to start".to_string())?;
        let line = serde_json::to_string(&req).map_err(|e| e.to_string())?;
        if let Err(e) = writeln!(worker.stdin, "{line}").and_then(|()| worker.stdin.flush()) {
            clear_slot(&mut guard);
            return Err(format!("failed sending job to speaker worker: {e}"));
        }

        let mut buf = String::new();
        loop {
            if prog.cancel.load(Ordering::Relaxed) {
                clear_slot(&mut guard);
                return Err("stopped".into());
            }
            buf.clear();
            let n = match worker.stdout.read_line(&mut buf) {
                Ok(n) => n,
                Err(e) => {
                    clear_slot(&mut guard);
                    return Err(format!("speaker worker read error: {e}"));
                }
            };
            if n == 0 {
                clear_slot(&mut guard);
                return Err("speaker worker exited unexpectedly (check speaker-separator/worker_last.log)".into());
            }
            let Ok(msg) = serde_json::from_str::<Value>(buf.trim()) else {
                continue;
            };
            match msg.get("type").and_then(Value::as_str) {
                Some("progress") => {
                    let done = msg.get("done").and_then(Value::as_u64).unwrap_or(0).min(100);
                    let stage = msg.get("stage").and_then(Value::as_str).unwrap_or("separating speakers");
                    prog.done.store(base_progress + done, Ordering::Relaxed);
                    *lock(&prog.status) = format!("{}: {stage} ({done}%)", target.name);
                }
                Some("result") => {
                    if msg.get("ok").and_then(Value::as_bool) == Some(true) {
                        return parse_speakers(&msg);
                    }
                    let err = msg.get("error").and_then(Value::as_str).unwrap_or("speaker separation failed");
                    return Err(err.to_string());
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::Session;

    #[test]
    fn separate_speakers_rejects_bad_options_and_empty_selection() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        s.execute("timeline.select", json!({"clips": []})).unwrap();
        assert!(!s.is_enabled("clip.separateSpeakers"));
        assert!(s.execute("clip.separateSpeakers", json!({"backend": "nope"})).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn separate_speakers_end_to_end_with_test_split_worker() {
        use std::path::Path;
        let mut s = Session::default();
        let worker_dir = crate::audio_sep::discover_worker_dir(&s, "FILMCRAFT_SPEAKER_SEP_DIR", super::DEFAULT_WORKER_SUBDIR);
        if !Path::new(&worker_dir).join("worker.py").is_file() || !crate::audio_sep::venv_python_path(Path::new(&worker_dir)).is_file() {
            return;
        }
        let dir = crate::temp_dir().join("filmcraft-speaker-sep-e2e");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("voices.wav");
        let samples = vec![0.15f32; 48_000];
        let bytes = crate::voiceover::write_wav_f32(&samples, 48_000);
        std::fs::write(&wav, &bytes).unwrap();

        s.execute("file.newSequence", json!({"name": "Test"})).unwrap();
        let imp = s.execute("file.import", json!({"paths": [wav.to_string_lossy()]})).unwrap();
        let item = imp["items"][0].as_u64().unwrap();
        let placed = s.execute("timeline.place", json!({"item": item, "track": "A1", "seconds": 0.0})).unwrap();
        let orig_clip = placed["clips"][0].as_u64().unwrap();

        let res = s.execute("clip.separateSpeakers", json!({"clips": [orig_clip], "backend": "test-split", "wait": true})).unwrap();
        assert_eq!(res["results"][0]["speakers"].as_array().unwrap().len(), 2);
        assert!(s.is_enabled("clip.unloadAudioSeparator"), "unload should be enabled while speaker worker is warm");

        let seq = s.active_sequence().unwrap();
        assert!(!seq.find_item(filmcraft_project::ClipId(orig_clip)).unwrap().1.enabled, "original clip muted");
        let audio_clip_count: usize = seq.audio_tracks.iter().map(|t| t.items.len()).sum();
        assert_eq!(audio_clip_count, 3, "original + Speaker 1 + Speaker 2");

        s.execute("clip.unloadAudioSeparator", json!({})).unwrap();
        assert!(!s.is_enabled("clip.unloadAudioSeparator"));

        s.execute("edit.undo", json!({})).unwrap();
        let seq = s.active_sequence().unwrap();
        assert!(seq.find_item(filmcraft_project::ClipId(orig_clip)).unwrap().1.enabled, "undo restores original clip");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
