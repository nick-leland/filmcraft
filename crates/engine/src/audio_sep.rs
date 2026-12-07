//! Clip ▸ Separate Voices & Game Audio (SAM-Audio warm worker integration).
//!
//! Spawns a persistent local Python worker (`gameplay-audio-separator/worker.py`) on first use
//! so SAM-Audio stays warm in VRAM across clips (~5s per clip after the initial load).
//!
//! Commands:
//! - `clip.separateAudio`: separate the selected audio clip(s) (trimmed timeline range and exact
//!   audio stream) into stereo 48 kHz 24-bit `Voices` and `Game` WAV stems, placed on free audio
//!   tracks at the same timeline position with the original clip disabled (one Undo step).
//! - `clip.unloadAudioSeparator`: ask the warm worker to release VRAM (and shut it down).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use filmcraft_project::{BinId, ClipId, ItemId, Label, MediaRef, Track, TrackId, TrackKind};
use filmcraft_time::{TICKS_PER_SECOND, Tick, TimeRange};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, NamedKeys, bad, bool_p, clips_p, has_seq, str_p};
use crate::{EngineError, Result, Session};

/// Relative subdirectory under `tools/` for the SAM-Audio worker (overridable with
/// `FILMCRAFT_AUDIO_SEP_DIR` or the command's `workerDir` parameter).
pub const DEFAULT_WORKER_SUBDIR: &str = "audio-separator";

/// Locate a bundled Python worker directory (`tools/<subdir>/worker.py`) cleanly without
/// hardcoded user paths: checks `env_var`, ancestors of the running executable, current working
/// directory, and the app data directory.
pub(crate) fn discover_worker_dir(s: &Session, env_var: &str, subdir: &str) -> String {
    if let Ok(v) = std::env::var(env_var)
        && !v.trim().is_empty()
    {
        return v;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut bases: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            let mut cur = exe.parent();
            for _ in 0..5 {
                let Some(dir) = cur else { break };
                bases.push(dir.to_path_buf());
                cur = dir.parent();
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            bases.push(cwd);
        }
        if let Some(data_dir) = s.prefs_path.as_ref().and_then(|p| p.parent()) {
            bases.push(data_dir.to_path_buf());
        }
        for base in bases {
            let cand = base.join("tools").join(subdir);
            if cand.join("worker.py").is_file() {
                return cand.to_string_lossy().into_owned();
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = s;
    format!("tools/{subdir}")
}

/// Locate the worker's virtualenv Python binary cross-platform (Windows `.venv/Scripts/python.exe`,
/// Unix `.venv/bin/python`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn venv_python_path(dir: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        dir.join(".venv").join("Scripts").join("python.exe")
    }
    #[cfg(not(windows))]
    {
        dir.join(".venv").join("bin").join("python")
    }
}

/// One timeline audio clip queued for separation.
#[derive(Clone, Debug)]
struct SepTarget {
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

/// Finished stems for one target clip.
#[derive(Clone, Debug)]
pub struct SeparatedClip {
    pub original_clip: ClipId,
    pub mute_original: bool,
    pub source_track: TrackId,
    pub name: String,
    pub timeline_start: Tick,
    pub timeline_duration: Tick,
    pub speed: f64,
    pub reverse: bool,
    pub voices_path: String,
    pub game_path: String,
}

/// A running audio-separation background job; applied by [`poll`] when it finishes.
pub struct PendingAudioSep {
    pub job: u64,
    pub seq: ItemId,
    pub results: Arc<Mutex<Option<Vec<SeparatedClip>>>>,
    pub epoch: u64,
}

#[derive(Clone, Debug)]
struct SepOptions {
    prompt: String,
    game_track: String,
    stereo_mode: String,
    backend: String,
    worker_dir: String,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "clip.separateAudio",
            label: "Separate Voices & Game Audio",
            menu: &["Clip"],
            shortcut: None,
            params: r#"{"clips":[id]?,"prompt":str="speech","gameTrack":"subtract"|"residual"="subtract","stereoMode":"dual"|"mono"="dual","backend":"sam-audio"|"test-split"="sam-audio","workerDir":str?,"wait":bool=false}"#,
            enabled: has_audio_selection,
            run: separate_cmd,
            journal: true,
            named: NamedKeys::CLIPS,
        },
        CommandSpec {
            id: "clip.unloadAudioSeparator",
            label: "Unload Audio Separator Model",
            menu: &["Clip"],
            shortcut: None,
            params: "{}",
            enabled: has_loaded_worker,
            run: unload_cmd,
            journal: false,
            named: NamedKeys::NONE,
        },
    ]
}

fn has_loaded_worker(_s: &Session) -> std::result::Result<(), String> {
    if worker_is_loaded() { Ok(()) } else { Err("no audio separator model is currently loaded".into()) }
}

#[cfg(target_arch = "wasm32")]
fn worker_is_loaded() -> bool {
    false
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_is_loaded() -> bool {
    native_worker::is_loaded() || crate::speaker_sep::is_loaded()
}

fn has_audio_selection(s: &Session) -> std::result::Result<(), String> {
    has_seq(s)?;
    if resolve_target_ids(s, &s.state.selection).is_empty() {
        Err("select an audio clip (or a video clip with linked audio) in the timeline".into())
    } else {
        Ok(())
    }
}

/// Resolve timeline clips to separate:
/// - If any audio clip is explicitly selected, separate those audio clip(s).
/// - Otherwise, for selected video clips, follow their `link` to the first linked audio clip,
///   or fall back to an audio clip with the same source item at the same start time (handles
///   unlinked clips), or the video clip itself if its media file has audio.
pub(crate) fn resolve_target_ids(s: &Session, selected: &[ClipId]) -> Vec<ClipId> {
    let Some(seq) = s.active_sequence() else { return Vec::new() };
    let mut audio_ids = Vec::new();
    for &c in selected {
        if let Some((tid, _)) = seq.find_item(c)
            && seq.track(tid).is_some_and(|t| t.kind == TrackKind::Audio)
            && !audio_ids.contains(&c)
        {
            audio_ids.push(c);
        }
    }
    if !audio_ids.is_empty() {
        return audio_ids;
    }
    for &c in selected {
        let Some((_, it)) = seq.find_item(c) else { continue };
        if let Some(link) = it.link
            && let Some(linked_audio) = seq.audio_tracks.iter().flat_map(|t| t.items.iter()).find(|a| a.link == Some(link))
            && !audio_ids.contains(&linked_audio.id)
        {
            audio_ids.push(linked_audio.id);
            continue;
        }
        if let Some(matching_audio) = seq.audio_tracks.iter().flat_map(|t| t.items.iter()).find(|a| a.item == it.item && a.start == it.start)
            && !audio_ids.contains(&matching_audio.id)
        {
            audio_ids.push(matching_audio.id);
            continue;
        }
        if s.project.item(it.item).is_some_and(filmcraft_project::ProjectItem::has_audio) && !audio_ids.contains(&c) {
            audio_ids.push(c);
        }
    }
    audio_ids
}

pub(crate) fn sanitize_prefix(name: &str) -> String {
    let base = Path::new(name).file_stem().and_then(|s| s.to_str()).unwrap_or(name);
    let mut out: String = base.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    if out.len() > 48 {
        out.truncate(48);
    }
    if out.is_empty() { "clip".into() } else { out }
}

fn stems_output_dir(s: &Session, source_path: &str) -> String {
    if let Some(dir) = s.path.as_deref().and_then(|p| Path::new(p).parent()).filter(|d| !d.as_os_str().is_empty()) {
        return dir.join("Separated Audio").to_string_lossy().into_owned();
    }
    if let Some(dir) = Path::new(source_path).parent().filter(|d| !d.as_os_str().is_empty()) {
        return dir.join("Separated Audio").to_string_lossy().into_owned();
    }
    crate::temp_dir().join("FilmCraft Separated Audio").to_string_lossy().into_owned()
}

fn build_targets(s: &Session, ids: &[ClipId]) -> Result<Vec<SepTarget>> {
    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let mut targets = Vec::new();
    for &cid in ids {
        let Some((tid, it)) = seq.find_item(cid) else { continue };
        let Some((_, media, _)) = s.project.resolve_media(it.item) else {
            return Err(bad("clip.separateAudio", format!("`{}` is not backed by a media file", it.name)));
        };
        let MediaRef::File { path } = &media.media else {
            return Err(bad("clip.separateAudio", format!("`{}` is not a file-based media clip", it.name)));
        };
        let resolved = s.media.follow(path).unwrap_or_else(|_| path.clone());
        let is_audio_clip = seq.track(tid).is_some_and(|t| t.kind == TrackKind::Audio);
        let start_s = (it.source_in.0.max(0) as f64) / (TICKS_PER_SECOND as f64);
        let dur_s = ((it.duration.0.max(1) as f64) * it.speed.abs().max(1e-6)) / (TICKS_PER_SECOND as f64);
        let start_ms = (start_s * 1000.0).round() as u64;
        let dur_ms = (dur_s * 1000.0).round() as u64;
        let prefix = format!("{}_s{}_{}ms_{}ms", sanitize_prefix(&it.name), it.audio_stream, start_ms, dur_ms);
        let output_dir = stems_output_dir(s, &resolved);
        targets.push(SepTarget {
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
        return Err(bad("clip.separateAudio", "select an audio clip (or a video clip with linked audio)"));
    }
    Ok(targets)
}

fn parse_options(s: &Session, p: &Value) -> Result<SepOptions> {
    let prompt = str_p(p, "prompt").unwrap_or("speech").trim().to_string();
    if prompt.is_empty() {
        return Err(bad("clip.separateAudio", "`prompt` must not be empty"));
    }
    let game_track = str_p(p, "gameTrack").unwrap_or("subtract").to_string();
    if !matches!(game_track.as_str(), "subtract" | "residual") {
        return Err(bad("clip.separateAudio", "`gameTrack` must be `subtract` or `residual`"));
    }
    let stereo_mode = str_p(p, "stereoMode").unwrap_or("dual").to_string();
    if !matches!(stereo_mode.as_str(), "dual" | "mono") {
        return Err(bad("clip.separateAudio", "`stereoMode` must be `dual` or `mono`"));
    }
    let backend = str_p(p, "backend").unwrap_or("sam-audio").to_string();
    if !matches!(backend.as_str(), "sam-audio" | "test-split") {
        return Err(bad("clip.separateAudio", "`backend` must be `sam-audio` or `test-split`"));
    }
    let worker_dir = str_p(p, "workerDir").map(str::to_string).unwrap_or_else(|| discover_worker_dir(s, "FILMCRAFT_AUDIO_SEP_DIR", DEFAULT_WORKER_SUBDIR));
    Ok(SepOptions { prompt, game_track, stereo_mode, backend, worker_dir })
}

#[cfg(target_arch = "wasm32")]
fn separate_cmd(_s: &mut Session, _p: &Value) -> Result<Value> {
    Err(bad("clip.separateAudio", "SAM-Audio separation is only available in the desktop build"))
}

#[cfg(target_arch = "wasm32")]
fn unload_cmd(_s: &mut Session, _p: &Value) -> Result<Value> {
    Ok(json!({"unloaded": false}))
}

#[cfg(not(target_arch = "wasm32"))]
fn separate_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    use std::sync::atomic::Ordering;

    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let opts = parse_options(s, p)?;
    let worker_script = PathBuf::from(&opts.worker_dir).join("worker.py");
    if !worker_script.is_file() {
        return Err(bad(
            "clip.separateAudio",
            format!("worker script not found at {} (run `tools/setup-models.ps1` or set FILMCRAFT_AUDIO_SEP_DIR)", worker_script.display()),
        ));
    }
    let chosen = resolve_target_ids(s, &clips_p(s, p));
    let targets = build_targets(s, &chosen)?;

    let id = s.jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
    let total = (targets.len() as u64).saturating_mul(100);
    let label = if targets.len() == 1 { format!("Separate Audio ({})", targets[0].name) } else { format!("Separate Audio ({} clips)", targets.len()) };
    let job = crate::Job { id, label, progress: Default::default(), result: Default::default() };
    job.progress.total.store(total, Ordering::Relaxed);
    let (prog, res) = (job.progress.clone(), job.result.clone());
    let results: Arc<Mutex<Option<Vec<SeparatedClip>>>> = Arc::new(Mutex::new(None));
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
            *lock(&prog.status) = format!("{}: starting SAM-Audio...", target.name);
            match native_worker::run_separate(target, &opts, &prog, base) {
                Ok((voices_path, game_path)) => {
                    prog.done.store(base + 100, Ordering::Relaxed);
                    separated.push(SeparatedClip {
                        original_clip: target.clip,
                        mute_original: target.mute_original,
                        source_track: target.source_track,
                        name: target.name.clone(),
                        timeline_start: target.timeline_start,
                        timeline_duration: target.timeline_duration,
                        speed: target.speed,
                        reverse: target.reverse,
                        voices_path,
                        game_path,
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
            None => format!("Separated {} clip(s) in {secs:.1}s", separated.len()),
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
    s.audio_sep_jobs.push(PendingAudioSep { job: id, seq: seq_id, results: results.clone(), epoch: s.document_epoch });

    let wait = bool_p(p, "wait").unwrap_or(false);
    let mut reply = json!({"job": id, "clips": chosen.iter().map(|c| c.0).collect::<Vec<_>>()});
    if wait {
        run();
        if let Some(items) = lock(&results).as_ref() {
            reply["stems"] = json!(items.iter().map(|c| json!({"clip": c.original_clip.0, "voices": c.voices_path, "game": c.game_path})).collect::<Vec<_>>());
        }
        poll(s);
    } else {
        s.toast("Separating Voices & Game Audio… (first run loads SAM-Audio ~40s; see Progress)");
        std::thread::Builder::new().name("filmcraft-audio-sep".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
    }
    if let Some(Err(e)) = s.jobs.iter().find(|j| j.id == id).and_then(|j| lock(&j.result).clone()) {
        return Err(EngineError::Other(e));
    }
    Ok(reply)
}

#[cfg(not(target_arch = "wasm32"))]
fn unload_cmd(s: &mut Session, _p: &Value) -> Result<Value> {
    let audio_unloaded = native_worker::unload();
    let speaker_unloaded = crate::speaker_sep::shutdown_worker();
    let unloaded = audio_unloaded || speaker_unloaded;
    if unloaded {
        s.toast("Unloaded audio separator model(s) and freed VRAM");
    } else {
        s.toast("No audio separator worker is running");
    }
    Ok(json!({"unloaded": unloaded}))
}

/// Stop any warm SAM-Audio worker cleanly (e.g., on app shutdown).
pub fn shutdown_worker() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = native_worker::unload();
    }
}

/// Apply finished audio-separation jobs (one undo step each). Called once per UI frame from
/// [`Session::poll_persistence`] and after synchronous runs.
pub fn poll(s: &mut Session) {
    use std::sync::atomic::Ordering;
    let mut i = 0;
    while i < s.audio_sep_jobs.len() {
        let job = s.jobs.iter().find(|j| j.id == s.audio_sep_jobs[i].job);
        let finished = job.is_none_or(|j| j.progress.finished.load(Ordering::Relaxed));
        let cancelled = job.is_some_and(|j| j.progress.cancel.load(Ordering::Relaxed));
        if !finished {
            i += 1;
            continue;
        }
        let job_err = job.and_then(|j| lock(&j.result).as_ref().and_then(|r| r.as_ref().err().cloned()));
        let pj = s.audio_sep_jobs.remove(i);
        if cancelled {
            continue;
        }
        if let Some(err) = job_err {
            log::error!("clip.separateAudio failed: {err}");
            s.error_toast("clip.separateAudio", format!("Separate Audio failed: {err}"));
            continue;
        }
        let Some(results) = lock(&pj.results).take() else { continue };
        if pj.epoch != s.document_epoch {
            s.error_toast("clip.separateAudio", "Separate Audio: the project was replaced; nothing was changed");
            continue;
        }
        if let Err(e) = apply_results(s, pj.seq, results) {
            s.error_toast("clip.separateAudio", format!("Separate Audio: {e}"));
        }
    }
}

pub(crate) fn find_or_create_bin(s: &mut Session, name: &str) -> Result<BinId> {
    for entry in &s.project.root.children {
        if let filmcraft_project::BinEntry::Bin(b) = entry
            && b.name == name
        {
            return Ok(b.id);
        }
    }
    let out = s.execute("file.newBin", json!({"name": name}))?;
    out.get("bin").and_then(Value::as_u64).map(BinId).ok_or_else(|| EngineError::Other("failed to create Separated Audio bin".into()))
}

pub(crate) fn find_free_audio_track(
    seq: &mut filmcraft_project::Sequence,
    next_id: &mut u64,
    start: Tick,
    end: Tick,
    preferred_name: &str,
    after: TrackId,
    skip: &[TrackId],
) -> TrackId {
    let start_idx = seq.audio_tracks.iter().position(|t| t.id == after).map_or(0, |i| i + 1);
    for t in seq.audio_tracks.iter().skip(start_idx).chain(seq.audio_tracks.iter().take(start_idx)) {
        if skip.contains(&t.id) || t.locked {
            continue;
        }
        let overlaps = t.items.iter().any(|it| it.start < end && it.end() > start);
        if !overlaps {
            return t.id;
        }
    }
    let id = TrackId(*next_id);
    *next_id += 1;
    let mut tr = Track::new(id, TrackKind::Audio, preferred_name.to_string());
    tr.sync_lock = true;
    seq.audio_tracks.push(tr);
    id
}

fn apply_results(s: &mut Session, seq_id: ItemId, results: Vec<SeparatedClip>) -> Result<()> {
    if results.is_empty() {
        return Ok(());
    }
    let count = results.len();
    let media = s.media.clone();
    s.edit_group("Separate Voices & Game Audio", |s| {
        let bin = find_or_create_bin(s, "Separated Audio")?;
        let mut imported = Vec::with_capacity(results.len());
        for r in &results {
            let imp = s.execute("file.import", json!({"paths": [&r.voices_path, &r.game_path], "bin": bin.0}))?;
            let items = imp.get("items").and_then(Value::as_array).ok_or_else(|| EngineError::Other("failed to import separated stems".into()))?;
            let v_item = items.first().and_then(Value::as_u64).map(ItemId).ok_or_else(|| EngineError::Other("missing Voices WAV item".into()))?;
            let g_item = items.get(1).and_then(Value::as_u64).map(ItemId).ok_or_else(|| EngineError::Other("missing Game WAV item".into()))?;
            imported.push((r.clone(), v_item, g_item));
        }

        s.edit("Place Separated Stems", move |pr, st| {
            let snapshot = Arc::new(pr.clone());
            let rate = pr.sequence(seq_id).ok_or(EngineError::NoSequence)?.settings.frame_rate;
            let mut placed_ids = Vec::new();

            for (r, v_item, g_item) in &imported {
                let mut next = pr.next_id;
                let end = r.timeline_start + r.timeline_duration;
                let (v_track, g_track) = {
                    let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
                    let vt = find_free_audio_track(seq, &mut next, r.timeline_start, end, "Voices", r.source_track, &[]);
                    let gt = find_free_audio_track(seq, &mut next, r.timeline_start, end, "Game", r.source_track, &[vt]);
                    (vt, gt)
                };
                pr.next_id = next;

                let mut v_clip = pr
                    .make_track_item(*v_item, TrackKind::Audio, r.timeline_start, TimeRange::new(Tick::ZERO, r.timeline_duration), rate)
                    .ok_or_else(|| EngineError::Other("could not create Voices clip".into()))?;
                v_clip.name = format!("{} [Voices]", r.name);
                v_clip.label = Label::Cerulean;
                v_clip.speed = r.speed;
                v_clip.reverse = r.reverse;

                let mut g_clip = pr
                    .make_track_item(*g_item, TrackKind::Audio, r.timeline_start, TimeRange::new(Tick::ZERO, r.timeline_duration), rate)
                    .ok_or_else(|| EngineError::Other("could not create Game clip".into()))?;
                g_clip.name = format!("{} [Game]", r.name);
                g_clip.label = Label::Caribbean;
                g_clip.speed = r.speed;
                g_clip.reverse = r.reverse;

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
                let ids = filmcraft_edit::overwrite(seq, vec![(v_track, v_clip), (g_track, g_clip)], &mut ctx)?;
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
    s.toast(format!("Separated {count} clip(s) into Voices & Game tracks (original muted)"));
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
mod native_worker {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, TryLockError};

    use serde_json::{Value, json};

    use super::{SepOptions, SepTarget, lock};

    struct LiveWorker {
        dir: String,
        child: Child,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
    }

    impl LiveWorker {
        fn spawn(dir: &str) -> Result<Self, String> {
            let venv_python = super::venv_python_path(std::path::Path::new(dir));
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
            let mut child = cmd.spawn().map_err(|e| format!("could not launch audio separator worker in {dir}: {e}"))?;
            let stdin = child.stdin.take().ok_or_else(|| "worker stdin unavailable".to_string())?;
            let stdout = child.stdout.take().ok_or_else(|| "worker stdout unavailable".to_string())?;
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

    static WORKER_LOADED: AtomicBool = AtomicBool::new(false);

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
        let mut guard = match slot().try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return WORKER_LOADED.load(Ordering::Relaxed),
        };
        let alive = guard.as_mut().is_some_and(LiveWorker::is_alive);
        if !alive {
            *guard = None;
        }
        WORKER_LOADED.store(alive, Ordering::Relaxed);
        alive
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

    pub(super) fn run_separate(
        target: &SepTarget,
        opts: &SepOptions,
        prog: &Arc<filmcraft_export::Progress>,
        base_progress: u64,
    ) -> Result<(String, String), String> {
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
            "cmd": "separate",
            "input": target.source_path,
            "output_dir": target.output_dir,
            "audio_stream": target.audio_stream,
            "start_seconds": target.start_seconds,
            "duration_seconds": target.duration_seconds,
            "prompt": opts.prompt,
            "game_track": opts.game_track,
            "stereo_mode": opts.stereo_mode,
            "backend": opts.backend,
            "stem_prefix": target.stem_prefix,
        });

        let worker = guard.as_mut().ok_or_else(|| "worker failed to start".to_string())?;
        let line = serde_json::to_string(&req).map_err(|e| e.to_string())?;
        if let Err(e) = writeln!(worker.stdin, "{line}").and_then(|()| worker.stdin.flush()) {
            clear_slot(&mut guard);
            return Err(format!("failed sending job to SAM-Audio worker: {e}"));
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
                    return Err(format!("SAM-Audio worker read error: {e}"));
                }
            };
            if n == 0 {
                clear_slot(&mut guard);
                return Err("SAM-Audio worker exited unexpectedly (check CUDA / model files)".into());
            }
            let Ok(msg) = serde_json::from_str::<Value>(buf.trim()) else {
                continue;
            };
            match msg.get("type").and_then(Value::as_str) {
                Some("progress") => {
                    let done = msg.get("done").and_then(Value::as_u64).unwrap_or(0).min(100);
                    let stage = msg.get("stage").and_then(Value::as_str).unwrap_or("separating");
                    prog.done.store(base_progress + done, Ordering::Relaxed);
                    *lock(&prog.status) = format!("{}: {stage} ({done}%)", target.name);
                }
                Some("result") => {
                    if msg.get("ok").and_then(Value::as_bool) == Some(true) {
                        let voices = msg.get("voices").and_then(Value::as_str).ok_or_else(|| "missing voices path".to_string())?;
                        let game = msg.get("game").and_then(Value::as_str).ok_or_else(|| "missing game path".to_string())?;
                        return Ok((voices.to_string(), game.to_string()));
                    }
                    let err = msg.get("error").and_then(Value::as_str).unwrap_or("separation failed");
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

    use super::resolve_target_ids;

    #[test]
    fn separate_audio_resolves_explicit_audio_or_linked_video() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let seq = s.active_sequence().unwrap();
        let a1 = seq.audio_tracks[0].items[0].id;
        assert_eq!(resolve_target_ids(&s, &[a1]), vec![a1]);

        let linked_v = seq.video_tracks[0].items.iter().find(|it| it.link.is_some()).map(|it| it.id);
        if let Some(vid) = linked_v {
            let resolved = resolve_target_ids(&s, &[vid]);
            assert_eq!(resolved.len(), 1);
            assert!(seq.audio_tracks.iter().any(|t| t.item(resolved[0]).is_some()));
        }
    }

    #[test]
    fn separate_audio_rejects_bad_options_and_empty_selection() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        s.execute("timeline.select", json!({"clips": []})).unwrap();
        assert!(!s.is_enabled("clip.separateAudio"));
        assert!(s.execute("clip.separateAudio", json!({"gameTrack": "invalid"})).is_err());
        assert!(s.execute("clip.separateAudio", json!({"prompt": "   "})).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    static WORKER_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn unload_audio_separator_enabled_tracks_worker_lifecycle() {
        #[cfg(not(target_arch = "wasm32"))]
        let _worker_guard = super::lock(&WORKER_TEST_LOCK);
        super::shutdown_worker();

        let mut s = Session::default();
        assert!(!s.is_enabled("clip.unloadAudioSeparator"), "disabled when no worker is running");
        assert!(s.execute("clip.unloadAudioSeparator", json!({})).is_err());

        #[cfg(not(target_arch = "wasm32"))]
        {
            use std::path::Path;
            let worker_dir = super::discover_worker_dir(&s, "FILMCRAFT_AUDIO_SEP_DIR", super::DEFAULT_WORKER_SUBDIR);
            if !Path::new(&worker_dir).join("worker.py").is_file() || !super::venv_python_path(Path::new(&worker_dir)).is_file() {
                return;
            }
            let dir = crate::temp_dir().join("filmcraft-audio-sep-unload-enabled");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let wav = dir.join("sample.wav");
            let samples = vec![0.1f32; 48_000];
            let bytes = crate::voiceover::write_wav_f32(&samples, 48_000);
            std::fs::write(&wav, &bytes).unwrap();

            s.execute("file.newSequence", json!({"name": "Test"})).unwrap();
            let imp = s.execute("file.import", json!({"paths": [wav.to_string_lossy()]})).unwrap();
            let item = imp["items"][0].as_u64().unwrap();
            let placed = s.execute("timeline.place", json!({"item": item, "track": "A1", "seconds": 0.0})).unwrap();
            let orig_clip = placed["clips"][0].as_u64().unwrap();

            s.execute("clip.separateAudio", json!({"clips": [orig_clip], "backend": "test-split", "wait": true})).unwrap();
            assert!(s.is_enabled("clip.unloadAudioSeparator"), "enabled while warm worker is alive");

            let unloaded = s.execute("clip.unloadAudioSeparator", json!({})).unwrap();
            assert_eq!(unloaded["unloaded"], true);
            assert!(!s.is_enabled("clip.unloadAudioSeparator"), "disabled again after unloading worker");

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn separate_audio_end_to_end_with_test_split_worker() {
        use std::path::Path;
        let _worker_guard = super::lock(&WORKER_TEST_LOCK);
        let mut s = Session::default();
        let worker_dir = super::discover_worker_dir(&s, "FILMCRAFT_AUDIO_SEP_DIR", super::DEFAULT_WORKER_SUBDIR);
        if !Path::new(&worker_dir).join("worker.py").is_file() || !super::venv_python_path(Path::new(&worker_dir)).is_file() {
            return;
        }
        let dir = crate::temp_dir().join("filmcraft-audio-sep-e2e");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("sample.wav");
        let samples = vec![0.1f32; 48_000];
        let bytes = crate::voiceover::write_wav_f32(&samples, 48_000);
        std::fs::write(&wav, &bytes).unwrap();

        s.execute("file.newSequence", json!({"name": "Test"})).unwrap();
        let imp = s.execute("file.import", json!({"paths": [wav.to_string_lossy()]})).unwrap();
        let item = imp["items"][0].as_u64().unwrap();
        let placed = s.execute("timeline.place", json!({"item": item, "track": "A1", "seconds": 0.0})).unwrap();
        let orig_clip = placed["clips"][0].as_u64().unwrap();

        let res = s.execute("clip.separateAudio", json!({"clips": [orig_clip], "backend": "test-split", "wait": true})).unwrap();
        assert_eq!(res["stems"].as_array().unwrap().len(), 1);

        let seq = s.active_sequence().unwrap();
        assert!(!seq.find_item(filmcraft_project::ClipId(orig_clip)).unwrap().1.enabled, "original audio clip should be muted");
        let audio_clip_count: usize = seq.audio_tracks.iter().map(|t| t.items.len()).sum();
        assert_eq!(audio_clip_count, 3, "original + Voices + Game");

        s.execute("edit.undo", json!({})).unwrap();
        let seq = s.active_sequence().unwrap();
        assert!(seq.find_item(filmcraft_project::ClipId(orig_clip)).unwrap().1.enabled, "undo restores original clip");
        super::shutdown_worker();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
