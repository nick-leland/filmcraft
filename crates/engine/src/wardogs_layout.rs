//! Clip ▸ Apply Wardogs Vertical Layout (1080x1920 5-layer GPU-accelerated HUD layout).
//!
//! Duplicates each selected video clip onto V2–V5 at the exact same start time and duration
//! (keeping all existing audio tracks untouched), applies the exact Motion + Crop settings from
//! the Wardogs vertical layout, and switches the sequence to 1080x1920 when `setVertical` is true.
//! Because every layer is a direct media clip, Crop + Motion run 100% on the GPU compositor.

use std::sync::Arc;

use filmcraft_geom::Vec2;
use filmcraft_project::{ClipId, EffectInstance, ParamValue, Track, TrackId, TrackItem, TrackKind, find_effect};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, NamedKeys, bad, bool_p, clips_p, has_seq};
use crate::{EngineError, Result, Session};

#[derive(Clone, Copy)]
struct CropSpec {
    left: f64,
    top: f64,
    right: f64,
    bottom: f64,
}

#[derive(Clone, Copy)]
struct LayerSpec {
    anchor: (f64, f64),
    position: (f64, f64),
    scale: f64,
    crop: Option<CropSpec>,
}

/// Exact 5-layer Wardogs 1080x1920 HUD layout (for 1920x1080 gameplay footage).
const WARDOGS_LAYERS: [LayerSpec; 5] = [
    // V1: full gameplay background
    LayerSpec { anchor: (960.0, 540.0), position: (548.0, 957.603_031_463_314_8), scale: 178.221_671_104_431_15, crop: None },
    // V2: top-right HUD cutout (updated crop & position)
    LayerSpec {
        anchor: (1_788.497_873_087_718_7, 44.645_326_434_673_976),
        position: (753.356_044_852_810_2, 77.755_112_808_708_42),
        scale: 258.388_342_857_360_84,
        crop: Some(CropSpec { left: 87.833_335_876_464_84, top: 1.333_335_876_464_843_8, right: 0.166_664_123_535_156_25, bottom: 94.666_671_752_929_69 }),
    },
    // V3: top-left HUD cutout
    LayerSpec {
        anchor: (960.0, 540.0),
        position: (1_675.333_343_505_859_4, 1_062.933_343_505_859_3),
        scale: 178.221_671_104_431_15,
        crop: Some(CropSpec { left: 1.833_335_876_464_843_8, top: 3.0, right: 80.0, bottom: 85.000_007_629_394_53 }),
    },
    // V4: mid-left HUD cutout
    LayerSpec {
        anchor: (960.0, 540.0),
        position: (1_725.333_374_023_437_5, 1_776.936_313_934_018),
        scale: 186.221_671_104_431_15,
        crop: Some(CropSpec { left: 1.666_664_123_535_156_2, top: 45.5, right: 80.833_328_247_070_31, bottom: 40.333_335_876_464_844 }),
    },
    // V5: bottom-right HUD cutout
    LayerSpec {
        anchor: (960.0, 540.0),
        position: (-602.666_656_494_140_6, 1_024.936_374_969_174_3),
        scale: 178.221_671_104_431_15,
        crop: Some(CropSpec { left: 85.666_671_752_929_69, top: 83.500_007_629_394_53, right: 0.833_335_876_464_843_8, bottom: 3.5 }),
    },
];

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: "clip.applyWardogsLayout",
        label: "Apply Wardogs Vertical Layout",
        menu: &["Clip"],
        shortcut: None,
        params: r#"{"clips":[id]?,"setVertical":bool=true,"group":bool=true}"#,
        enabled: has_video_selection,
        run: apply_cmd,
        journal: true,
        named: NamedKeys::CLIPS,
    }]
}

fn has_video_selection(s: &Session) -> std::result::Result<(), String> {
    has_seq(s)?;
    let q = s.active_sequence().ok_or("no sequence is open")?;
    let any = s.state.selection.iter().any(|c| q.find_item(*c).is_some_and(|(t, _)| q.track(t).is_some_and(|t| t.kind == TrackKind::Video)));
    if any { Ok(()) } else { Err("select a video clip in the timeline".into()) }
}

fn set_param(effect: &mut EffectInstance, id: &str, value: ParamValue) {
    if let Some(p) = effect.params.get_mut(id) {
        p.value = value;
        p.keyframes.clear();
    }
}

fn apply_layer_effects(clip: &mut TrackItem, spec: LayerSpec) {
    if let Some(motion) = clip.effect_mut("motion") {
        motion.enabled = true;
        set_param(motion, "anchor", ParamValue::Vec2(Vec2::new(spec.anchor.0, spec.anchor.1)));
        set_param(motion, "position", ParamValue::Vec2(Vec2::new(spec.position.0, spec.position.1)));
        set_param(motion, "scale", ParamValue::Float(spec.scale));
        set_param(motion, "uniform_scale", ParamValue::Bool(true));
        set_param(motion, "rotation", ParamValue::Float(0.0));
    }
    clip.effects.retain(|e| e.effect != "crop");
    if let Some(c) = spec.crop
        && let Some(def) = find_effect("crop")
    {
        let mut crop = def.instance();
        crop.enabled = true;
        set_param(&mut crop, "left", ParamValue::Float(c.left));
        set_param(&mut crop, "top", ParamValue::Float(c.top));
        set_param(&mut crop, "right", ParamValue::Float(c.right));
        set_param(&mut crop, "bottom", ParamValue::Float(c.bottom));
        set_param(&mut crop, "zoom", ParamValue::Bool(false));
        set_param(&mut crop, "feather", ParamValue::Float(0.0));
        clip.effects.push(crop);
    }
}

fn ensure_video_tracks(seq: &mut filmcraft_project::Sequence, next_id: &mut u64, needed: usize) -> Vec<TrackId> {
    while seq.video_tracks.len() < needed {
        let idx = seq.video_tracks.len() + 1;
        let id = TrackId(*next_id);
        *next_id += 1;
        let mut t = Track::new(id, TrackKind::Video, format!("Video {idx}"));
        t.sync_lock = true;
        seq.video_tracks.push(t);
    }
    seq.video_tracks.iter().map(|t| t.id).collect()
}

fn apply_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let set_vertical = bool_p(p, "setVertical").unwrap_or(true);
    let do_group = bool_p(p, "group").unwrap_or(true);

    let chosen: Vec<ClipId> = {
        let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
        clips_p(s, p).into_iter().filter(|c| seq.find_item(*c).is_some_and(|(t, _)| seq.track(t).is_some_and(|t| t.kind == TrackKind::Video))).collect()
    };
    if chosen.is_empty() {
        return Err(bad("clip.applyWardogsLayout", "select at least one video clip in the timeline"));
    }

    let source_count = chosen.len();
    let media = s.media.clone();
    let created = s.edit("Apply Wardogs Vertical Layout", move |pr, st| {
        let snapshot = Arc::new(pr.clone());
        let rate = pr.sequence(seq_id).ok_or(EngineError::NoSequence)?.settings.frame_rate;
        let mut next = pr.next_id;
        let max_track_idx = {
            let seq = pr.sequence(seq_id).ok_or(EngineError::NoSequence)?;
            chosen.iter().filter_map(|c| seq.find_item(*c).and_then(|(tid, _)| seq.video_tracks.iter().position(|t| t.id == tid))).max().unwrap_or(0)
        };
        let tracks = {
            let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
            if set_vertical {
                seq.settings.width = 1080;
                seq.settings.height = 1920;
            }
            ensure_video_tracks(seq, &mut next, max_track_idx + 5)
        };

        let mut placements: Vec<(TrackId, TrackItem)> = Vec::new();
        let mut all_ids: Vec<ClipId> = Vec::new();

        for &cid in &chosen {
            let base = {
                let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
                let Some((orig_tid, orig)) = seq.find_item_mut(cid) else { continue };
                let link = orig.link.unwrap_or_else(|| {
                    let l = next;
                    next += 1;
                    orig.link = Some(l);
                    l
                });
                let group = if do_group {
                    Some(orig.group.unwrap_or_else(|| {
                        let g = next;
                        next += 1;
                        orig.group = Some(g);
                        g
                    }))
                } else {
                    orig.group
                };
                apply_layer_effects(orig, WARDOGS_LAYERS[0]);
                all_ids.push(orig.id);
                let orig_clone = orig.clone();
                let base_idx = tracks.iter().position(|t| *t == orig_tid).unwrap_or(0);
                (orig_clone, base_idx, link, group)
            };

            let (template_clip, base_idx, link, group) = base;
            for layer_idx in 1..5 {
                let mut copy = template_clip.clone();
                copy.id = ClipId(next);
                next += 1;
                copy.link = Some(link);
                copy.group = group;
                apply_layer_effects(&mut copy, WARDOGS_LAYERS[layer_idx]);
                placements.push((tracks[base_idx + layer_idx], copy));
            }
        }

        let durations = |id| crate::media_duration(&snapshot, &media, id);
        let starts = |id| crate::media_start(&snapshot, id);
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        let mut ctx = filmcraft_edit::EditCtx { next_id: &mut next, media_duration: &durations, media_start: &starts, min_duration: rate.frame_duration() };
        let placed = filmcraft_edit::overwrite(seq, placements, &mut ctx)?;
        all_ids.extend(placed);
        pr.next_id = next;
        st.selection = all_ids.clone();
        Ok(all_ids)
    })?;

    s.toast(format!("Applied Wardogs 5-layer vertical layout ({source_count} clip(s))"));
    Ok(json!({
        "clips": created.iter().map(|c| c.0).collect::<Vec<_>>(),
        "sourceClips": source_count,
    }))
}

#[cfg(test)]
mod tests {
    use filmcraft_project::TrackKind;
    use serde_json::json;

    use crate::Session;

    #[test]
    fn wardogs_layout_duplicates_onto_five_tracks_and_undoes_cleanly() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let before_audio: Vec<_> = s.active_sequence().unwrap().audio_tracks.clone();
        let first_v1 = s.active_sequence().unwrap().video_tracks[0].items[0].clone();
        s.execute("timeline.select", json!({"clips": [first_v1.id.0]})).unwrap();

        let out = s.execute("clip.applyWardogsLayout", json!({})).unwrap();
        assert_eq!(out["sourceClips"], 1);
        assert_eq!(out["clips"].as_array().unwrap().len(), 5);

        let seq = s.active_sequence().unwrap();
        assert_eq!((seq.settings.width, seq.settings.height), (1080, 1920));
        assert!(seq.video_tracks.len() >= 5);
        for track_idx in 0..5 {
            let clip = seq.video_tracks[track_idx].items.iter().find(|it| it.start == first_v1.start).expect("layer placed");
            assert_eq!(clip.duration, first_v1.duration);
            assert_eq!(clip.source_in, first_v1.source_in);
            assert_eq!(clip.effect("crop").is_some(), track_idx > 0);
        }
        assert_eq!(seq.audio_tracks, before_audio, "audio tracks stay untouched");
        seq.check().unwrap();

        // One Undo reverts all 5 layers and sequence dimensions.
        s.execute("edit.undo", json!({})).unwrap();
        let seq = s.active_sequence().unwrap();
        assert_ne!((seq.settings.width, seq.settings.height), (1080, 1920));
        assert!(seq.video_tracks.iter().all(|t| t.kind == TrackKind::Video));
    }

    #[test]
    fn wardogs_layout_disabled_without_video_selection() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        s.execute("timeline.select", json!({"clips": []})).unwrap();
        assert!(!s.is_enabled("clip.applyWardogsLayout"));
        assert!(s.execute("clip.applyWardogsLayout", json!({})).is_err());
    }
}
