//! Small zooms on whoever talks: the picture steps closer (1.12, 1.25) and back at sentence starts,
//! the way an editor keeps a held face from being one still picture.
//!
//! Off unless the cut asks for it ([`Script::zooms`]) or a clip sets its own `zoom`. The steps are
//! worked out from the cut each time, never stored, and applied to the clip's [`FramePlan`]: the
//! live viewer, renders and both timeline exports read the plan, so they all zoom alike.

use std::path::Path;

use crate::Error;
use crate::db::Db;
use crate::framing::{self, CropPath, FramePlan, Framing, Keyframe, Layout, PlanSegment, Quality, Rect};
use crate::script::{Audio, AudioBed, Script, ScriptClip};

/// The furthest a clip can be zoomed in.
pub const MAX: f64 = 1.5;
/// What a cut's zooms go through, one step at a time.
const LEVELS: [f64; 3] = [1.0, 1.12, 1.25];
/// A step is held at least this long, and a clip gets none this close to its edges (s).
const HOLD_S: f64 = 4.0;
const HEAD_S: f64 = 2.5;
const TAIL_S: f64 = 2.0;
/// A clip is someone talking when a face is seen, and speech heard, for this share of it.
const TALKING_SHARE: f64 = 0.5;
/// A stretch is zoomed when a face of a size worth framing is seen for this share of it.
const FRAMED_SHARE: f64 = 0.85;
/// The face never fills more of the crop's height than this after a zoom the code chose.
const MAX_FACE: f64 = 0.5;
/// A zoom smaller than this is not worth a change of picture.
const MIN_STEP: f64 = 1.03;

/// From `start` (seconds into the clip) the clip plays at `zoom`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    pub start: f64,
    pub zoom: f64,
    /// Set by hand: applied as it is, not held back to protect the face.
    pub exact: bool,
}

/// The steps of every clip of a cut, in playing order (cards not counted). Empty = not zoomed.
pub fn steps_for_script(db: &Db, script: &Script) -> Result<Vec<Vec<Step>>, Error> {
    let mut out = Vec::new();
    let mut level = 0usize;
    for beat in &script.beats {
        for clip in &beat.clips {
            out.push(match clip.zoom {
                Some(z) if z > 1.0 => vec![Step { start: 0.0, zoom: z.min(MAX), exact: true }],
                Some(_) => Vec::new(),
                None if script.zooms && automatic(script, clip) && talks(db, clip, beat.bed.as_ref())? => {
                    let starts = step_starts(db, clip)?;
                    let ends = starts.iter().skip(1).copied().chain([clip.out_s - clip.in_s]);
                    let mut steps = Vec::new();
                    for (&start, end) in starts.iter().zip(ends) {
                        // A stretch without someone large in it (a shared screen, whatever faces it
                        // holds) plays whole and takes no turn.
                        let framed = seen(db, clip, start, end, crate::scenes::FRAMED_FACE_H)? >= FRAMED_SHARE;
                        steps.push(Step {
                            start,
                            zoom: if framed { LEVELS[level % LEVELS.len()] } else { 1.0 },
                            exact: false,
                        });
                        level += framed as usize;
                    }
                    if steps.iter().any(|s| s.zoom > 1.0) { steps } else { Vec::new() }
                }
                None => Vec::new(),
            });
        }
    }
    Ok(out)
}

/// A crop someone drew by hand is their exact choice; the cut's zooms leave it alone.
fn automatic(script: &Script, clip: &ScriptClip) -> bool {
    framing::effective(script, clip).is_none_or(|f| f.box_.is_none())
}

/// Whether the clip shows someone while they are heard: its own sound, or a bed of the same moment.
/// B-roll of people is left alone.
fn talks(db: &Db, clip: &ScriptClip, bed: Option<&AudioBed>) -> Result<bool, Error> {
    let len = clip.out_s - clip.in_s;
    let heard = match bed {
        Some(b) => b.video_id == clip.video_id && b.in_s < clip.out_s && b.out_s > clip.in_s,
        None => clip.audio == Audio::Source,
    };
    if len <= 0.0 || !heard {
        return Ok(false);
    }
    if seen(db, clip, 0.0, len, 0.0)? < TALKING_SHARE {
        return Ok(false);
    }
    let spoken: f64 = db.conn.query_row(
        "SELECT COALESCE(SUM(MIN(end_s, ?3) - MAX(start_s, ?2)), 0.0) FROM transcript_sentences
         WHERE video_id = ?1 AND start_s < ?3 AND end_s > ?2",
        rusqlite::params![clip.video_id, clip.in_s, clip.out_s],
        |r| r.get(0),
    )?;
    Ok(spoken >= TALKING_SHARE * len)
}

/// The share of `from..to` (clip seconds) with a face at least `min_h` tall (share of the picture).
fn seen(db: &Db, clip: &ScriptClip, from: f64, to: f64, min_h: f64) -> Result<f64, Error> {
    let n: i64 = db.conn.query_row(
        "SELECT COUNT(DISTINCT fb.t_s) FROM face_boxes fb JOIN face_tracks ft ON ft.id = fb.track_id
         WHERE ft.video_id = ?1 AND fb.t_s >= ?2 AND fb.t_s < ?3 AND fb.h >= ?4",
        rusqlite::params![clip.video_id, clip.in_s + from, clip.in_s + to, min_h],
        |r| r.get(0),
    )?;
    Ok(n as f64 / ((to - from) * framing::SAMPLE_HZ).max(1.0))
}

/// Where a talking clip changes step: its start, then sentence starts far enough apart.
fn step_starts(db: &Db, clip: &ScriptClip) -> Result<Vec<f64>, Error> {
    let mut st = db.conn.prepare(
        "SELECT start_s FROM transcript_sentences WHERE video_id = ?1 AND start_s > ?2 AND start_s < ?3 ORDER BY start_s",
    )?;
    let sentences = st
        .query_map(rusqlite::params![clip.video_id, clip.in_s + HEAD_S, clip.out_s - TAIL_S], |r| r.get::<_, f64>(0))?;
    let mut starts = vec![0.0];
    for s in sentences {
        let t = s? - clip.in_s;
        let last = *starts.last().unwrap_or(&0.0);
        if starts.len() == 1 || t - last >= HOLD_S {
            starts.push(t);
        }
    }
    Ok(starts)
}

/// [`framing::plan_clip`] with the clip's zoom steps applied. A clip the shape of its footage has no
/// plan of its own, so zooming it starts from the whole picture; a letterboxed one is left as it is.
#[allow(clippy::too_many_arguments)]
pub fn plan_clip(
    db: &Db,
    ffmpeg: Option<&Path>,
    path: Option<&Path>,
    video_id: i64,
    in_s: f64,
    out_s: f64,
    framing: Option<&Framing>,
    steps: &[Step],
    out_w: f64,
    out_h: f64,
) -> Result<Option<FramePlan>, Error> {
    let base = match framing {
        Some(f) => framing::plan_clip(db, ffmpeg, path, video_id, in_s, out_s, f, out_w, out_h)?,
        None => None,
    };
    if steps.is_empty() {
        return Ok(base);
    }
    let base = match base {
        Some(p) => p,
        None => match whole_picture(db, video_id, in_s, out_s, out_w, out_h)? {
            Some(p) => p,
            None => return Ok(None),
        },
    };
    Ok(Some(apply(base, steps)))
}

/// A plan that shows all of the footage, for a cut of the same shape.
fn whole_picture(
    db: &Db,
    video_id: i64,
    in_s: f64,
    out_s: f64,
    out_w: f64,
    out_h: f64,
) -> Result<Option<FramePlan>, Error> {
    let Some((src_w, src_h)) = framing::video_size(db, video_id)? else { return Ok(None) };
    if framing::needs_crop(src_w, src_h, out_w, out_h) {
        return Ok(None);
    }
    let Some(input) = framing::load_input(db, video_id, in_s, out_s, None)? else { return Ok(None) };
    let all = Framing { layout: Layout::Fit, ..Default::default() };
    let mut plan = framing::plan(&input, &all, out_w, out_h);
    // Fitted, the plan is already cut where the picture changes between people and a shared screen.
    for seg in &mut plan.segments {
        seg.layout = Layout::Fixed;
        seg.paths = vec![CropPath {
            w: src_w,
            h: src_h,
            keyframes: vec![Keyframe { t: seg.start, x: 0.0, y: 0.0, cut: seg.start > 0.0 }],
            shots: Vec::new(),
        }];
    }
    plan.layout = Layout::Fixed;
    Ok(Some(plan))
}

/// Cut the plan's stretches at the steps and bring each one's crop in. Stretches of two pictures, or
/// of the whole picture fitted in the frame, have no one crop to bring in and stay as they are.
pub fn apply(mut plan: FramePlan, steps: &[Step]) -> FramePlan {
    let mut out: Vec<PlanSegment> = Vec::new();
    for seg in std::mem::take(&mut plan.segments) {
        let single = matches!(seg.layout, Layout::FollowSpeaker | Layout::Fixed) && seg.paths.len() == 1;
        if !single {
            out.push(seg);
            continue;
        }
        let mut edges = vec![seg.start];
        edges.extend(steps.iter().map(|s| s.start).filter(|t| *t > seg.start + 0.5 && *t < seg.end - 0.5));
        edges.push(seg.end);
        for w in edges.windows(2) {
            let (a, b) = (w[0], w[1]);
            // The step in force once the stretch is under way: one starting a moment into it counts.
            let Some(step) = steps.iter().rev().find(|s| s.start <= a + 0.5).or(steps.first()) else { continue };
            let path = piece(&seg.paths[0], a, b, out.is_empty());
            // Only people are zoomed on: a shared screen cropped is a screen no one can read.
            let (path, zoom) = if step.exact || seg.scene.has_people() {
                bring_in(&plan, &seg.quality, path, *step)
            } else {
                (path, 1.0)
            };
            let quality = Quality { face_frac: seg.quality.face_frac * zoom, ..seg.quality };
            out.push(PlanSegment { start: a, end: b, paths: vec![path], quality, ..seg.clone() });
        }
    }
    plan.segments = out;
    plan
}

/// The part of a path between `a` and `b` (clip seconds, kept).
fn piece(path: &CropPath, a: f64, b: f64, first: bool) -> CropPath {
    let (x, y) = path.at(a);
    let mut keyframes = vec![Keyframe { t: a, x, y, cut: !first }];
    keyframes.extend(path.keyframes.iter().filter(|k| k.t > a + 1e-6 && k.t < b).copied());
    // The point a move is heading for may lie past `b`: stop where the move is by then.
    if path.keyframes.iter().any(|k| k.t >= b && !k.cut) {
        let (x, y) = path.at(b);
        keyframes.push(Keyframe { t: b, x, y, cut: false });
    }
    CropPath { keyframes, ..path.clone() }
}

/// Shrink a crop by the step's zoom around the face, and how far it went.
fn bring_in(plan: &FramePlan, quality: &Quality, mut path: CropPath, step: Step) -> (CropPath, f64) {
    let whole = path.w >= plan.src_w - 1.0;
    let faces = if whole { faces_box(plan) } else { None };
    let mut zoom = step.zoom;
    if !step.exact {
        zoom = zoom.min(path.h / (framing::MIN_CROP_FRAC * plan.src_h));
        if quality.face_frac > 0.0 {
            zoom = zoom.min(MAX_FACE / quality.face_frac);
        }
        if let Some((_, b)) = &faces {
            zoom = zoom.min(path.w / b.w).min(path.h / b.h);
        }
    }
    if zoom < MIN_STEP {
        return (path, 1.0);
    }
    let even = |v: f64| (v / 2.0).round() * 2.0;
    let (w, h) = (even(path.w / zoom), even(path.h / zoom));
    for k in &mut path.keyframes {
        // The eyes stay where they were on screen; the picture grows around them.
        let (fx, fy) = match &faces {
            Some(((cx, cy), _)) => ((cx - k.x) / path.w, (cy - k.y) / path.h),
            None => (0.5, framing::EYE_LINE),
        };
        k.x += fx.clamp(0.0, 1.0) * (path.w - w);
        k.y += fy.clamp(0.0, 1.0) * (path.h - h);
        if let Some((_, b)) = faces.as_ref().filter(|(_, b)| b.w <= w && b.h <= h) {
            k.x = k.x.clamp(b.x + b.w - w, b.x);
            k.y = k.y.clamp(b.y + b.h - h, b.y);
        }
        k.x = k.x.clamp(0.0, (plan.src_w - w).max(0.0)).round();
        k.y = k.y.clamp(0.0, (plan.src_h - h).max(0.0)).round();
    }
    path.w = w;
    path.h = h;
    (path, zoom)
}

/// The people in a whole picture: the middle of their eye lines, and a box around their heads with
/// some air (source pixels). None when no one is seen long enough.
fn faces_box(plan: &FramePlan) -> Option<((f64, f64), Rect)> {
    let there = plan.subjects.iter().filter(|s| s.presence >= framing::MIN_PRESENCE);
    let biggest = there.clone().map(|s| s.median_h).fold(0.0, f64::max);
    let kept: Vec<_> =
        there.filter(|s| s.median_h >= framing::MIN_SUBJECT_SIZE * biggest && s.median_h > 0.0).collect();
    if kept.is_empty() {
        return None;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    let (mut ex, mut ey) = (0.0, 0.0);
    for s in &kept {
        let (cx, cy, h) = (s.median_cx * plan.src_w, s.median_cy * plan.src_h, s.median_h * plan.src_h);
        x0 = x0.min(cx - h);
        x1 = x1.max(cx + h);
        y0 = y0.min(cy - h);
        y1 = y1.max(cy + h);
        ex += cx / kept.len() as f64;
        ey += (cy - 0.1 * h) / kept.len() as f64;
    }
    let (x0, y0) = (x0.max(0.0), y0.max(0.0));
    let (x1, y1) = (x1.min(plan.src_w), y1.min(plan.src_h));
    Some(((ex, ey), Rect { x: x0, y: y0, w: (x1 - x0).max(1.0), h: (y1 - y0).max(1.0) }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::SubjectSummary;
    use crate::scenes::Scene;

    fn db_talking(faces: bool) -> Db {
        let db = Db::open_in_memory().unwrap();
        db.conn
            .execute_batch(
                "INSERT INTO videos(id, content_hash, size, duration_s, fps, has_audio, width, height)
                   VALUES (1, 'h', 1, 60.0, 25.0, 1, 1920, 1080);
                 INSERT INTO transcript_sentences(video_id, start_s, end_s, text) VALUES
                   (1, 10.0, 13.0, 'One.'), (1, 13.2, 15.0, 'Two.'), (1, 15.1, 18.0, 'Three.'), (1, 18.2, 22.0, 'Four.');",
            )
            .unwrap();
        if faces {
            db.conn
                .execute(
                    "INSERT INTO face_tracks(id, video_id, start_s, end_s, n_faces, mean_embedding, avg_box_h)
                 VALUES (1, 1, 10.0, 22.0, 60, x'00', 0.25)",
                    [],
                )
                .unwrap();
            for i in 0..60 {
                db.conn
                    .execute(
                        "INSERT INTO face_boxes(track_id, t_s, x, y, w, h, landmarks_json, cut_off, score, sharpness)
                         VALUES (1, ?1, 0.6, 0.2, 0.1, 0.25, '[]', 0, 0.9, 1.0)",
                        [10.0 + i as f64 * 0.2],
                    )
                    .unwrap();
            }
        }
        db
    }

    fn cut(json: &str) -> Script {
        serde_json::from_str(json).unwrap()
    }

    const TALK: &str = r#"{"title":"t","width":1920,"height":1080,"zooms":true,"beats":[{"id":"a","purpose":"p",
        "clips":[{"video_id":1,"in_s":10,"out_s":22}]}]}"#;

    #[test]
    fn nothing_zooms_until_it_is_asked_for() {
        let mut s = cut(TALK);
        s.zooms = false;
        assert_eq!(steps_for_script(&db_talking(true), &s).unwrap(), vec![Vec::new()]);
        assert!(!serde_json::to_string(&s).unwrap().contains("zoom"), "an old cut is written as it was");
    }

    #[test]
    fn a_talking_clip_steps_at_sentence_starts_held_long_enough() {
        let steps = &steps_for_script(&db_talking(true), &cut(TALK)).unwrap()[0];
        let at: Vec<(f64, f64)> = steps.iter().map(|s| ((s.start * 10.0).round() / 10.0, s.zoom)).collect();
        assert_eq!(at, vec![(0.0, 1.0), (3.2, 1.12), (8.2, 1.25)]);
    }

    #[test]
    fn a_stretch_with_only_small_faces_plays_whole_and_takes_no_turn() {
        let db = db_talking(true);
        // From 13.2 s the picture is a shared screen with a small face in it.
        db.conn.execute("UPDATE face_boxes SET h = 0.07 WHERE t_s >= 13.2 AND t_s < 18.2", []).unwrap();
        let steps = &steps_for_script(&db, &cut(TALK)).unwrap()[0];
        assert_eq!(steps.iter().map(|s| s.zoom).collect::<Vec<_>>(), vec![1.0, 1.0, 1.12]);
    }

    #[test]
    fn broll_and_clips_without_a_face_stay_still_and_a_clip_can_opt_out_or_in() {
        assert!(steps_for_script(&db_talking(false), &cut(TALK)).unwrap()[0].is_empty(), "no face seen");
        let mut s = cut(TALK);
        s.beats[0].clips[0].audio = Audio::Mute;
        assert!(steps_for_script(&db_talking(true), &s).unwrap()[0].is_empty(), "muted: b-roll of a person");
        let mut s = cut(TALK);
        s.beats[0].clips[0].zoom = Some(1.0);
        assert!(steps_for_script(&db_talking(true), &s).unwrap()[0].is_empty(), "this clip opted out");
        s.zooms = false;
        s.beats[0].clips[0].zoom = Some(1.2);
        assert_eq!(
            steps_for_script(&db_talking(false), &s).unwrap()[0],
            vec![Step { start: 0.0, zoom: 1.2, exact: true }]
        );
    }

    #[test]
    fn a_whole_picture_zooms_on_the_face_and_stays_inside_the_footage() {
        let db = db_talking(true);
        let s = cut(TALK);
        let steps = steps_for_script(&db, &s).unwrap();
        let plan = plan_clip(&db, None, None, 1, 10.0, 22.0, None, &steps[0], 1920.0, 1080.0).unwrap().unwrap();
        assert_eq!(plan.segments.len(), 3);
        assert_eq!((plan.segments[0].start, plan.segments[2].end), (0.0, 12.0), "no part of the clip is lost");
        let first = &plan.segments[0].paths[0];
        assert_eq!((first.w, first.h), (1920.0, 1080.0), "the first step is the whole picture");
        let last = &plan.segments[2].paths[0];
        assert!((last.w / last.h - 16.0 / 9.0).abs() < 0.01 && (1920.0 / last.w - 1.25).abs() < 0.01, "{last:?}");
        for seg in &plan.segments {
            let p = &seg.paths[0];
            for k in &p.keyframes {
                assert!(k.x >= 0.0 && k.y >= 0.0 && k.x + p.w <= 1920.0 && k.y + p.h <= 1080.0, "{k:?}");
                // The face (0.6..0.7 across, 0.2..0.45 down) is never cut.
                assert!(k.x <= 1152.0 && k.x + p.w >= 1344.0 && k.y <= 216.0 && k.y + p.h >= 486.0, "{k:?}");
            }
        }
        assert!(
            plan_clip(&db, None, None, 1, 10.0, 22.0, None, &[], 1920.0, 1080.0).unwrap().is_none(),
            "no zoom, no plan"
        );
        assert!(
            plan_clip(&db, None, None, 1, 10.0, 22.0, None, &steps[0], 1080.0, 1920.0).unwrap().is_none(),
            "a letterboxed clip is left as it is"
        );
    }

    #[test]
    fn two_people_at_the_edges_hold_the_zoom_back() {
        let who = |index: usize, cx: f64| SubjectSummary {
            index,
            person_id: None,
            median_cx: cx,
            median_cy: 0.4,
            median_h: 0.2,
            presence: 1.0,
        };
        let db = db_talking(true);
        let mut plan = whole_picture(&db, 1, 10.0, 22.0, 1920.0, 1080.0).unwrap().unwrap();
        plan.subjects = vec![who(0, 0.12), who(1, 0.88)];
        let steps = [Step { start: 0.0, zoom: 1.25, exact: false }];
        assert_eq!(apply(plan.clone(), &steps).segments[0].paths[0].w, 1920.0, "both would be cut");
        let by_hand = [Step { exact: true, ..steps[0] }];
        assert!(apply(plan, &by_hand).segments[0].paths[0].w < 1600.0, "a zoom set by hand is applied");
    }

    #[test]
    fn a_shared_screen_is_never_zoomed_unless_by_hand() {
        let db = db_talking(true);
        let mut plan = whole_picture(&db, 1, 10.0, 22.0, 1920.0, 1080.0).unwrap().unwrap();
        for seg in &mut plan.segments {
            seg.scene = Scene::ScreenShare;
        }
        let steps = [Step { start: 0.0, zoom: 1.25, exact: false }];
        assert!(apply(plan.clone(), &steps).segments.iter().all(|s| s.paths[0].w == 1920.0));
        let by_hand = [Step { exact: true, ..steps[0] }];
        assert!(apply(plan, &by_hand).segments[0].paths[0].w < 1920.0);
    }
}
