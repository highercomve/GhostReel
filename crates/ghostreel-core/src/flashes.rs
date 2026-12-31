//! Pictures that are on screen for only a few frames of a render: a black frame between two clips, a
//! sliver of the wrong shot at a cut, a caption's background that blinks. A sheet of frames taken
//! every second or two misses them, so every frame of the file is compared with the one before it.

use std::io::Read;
use std::path::Path;

use serde::Serialize;

use crate::Error;

/// The size each frame is compared at: enough to tell two shots apart, small enough to read fast.
const W: usize = 48;
const H: usize = 48;
/// A picture this short is one nobody meant to show.
const MAX_FRAMES: usize = 5;
/// Mean change of a pixel (0–255) between two frames that makes them two pictures, and how many
/// times the usual change around it that must be, so fast camera moves are not cuts.
const JUMP: f64 = 14.0;
const TIMES_USUAL: f64 = 4.0;
/// A frame darker than this (mean, 0–255) with nothing bright in it is black.
const BLACK_MEAN: f64 = 20.0;
const BLACK_PEAK: u8 = 40;
/// Closer than this to a cut, a short picture belongs to the cut (s).
const AT_CUT_S: f64 = 0.3;

/// A picture on screen for [`MAX_FRAMES`] frames or fewer.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Flash {
    /// When it starts, on the render's clock.
    pub t_s: f64,
    pub frames: usize,
    pub black: bool,
    /// The clip before the cut it sits at (1-based); none when it is inside a clip.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cut_after: Option<usize>,
}

type Frame = Vec<u8>;

fn change(a: &Frame, b: &Frame) -> f64 {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y) as f64).sum::<f64>() / a.len().max(1) as f64
}

fn is_black(f: &Frame) -> bool {
    f.iter().map(|&v| v as f64).sum::<f64>() / (f.len().max(1) as f64) < BLACK_MEAN && f.iter().all(|&v| v < BLACK_PEAK)
}

/// The short pictures in a run of frames at `fps`; `cuts`: where the clips after the first start.
fn find(frames: &[Frame], fps: f64, cuts: &[f64]) -> Vec<Flash> {
    let diffs: Vec<f64> = frames.windows(2).map(|w| change(&w[0], &w[1])).collect();
    let jumps: Vec<usize> = (0..diffs.len())
        .filter(|&i| {
            let mut around: Vec<f64> = diffs[i.saturating_sub(8)..(i + 9).min(diffs.len())].to_vec();
            around.sort_by(f64::total_cmp);
            diffs[i] > JUMP.max(TIMES_USUAL * around[around.len() / 2])
        })
        .map(|i| i + 1) // the frame the new picture starts on
        .collect();
    let mut out = Vec::new();
    // The very first and last pictures count too: a stray frame opens or closes a render as well.
    let edges: Vec<usize> = std::iter::once(0).chain(jumps).chain([frames.len()]).collect();
    for w in edges.windows(2) {
        let (a, n) = (w[0], w[1] - w[0]);
        if n == 0 || n > MAX_FRAMES || n == frames.len() {
            continue;
        }
        let t = a as f64 / fps;
        let end = w[1] as f64 / fps;
        let cut = cuts.iter().position(|&c| c > t - AT_CUT_S && c < end + AT_CUT_S);
        out.push(Flash {
            t_s: (t * 1000.0).round() / 1000.0,
            frames: n,
            black: is_black(&frames[a]),
            cut_after: cut.map(|i| i + 1),
        });
    }
    out
}

/// Compare every frame of the render at `video` with the one before it. `cuts`: where the clips after
/// the first start.
pub fn scan(ffmpeg: &Path, video: &Path, cuts: &[f64]) -> Result<Vec<Flash>, Error> {
    let fail = |e: String| Error::Preview(format!("could not read the render's frames: {e}"));
    let fps = frame_rate(video).ok_or_else(|| fail("no frame rate".into()))?;
    let mut child = crate::proc::std_command(ffmpeg)
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(video)
        .args(["-map", "0:v:0", "-vf", &format!("scale={W}:{H}:flags=area,format=gray")])
        .args(["-fps_mode", "passthrough", "-f", "rawvideo", "-"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| fail(e.to_string()))?;
    let mut raw = Vec::new();
    let read = child.stdout.take().map(|mut o| o.read_to_end(&mut raw));
    let status = child.wait().map_err(|e| fail(e.to_string()))?;
    if !status.success() || !matches!(read, Some(Ok(_))) {
        return Err(fail("ffmpeg stopped early".into()));
    }
    let frames: Vec<Frame> = raw.as_chunks::<{ W * H }>().0.iter().map(|f| f.to_vec()).collect();
    Ok(find(&frames, fps, cuts))
}

fn frame_rate(video: &Path) -> Option<f64> {
    let ffprobe = crate::doctor::locate("ffprobe")?;
    let out = crate::proc::std_command(&ffprobe)
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0"])
        .arg(video)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let (n, d) = text.trim().trim_end_matches(',').split_once('/')?;
    let (n, d): (f64, f64) = (n.parse().ok()?, d.parse().ok()?);
    (n > 0.0 && d > 0.0).then_some(n / d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured picture of its own for each `shot`, drifting a little with `t`.
    fn shot(shot: usize, t: usize) -> Frame {
        (0..W * H).map(|i| (60 + (i * (shot * 7 + 3)) % 120 + t % 3) as u8).collect()
    }
    fn run(parts: &[(usize, usize)]) -> Vec<Frame> {
        let mut out = Vec::new();
        for &(s, n) in parts {
            for t in 0..n {
                out.push(if s == 0 { vec![2; W * H] } else { shot(s, t) });
            }
        }
        out
    }

    #[test]
    fn clean_cuts_report_nothing() {
        assert!(find(&run(&[(1, 50), (2, 50), (3, 50)]), 25.0, &[2.0, 4.0]).is_empty());
        assert!(find(&run(&[(1, 50), (0, 25), (2, 50)]), 25.0, &[2.0]).is_empty(), "a one second black card is meant");
    }

    #[test]
    fn a_stray_frame_is_found_and_says_whether_it_sits_at_a_cut() {
        let f = find(&run(&[(1, 50), (0, 1), (2, 50), (3, 2), (2, 40)]), 25.0, &[2.0]);
        assert_eq!(
            f,
            vec![
                Flash { t_s: 2.0, frames: 1, black: true, cut_after: Some(1) },
                Flash { t_s: 4.04, frames: 2, black: false, cut_after: None },
            ]
        );
        let f = find(&run(&[(0, 1), (1, 50)]), 25.0, &[]);
        assert_eq!((f.len(), f[0].t_s, f[0].black), (1, 0.0, true), "the opening frame");
    }

    #[test]
    fn a_fast_move_is_not_a_run_of_flashes() {
        let pan: Vec<Frame> = (0..40).map(|t| (0..W * H).map(|i| ((i + t * 9) % 200) as u8).collect()).collect();
        assert!(find(&pan, 25.0, &[]).is_empty());
    }
}
