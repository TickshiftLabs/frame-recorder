//! One-frame flickers: frame-recorder's one definition of them. It is used on the frames as they are recorded
//! (capture.rs) and on finished videos (`fr-compositor --scan-luma`, which recorder.py feeds a video's decoded luma).
//!
//! A one-frame flicker is a frame unlike both neighbours while the neighbours agree with each other: the mark of a
//! dropped draw call (something vanishes for exactly one frame). Each frame is reduced to a thumbnail of about 160 x 90
//! luma values, each the mean of a block of the picture. With d = the mean absolute difference of two thumbnails,
//! frame i is flagged when min(d(i-1, i), d(i, i+1)) > 3 d(i-1, i+1) + 1.5.

pub struct Scan {
    w: usize,
    tw: usize,
    th: usize,
    bx: usize,
    by: usize,
    /// every `step`-th row of a block is read: all 12 at 1080p, 12 of 24 at 4K (reading the frame is what costs time)
    step: usize,
    /// column sums of the rows of one block; u16 holds 257 rows of 255, and adds up 16 or 32 pixels per instruction
    cols: Vec<u16>,
    /// the two frames before the current one, oldest first, and the difference between them
    a: Vec<u8>,
    b: Vec<u8>,
    d_ab: f64,
    scanned: u64,
}

impl Scan {
    /// A scan of frames of w x h luma values.
    pub fn new(w: usize, h: usize) -> Scan {
        let (bx, by) = ((w / 160).max(1), (h / 90).clamp(1, 257));
        let (tw, th) = (w / bx, (h / by).min(90 * 4));
        Scan { w, tw, th, bx, by, step: (by / 12).max(1), cols: vec![0; tw * bx], a: Vec::new(), b: Vec::new(), d_ab: 0.0, scanned: 0 }
    }

    /// The next frame's luma plane: w x h bytes, row after row (at least that many; more are ignored). Returns the frame
    /// this one shows to be a flicker, if any: frame n - 1, judged once frame n is in. The first and last frames of a
    /// scan are never flagged.
    pub fn push(&mut self, luma: &[u8]) -> Option<u64> {
        let cur = self.thumbnail(luma);
        let n = self.scanned; // the position of `cur`; `b` is frame n - 1
        let d_bc = if n >= 1 { diff(&self.b, &cur) } else { 0.0 };
        let flagged = (n >= 2 && is_flicker(self.d_ab, d_bc, diff(&self.a, &cur))).then(|| n - 1);
        self.a = std::mem::replace(&mut self.b, cur);
        self.d_ab = d_bc;
        self.scanned += 1;
        flagged
    }

    /// Frames pushed so far.
    pub fn scanned(&self) -> u64 {
        self.scanned
    }

    /// About 160 x 90 block means of the luma plane.
    fn thumbnail(&mut self, luma: &[u8]) -> Vec<u8> {
        let area = (self.bx * self.by.div_ceil(self.step)) as u32;
        let mut cur = vec![0u8; self.tw * self.th];
        for ty in 0..self.th {
            self.cols.fill(0);
            for y in (ty * self.by..(ty + 1) * self.by).step_by(self.step) {
                let row = &luma[y * self.w..y * self.w + self.cols.len()];
                for (c, &p) in self.cols.iter_mut().zip(row) {
                    *c += p as u16;
                }
            }
            for (o, block) in cur[ty * self.tw..(ty + 1) * self.tw].iter_mut().zip(self.cols.chunks_exact(self.bx)) {
                *o = ((block.iter().map(|&c| c as u32).sum::<u32>() + area / 2) / area) as u8;
            }
        }
        cur
    }
}

/// The rule, on three frames a, b, c in a row: b is a one-frame flicker when it is unlike both neighbours while they
/// agree with each other.
fn is_flicker(d_ab: f64, d_bc: f64, d_ac: f64) -> bool {
    d_ab.min(d_bc) > 3.0 * d_ac + 1.5
}

/// The mean absolute difference of two thumbnails.
fn diff(x: &[u8], y: &[u8]) -> f64 {
    let s: u64 = x.iter().zip(y).map(|(&p, &q)| p.abs_diff(q) as u64).sum();
    s as f64 / x.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 640;
    const H: usize = 360;

    fn flat(v: u8) -> Vec<u8> {
        vec![v; W * H]
    }

    /// a flat frame with its lower half at `low` (a dropped draw call blanks part of the picture)
    fn half(v: u8, low: u8) -> Vec<u8> {
        let mut f = flat(v);
        f[W * H / 2..].fill(low);
        f
    }

    fn flagged(w: usize, h: usize, frames: &[Vec<u8>]) -> Vec<u64> {
        let mut s = Scan::new(w, h);
        let out = frames.iter().filter_map(|f| s.push(f)).collect();
        assert_eq!(s.scanned(), frames.len() as u64);
        out
    }

    #[test]
    fn a_frame_unlike_both_neighbours_is_flagged() {
        let v = [flat(120), flat(120), flat(120), flat(30), flat(120), flat(120)];
        assert_eq!(flagged(W, H, &v), vec![3]);
    }

    #[test]
    fn part_of_the_picture_vanishing_for_one_frame_is_flagged() {
        let v = [flat(120), flat(121), half(122, 16), flat(123), flat(124)];
        assert_eq!(flagged(W, H, &v), vec![2]);
    }

    #[test]
    fn steady_change_is_not_a_flicker() {
        let v: Vec<_> = (0..60).map(|i| flat(40 + 3 * i as u8)).collect();
        assert_eq!(flagged(W, H, &v), Vec::<u64>::new());
    }

    #[test]
    fn a_cut_is_not_a_flicker() {
        let v = [flat(120), flat(120), flat(120), flat(30), flat(30), flat(30)];
        assert_eq!(flagged(W, H, &v), Vec::<u64>::new());
    }

    #[test]
    fn the_first_and_last_frames_are_never_flagged() {
        let v = [flat(30), flat(120), flat(120), flat(30)];
        assert_eq!(flagged(W, H, &v), Vec::<u64>::new());
    }

    #[test]
    fn a_change_below_the_threshold_is_not_flagged() {
        // d = 1 against its neighbours, which agree: 1 > 3 * 0 + 1.5 is false
        let v = [flat(120), flat(120), flat(121), flat(120), flat(120)];
        assert_eq!(flagged(W, H, &v), Vec::<u64>::new());
        let v = [flat(120), flat(120), flat(122), flat(120), flat(120)];
        assert_eq!(flagged(W, H, &v), vec![2]);
    }

    #[test]
    fn a_flicker_on_top_of_motion_is_flagged_only_when_the_neighbours_agree() {
        // neighbours 4 apart: the 60-level drop in between stands out (60 > 3 * 4 + 1.5)
        let v = [flat(100), flat(102), flat(44), flat(106), flat(108)];
        assert_eq!(flagged(W, H, &v), vec![2]);
        // fast motion: neighbours 30 apart, the middle frame in step with them
        let v = [flat(30), flat(60), flat(90), flat(120), flat(150)];
        assert_eq!(flagged(W, H, &v), Vec::<u64>::new());
    }

    #[test]
    fn thumbnails_are_block_means() {
        // a 1-pixel checkerboard of 0 and 255 averages to mid-grey: next to flat 127/128 frames it is no flicker
        let mut cb = vec![0u8; 1920 * 1080];
        for y in 0..1080 {
            for x in 0..1920 {
                cb[y * 1920 + x] = if (x + y) % 2 == 0 { 255 } else { 0 };
            }
        }
        let v = [vec![128u8; 1920 * 1080], vec![128u8; 1920 * 1080], cb, vec![128u8; 1920 * 1080], vec![128u8; 1920 * 1080]];
        assert_eq!(flagged(1920, 1080, &v), Vec::<u64>::new());
    }

    #[test]
    fn any_picture_size_works() {
        for (w, h) in [(1, 1), (100, 50), (160, 90), (1281, 721), (1920, 1080), (3840, 2160), (7680, 4320)] {
            let v = [vec![120u8; w * h], vec![120u8; w * h], vec![20u8; w * h], vec![120u8; w * h]];
            assert_eq!(flagged(w, h, &v), vec![2], "{w}x{h}");
        }
    }
}
