//! Everything fr-compositor and its two partners must agree on, in one place:
//!  - with recorder.py: the commands it reads on stdin and the lines it prints on stdout (logs go to stderr);
//!  - with rec.js: the frame-number strip below the picture.
//!
//! tests/protocol.txt (at the top of the repository) holds an example of every command and line: this module's tests
//! check they are read and printed exactly so, and recorder.py's tests check its side of them.

use std::fmt;

/// A command from recorder.py, one per line on stdin.
#[derive(Debug, PartialEq)]
pub enum Command {
    /// record frames a .. b-1: frames are written once their range is known, and the video is complete at b-1
    Range(u32, u32),
    /// the page has drawn its last frame: give up on any still missing and finish the video now
    End,
    /// finish the video if it isn't yet, then shut down (the end of stdin counts as quit)
    Quit,
}

impl Command {
    /// None: not a command (it is answered with UNKNOWN COMMAND).
    pub fn parse(line: &str) -> Option<Command> {
        match line.split_whitespace().collect::<Vec<_>>().as_slice() {
            ["range", a, b] => match (a.parse(), b.parse()) {
                (Ok(a), Ok(b)) if a < b => Some(Command::Range(a, b)),
                _ => None,
            },
            ["end"] => Some(Command::End),
            ["quit"] => Some(Command::Quit),
            _ => None,
        }
    }
}

/// A line on stdout. recorder.py acts on every kind but Info.
#[derive(Debug, Clone, PartialEq)]
pub enum Line {
    /// Chrome may connect now
    Ready { socket: String, node: String, formats: usize, syncobj: bool },
    /// a range command was taken
    Range(u32, u32),
    /// frames written to the video so far, and frames taken in with a frame number
    Progress { written: u64, accepted: u64 },
    /// a committed buffer could not be imported into the GPU
    ImportFailed { commit: u64, error: String },
    UnknownCommand(String),
    // Once the video is finished, in this order: Stats, Scan, Missing (only if any), then one of Done, Incomplete or
    // Failed. Failed also comes at start-up if the converter can't be set up, and then the process exits with code 2.
    /// counters and per-frame timings, free text
    Stats(String),
    /// one-frame flickers among the frames written (flicker.rs), as positions from the first frame written
    Scan { scanned: u64, flagged: Vec<u32> },
    /// frames that never arrived and were filled with their predecessor
    Missing(Vec<u32>),
    Done(u64),
    /// why it ended (END, QUIT or STOPPED) and the frames written
    Incomplete { why: String, written: u64 },
    Failed(String),
    /// BUFFER, CLIENT, FIRST FRAME, NOTE, TOPLEVEL, SUMMARY, FENCE WAITS: free text for logs, which recorder.py ignores
    Info(String),
}

impl Line {
    /// Print it on stdout (Rust's stdout is line-buffered, so it leaves at once).
    pub fn print(&self) {
        println!("{self}");
    }
}

impl fmt::Display for Line {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Line::Ready { socket, node, formats, syncobj } => {
                write!(f, "READY {socket} (node {node}, {formats} dmabuf formats, syncobj {})", if *syncobj { "on" } else { "off" })
            }
            Line::Range(a, b) => write!(f, "RANGE {a} {b}"),
            Line::Progress { written, accepted } => write!(f, "PROGRESS {written} {accepted}"),
            Line::ImportFailed { commit, error } => write!(f, "IMPORT FAILED commit {commit}: {error}"),
            Line::UnknownCommand(line) => write!(f, "UNKNOWN COMMAND {line}"),
            Line::Stats(text) => write!(f, "STATS {text}"),
            Line::Scan { scanned, flagged } => write!(f, "SCAN {scanned} {}", if flagged.is_empty() { "-".into() } else { ranges(flagged) }),
            Line::Missing(frames) => write!(f, "MISSING {}", ranges(frames)),
            Line::Done(n) => write!(f, "DONE {n} frames"),
            Line::Incomplete { why, written } => write!(f, "INCOMPLETE {why}: {written} frames written"),
            Line::Failed(why) => write!(f, "FAILED {why}"),
            Line::Info(text) => write!(f, "{text}"),
        }
    }
}

/// Sorted frame numbers as ranges: [3, 4, 5, 9] -> "3-5,9".
pub fn ranges(v: &[u32]) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j + 1 < v.len() && v[j + 1] == v[j] + 1 {
            j += 1;
        }
        out.push(if i == j { format!("{}", v[i]) } else { format!("{}-{}", v[i], v[j]) });
        i = j + 1;
    }
    out.join(",")
}

/// The strip (drawn by rec.js, present mode): the window is W x (H + STRIP_ROWS); its rows H .. H + STRIP_ROWS hold
/// STRIP_BITS blocks of STRIP_BLOCK x STRIP_ROWS px from the left edge, white = 1, most significant bit first: the 20-bit
/// frame number, then its bitwise complement. A frame whose two halves don't match (e.g. Chrome's frames before
/// recording starts) carries no frame number.
pub const STRIP_ROWS: i32 = 8;
pub const STRIP_BITS: i32 = 40;
pub const STRIP_BLOCK: i32 = 8;

/// The frame number from the strip: one RGBA texel per block (its centre pixel), if the number and its complement agree.
pub fn decode_strip(texels: &[u8]) -> Option<u32> {
    let mut v: u64 = 0;
    for b in 0..STRIP_BITS as usize {
        v = (v << 1) | (texels[b * 4] > 127) as u64;
    }
    let (n, c) = ((v >> 20) as u32, (v & 0xFFFFF) as u32);
    (n ^ c == 0xFFFFF).then_some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The strip's centre texels for frame n, the way rec.js draws them (its `mark`).
    fn strip(n: u32) -> Vec<u8> {
        let lo = !n & 0xFFFFF;
        (0..STRIP_BITS as u32)
            .flat_map(|b| {
                let bit = if b < 20 { (n >> (19 - b)) & 1 } else { (lo >> (39 - b)) & 1 };
                let v = if bit == 1 { 255 } else { 0 };
                [v, v, v, 255]
            })
            .collect()
    }

    #[test]
    fn the_strip_carries_every_frame_number() {
        for n in [0, 1, 2, 59, 60, 4095, 4096, 65535, 123_456, 0xFFFFE, 0xFFFFF] {
            assert_eq!(decode_strip(&strip(n)), Some(n), "frame {n}");
        }
    }

    #[test]
    fn a_strip_that_does_not_check_out_carries_no_number() {
        assert_eq!(decode_strip(&[0; 160]), None, "all black: before recording starts");
        assert_eq!(decode_strip(&[255; 160]), None, "all white");
        let mut s = strip(1234);
        s[5 * 4] ^= 255; // one bit of the number flipped
        assert_eq!(decode_strip(&s), None);
        let mut s = strip(1234);
        s[30 * 4] ^= 255; // one bit of the complement flipped
        assert_eq!(decode_strip(&s), None);
    }

    #[test]
    fn mid_grey_texels_read_by_threshold() {
        // the encoder never sees the strip, but the GPU's sampling can soften a block's edge: 128+ is white
        let s: Vec<u8> = strip(777).iter().map(|&v| if v == 255 { 200 } else { 60 }).collect();
        assert_eq!(decode_strip(&s), Some(777));
    }

    #[test]
    fn commands() {
        assert_eq!(Command::parse("range 0 180"), Some(Command::Range(0, 180)));
        assert_eq!(Command::parse("  range 1500   1560 "), Some(Command::Range(1500, 1560)));
        assert_eq!(Command::parse("end"), Some(Command::End));
        assert_eq!(Command::parse("quit"), Some(Command::Quit));
        for bad in ["", "range", "range 5", "range 5 5", "range 9 3", "range -1 3", "range a b", "Range 0 1", "end now", "stop"] {
            assert_eq!(Command::parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn ranges_are_compact() {
        assert_eq!(ranges(&[]), "");
        assert_eq!(ranges(&[7]), "7");
        assert_eq!(ranges(&[3, 4, 5, 9]), "3-5,9");
        assert_eq!(ranges(&[0, 2, 4, 5]), "0,2,4-5");
    }

    fn shared_examples() -> String {
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/protocol.txt")).expect("tests/protocol.txt")
    }

    /// tests/protocol.txt: the commands recorder.py sends
    #[test]
    fn commands_are_read_as_in_the_shared_examples() {
        let text = shared_examples();
        let examples: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("> ")).collect();
        let ours = [Command::Range(0, 180), Command::End, Command::Quit];
        assert_eq!(examples.len(), ours.len(), "one example per command");
        for (cmd, example) in ours.into_iter().zip(examples) {
            assert_eq!(Command::parse(example), Some(cmd), "{example:?}");
        }
    }

    /// rec.js draws the strip this module reads: its constants line must say the same
    #[test]
    fn rec_js_draws_this_strip() {
        let js = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../rec.js")).expect("rec.js");
        let line = format!("const STRIP_ROWS = {STRIP_ROWS}, STRIP_BITS = {STRIP_BITS}, STRIP_BLOCK = {STRIP_BLOCK};");
        assert!(js.lines().any(|l| l == line), "rec.js should declare: {line}");
    }

    /// tests/protocol.txt: every line fr-compositor prints, as recorder.py's tests read them
    #[test]
    fn lines_are_printed_as_in_the_shared_examples() {
        let text = shared_examples();
        let examples: Vec<&str> = text.lines().filter(|l| !l.is_empty() && !l.starts_with("# ") && !l.starts_with("> ")).collect();
        let ours = [
            Line::Ready { socket: "fr-comp-4242".into(), node: "/dev/dri/renderD128".into(), formats: 31, syncobj: true },
            Line::Ready { socket: "frame-recorder-77".into(), node: "/dev/dri/renderD129".into(), formats: 12, syncobj: false },
            Line::Range(0, 180),
            Line::Progress { written: 60, accepted: 61 },
            Line::ImportFailed { commit: 7, error: "unsupported format".into() },
            Line::UnknownCommand("rnage 0 180".into()),
            Line::Stats("written 180 in 1.02 s (176.5 fps), commits converted 181".into()),
            Line::Scan { scanned: 180, flagged: vec![3, 4, 5, 9] },
            Line::Scan { scanned: 180, flagged: vec![] },
            Line::Missing(vec![100, 140, 141, 142]),
            Line::Done(180),
            Line::Incomplete { why: "END".into(), written: 120 },
            Line::Failed("picture 1281x721: width must be a multiple of 4 and >= 320, height even".into()),
            Line::Info("BUFFER #5 dmabuf 1920x1088 DrmFourcc(AB24) modifier 0x300000000606014 planes 1 on main surface 19".into()),
            Line::Info("FIRST FRAME at 400 ms (dmabuf 1920x1088 DrmFourcc(AB24) modifier 0x300000000606014 planes 1, explicit sync: true)".into()),
        ];
        assert_eq!(examples.len(), ours.len(), "one example per line kind");
        for (line, example) in ours.iter().zip(examples) {
            assert_eq!(line.to_string(), example);
        }
    }
}
