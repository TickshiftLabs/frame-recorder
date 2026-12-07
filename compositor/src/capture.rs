//! The recording path: every frame Chrome commits is converted to NV12 on the GPU, its frame number is read from the
//! strip rec.js draws below the picture, and a writer thread hands the frames to ffmpeg strictly in frame order.
//!
//! The strip (the contract with rec.js, present mode): the window is W x (H + 8); rows H..H+8 hold 40 blocks of 8 x 8 px,
//! white = 1, most significant bit first: the 20-bit frame index, then its bitwise complement. A frame whose two halves
//! don't match (e.g. Chrome's frames before recording starts) carries no frame number and is ignored.
//!
//! Per frame, on the GPU, into one RGBA8 texture of W/4 x (H * 3/2 + 1) texels, read back with a single glReadPixels:
//!   rows 0 .. H          luma, 4 bytes per texel        (same maths as rec.js FS_NV12: BT.709, limited range)
//!   rows H .. 3H/2       U0 V0 U1 V1 per texel, each the mean of a 2 x 2 block
//!   row  3H/2            texel i = the strip pixel at the centre of block i
//! so the first W * H * 3/2 bytes are exactly an NV12 frame. Readback goes through a ring of pixel buffer objects with
//! fences, so the GPU work of several frames overlaps; Chrome's buffer is held (not released) until its fence signals.

use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::Write,
    os::fd::{FromRawFd, RawFd},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc, Mutex,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use smithay::backend::renderer::{
    gles::{ffi, GlesRenderer, GlesTexture},
    utils::Buffer,
};

pub const STRIP_ROWS: i32 = 8;
const STRIP_BITS: i32 = 40;
const SLOTS: usize = 4;
/// how far frames may run ahead of a missing one before it is given up on (filled with its predecessor)
const REORDER_LIMIT: usize = 90;

const VS: &str = "#version 300 es
void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2. - 1., 0., 1.); }
";
const FS: &str = "#version 300 es
precision highp float;
precision highp int;
uniform sampler2D img; uniform int plane; uniform int H; uniform int stripRow; uniform int stripBits;
out vec4 o;
const vec3 KY = vec3(.2126, .7152, .0722), KU = vec3(-.114572, -.385428, .5), KV = vec3(.5, -.454153, -.045847);
float luma(ivec2 q) { return (16. + 219. * dot(texelFetch(img, q, 0).rgb, KY)) / 255.; }
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  if (plane == 0) { int x = p.x * 4; o = vec4(luma(ivec2(x, p.y)), luma(ivec2(x + 1, p.y)), luma(ivec2(x + 2, p.y)), luma(ivec2(x + 3, p.y))); return; }
  if (plane == 1) {
    int y = (p.y - H) * 2; vec4 r;
    for (int k = 0; k < 2; k++) {
      ivec2 q = ivec2((p.x * 2 + k) * 2, y);
      vec3 c = .25 * (texelFetch(img, q, 0).rgb + texelFetch(img, q + ivec2(1, 0), 0).rgb + texelFetch(img, q + ivec2(0, 1), 0).rgb + texelFetch(img, q + ivec2(1, 1), 0).rgb);
      r[k * 2] = (128. + 224. * dot(c, KU)) / 255.; r[k * 2 + 1] = (128. + 224. * dot(c, KV)) / 255.;
    }
    o = r; return;
  }
  o = p.x < stripBits ? texelFetch(img, ivec2(p.x * 8 + 4, stripRow), 0) : vec4(0.);
}
";

struct Slot {
    pbo: ffi::types::GLuint,
    fence: ffi::types::GLsync,
    /// Chrome's buffer: holding it keeps it from being released (and redrawn) while the GPU still reads it
    buffer: Option<Buffer>,
    queued: Instant,
}

enum Msg {
    Range(u32, u32),
    Frame(u32, Vec<u8>),
    Finish,
}

/// What the writer reports at the end.
#[derive(Default, Debug)]
pub struct WriterReport {
    pub written: u64,
    pub missing: Vec<u32>,
    pub outside: u64,
    pub error: Option<String>,
    pub write_ms: f64,
    /// the flicker scan (see Scan): frames looked at, positions flagged (0 = the first frame written), time spent
    pub scanned: u64,
    pub flickers: Vec<u32>,
    pub scan_ms: f64,
}

#[derive(Default)]
pub struct Stats {
    pub queued: u64,
    pub no_code: u64,
    pub repeats: u64,
    pub accepted: u64,
    pub slot_waits: u64,
    pub queue_ms: f64,
    pub gpu_ms: Vec<f64>,
    pub map_ms: f64,
}

pub struct Capture {
    w: i32,
    h: i32,
    prog: ffi::types::GLuint,
    u_plane: i32,
    vao: ffi::types::GLuint,
    tex: ffi::types::GLuint,
    fbo: ffi::types::GLuint,
    slots: Vec<Slot>,
    /// slot indices in flight, oldest first
    order: std::collections::VecDeque<usize>,
    bytes: usize,
    seen: HashSet<u32>,
    tx: mpsc::SyncSender<Msg>,
    pool: mpsc::Receiver<Vec<u8>>,
    writer: Option<JoinHandle<WriterReport>>,
    pub written: Arc<AtomicU64>,
    pub complete: Arc<AtomicBool>,
    pub failed: Arc<Mutex<Option<String>>>,
    pub stats: Stats,
    /// testing: throw this frame away as if Chrome had never delivered it
    pub debug_drop: Option<u32>,
}

unsafe fn compile(gl: &ffi::Gles2, kind: ffi::types::GLenum, src: &str) -> Result<ffi::types::GLuint, String> {
    let s = gl.CreateShader(kind);
    let ptr = src.as_ptr() as *const ffi::types::GLchar;
    let len = src.len() as ffi::types::GLint;
    gl.ShaderSource(s, 1, &ptr, &len);
    gl.CompileShader(s);
    let mut ok = 0;
    gl.GetShaderiv(s, ffi::COMPILE_STATUS, &mut ok);
    if ok == 0 {
        let mut buf = vec![0u8; 4096];
        let mut n = 0;
        gl.GetShaderInfoLog(s, buf.len() as i32, &mut n, buf.as_mut_ptr() as *mut _);
        return Err(String::from_utf8_lossy(&buf[..n as usize]).into_owned());
    }
    Ok(s)
}

fn uniform(gl: &ffi::Gles2, prog: ffi::types::GLuint, name: &str) -> i32 {
    let c = std::ffi::CString::new(name).unwrap();
    unsafe { gl.GetUniformLocation(prog, c.as_ptr()) }
}

impl Capture {
    /// `w` x `h` is the picture; the window is `h + STRIP_ROWS` tall. `fd` receives NV12 frames in order.
    pub fn new(renderer: &mut GlesRenderer, w: i32, h: i32, fd: RawFd, scan: bool) -> Result<Capture, String> {
        if w % 4 != 0 || h % 2 != 0 || w < 8 * STRIP_BITS {
            return Err(format!("picture {w}x{h}: width must be a multiple of 4 and >= 320, height even"));
        }
        let rows = h * 3 / 2 + 1;
        let bytes = (w * rows) as usize;
        let (prog, u_plane, vao, tex, fbo, slots) = renderer
            .with_context(|gl| unsafe {
                let vs = compile(gl, ffi::VERTEX_SHADER, VS)?;
                let fs = compile(gl, ffi::FRAGMENT_SHADER, FS)?;
                let prog = gl.CreateProgram();
                gl.AttachShader(prog, vs);
                gl.AttachShader(prog, fs);
                gl.LinkProgram(prog);
                let mut ok = 0;
                gl.GetProgramiv(prog, ffi::LINK_STATUS, &mut ok);
                if ok == 0 {
                    return Err("NV12 program did not link".to_string());
                }
                gl.UseProgram(prog);
                gl.Uniform1i(uniform(gl, prog, "img"), 0);
                gl.Uniform1i(uniform(gl, prog, "H"), h);
                gl.Uniform1i(uniform(gl, prog, "stripRow"), h + STRIP_ROWS / 2);
                gl.Uniform1i(uniform(gl, prog, "stripBits"), STRIP_BITS);
                let u_plane = uniform(gl, prog, "plane");
                gl.UseProgram(0);

                let mut vao = 0;
                gl.GenVertexArrays(1, &mut vao);
                let mut tex = 0;
                gl.GenTextures(1, &mut tex);
                gl.BindTexture(ffi::TEXTURE_2D, tex);
                gl.TexStorage2D(ffi::TEXTURE_2D, 1, ffi::RGBA8, w / 4, rows);
                gl.BindTexture(ffi::TEXTURE_2D, 0);
                let mut fbo = 0;
                gl.GenFramebuffers(1, &mut fbo);
                gl.BindFramebuffer(ffi::FRAMEBUFFER, fbo);
                gl.FramebufferTexture2D(ffi::FRAMEBUFFER, ffi::COLOR_ATTACHMENT0, ffi::TEXTURE_2D, tex, 0);
                let status = gl.CheckFramebufferStatus(ffi::FRAMEBUFFER);
                gl.BindFramebuffer(ffi::FRAMEBUFFER, 0);
                if status != ffi::FRAMEBUFFER_COMPLETE {
                    return Err(format!("NV12 framebuffer incomplete: {status:#x}"));
                }
                let mut slots = Vec::new();
                for _ in 0..SLOTS {
                    let mut pbo = 0;
                    gl.GenBuffers(1, &mut pbo);
                    gl.BindBuffer(ffi::PIXEL_PACK_BUFFER, pbo);
                    gl.BufferData(ffi::PIXEL_PACK_BUFFER, bytes as isize, std::ptr::null(), ffi::STREAM_READ);
                    slots.push(Slot { pbo, fence: std::ptr::null(), buffer: None, queued: Instant::now() });
                }
                gl.BindBuffer(ffi::PIXEL_PACK_BUFFER, 0);
                Ok((prog, u_plane, vao, tex, fbo, slots))
            })
            .map_err(|e| format!("GL context: {e:?}"))??;

        let (tx, rx) = mpsc::sync_channel::<Msg>(8);
        let (pool_tx, pool) = mpsc::channel::<Vec<u8>>();
        let written = Arc::new(AtomicU64::new(0));
        let complete = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(Mutex::new(None));
        let (wr, cp, fl) = (written.clone(), complete.clone(), failed.clone());
        // Safety: the fd was handed to us for this purpose and nothing else uses it
        let file = unsafe { File::from_raw_fd(fd) };
        let writer = std::thread::spawn(move || write_frames(file, w as usize, h as usize, scan, rx, pool_tx, wr, cp, fl));
        Ok(Capture {
            w,
            h,
            prog,
            u_plane,
            vao,
            tex,
            fbo,
            slots,
            order: Default::default(),
            bytes,
            seen: HashSet::new(),
            tx,
            pool,
            writer: Some(writer),
            written,
            complete,
            failed,
            stats: Stats::default(),
            debug_drop: None,
        })
    }

    /// Record frames `first` .. `last - 1` (the writer keeps the range; frames outside it are counted and dropped).
    pub fn set_range(&mut self, first: u32, last: u32) {
        let _ = self.tx.send(Msg::Range(first, last));
    }

    pub fn in_flight(&self) -> usize {
        self.order.len()
    }

    /// Queue the conversion of one committed frame. Waits for the oldest slot if all are busy (back-pressure on Chrome).
    pub fn queue(&mut self, renderer: &mut GlesRenderer, tex: &GlesTexture, buffer: Buffer) {
        if self.order.len() == SLOTS {
            self.stats.slot_waits += 1;
            self.retire(renderer, true);
        }
        let t0 = Instant::now();
        let free = (0..SLOTS).find(|i| !self.order.contains(i)).unwrap();
        let (w, h, rows) = (self.w, self.h, self.h * 3 / 2 + 1);
        let src = tex.tex_id();
        let (prog, u_plane, vao, fbo, pbo) = (self.prog, self.u_plane, self.vao, self.fbo, self.slots[free].pbo);
        let fence = renderer
            .with_context(|gl| unsafe {
                gl.BindFramebuffer(ffi::FRAMEBUFFER, fbo);
                gl.Disable(ffi::BLEND);
                gl.Disable(ffi::SCISSOR_TEST);
                gl.UseProgram(prog);
                gl.BindVertexArray(vao);
                gl.ActiveTexture(ffi::TEXTURE0);
                gl.BindTexture(ffi::TEXTURE_2D, src);
                // texelFetch needs a complete texture: no mipmaps, so no mipmap filter
                gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_MIN_FILTER, ffi::NEAREST as i32);
                gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_MAG_FILTER, ffi::NEAREST as i32);
                for (plane, y0, rows) in [(0, 0, h), (1, h, h / 2), (2, h * 3 / 2, 1)] {
                    gl.Viewport(0, y0, w / 4, rows);
                    gl.Uniform1i(u_plane, plane);
                    gl.DrawArrays(ffi::TRIANGLES, 0, 3);
                }
                gl.BindBuffer(ffi::PIXEL_PACK_BUFFER, pbo);
                gl.PixelStorei(ffi::PACK_ALIGNMENT, 4);
                gl.ReadPixels(0, 0, w / 4, rows, ffi::RGBA, ffi::UNSIGNED_BYTE, std::ptr::null_mut());
                gl.BindBuffer(ffi::PIXEL_PACK_BUFFER, 0);
                let fence = gl.FenceSync(ffi::SYNC_GPU_COMMANDS_COMPLETE, 0);
                gl.Flush();
                // leave the state the way Smithay's renderer expects to find it
                gl.BindTexture(ffi::TEXTURE_2D, 0);
                gl.BindVertexArray(0);
                gl.UseProgram(0);
                gl.BindFramebuffer(ffi::FRAMEBUFFER, 0);
                fence
            })
            .expect("GL context");
        let s = &mut self.slots[free];
        s.fence = fence;
        s.buffer = Some(buffer);
        s.queued = Instant::now();
        self.order.push_back(free);
        self.stats.queued += 1;
        self.stats.queue_ms += t0.elapsed().as_secs_f64() * 1e3;
    }

    /// Finish in-flight frames, oldest first, for as long as their GPU work is done; never waits.
    pub fn poll(&mut self, renderer: &mut GlesRenderer) {
        while !self.order.is_empty() && self.retire(renderer, false) {}
    }

    fn retire(&mut self, renderer: &mut GlesRenderer, block: bool) -> bool {
        let Some(&i) = self.order.front() else { return false };
        let fence = self.slots[i].fence;
        let done = renderer
            .with_context(|gl| unsafe {
                let timeout = if block { 2_000_000_000 } else { 0 };
                let r = gl.ClientWaitSync(fence, ffi::SYNC_FLUSH_COMMANDS_BIT, timeout);
                r == ffi::ALREADY_SIGNALED || r == ffi::CONDITION_SATISFIED
            })
            .unwrap_or(false);
        if !done {
            if block {
                *self.failed.lock().unwrap() = Some("GPU fence did not signal within 2 s".into());
            }
            return false;
        }
        self.order.pop_front();
        self.stats.gpu_ms.push(self.slots[i].queued.elapsed().as_secs_f64() * 1e3);
        let t0 = Instant::now();
        let (pbo, bytes, frame_bytes) = (self.slots[i].pbo, self.bytes, (self.w * self.h * 3 / 2) as usize);
        let mut out = None;
        let seen = &mut self.seen;
        let drop_frame = self.debug_drop;
        let stats = &mut self.stats;
        let pool = &self.pool;
        renderer
            .with_context(|gl| unsafe {
                gl.DeleteSync(fence);
                gl.BindBuffer(ffi::PIXEL_PACK_BUFFER, pbo);
                let p = gl.MapBufferRange(ffi::PIXEL_PACK_BUFFER, 0, bytes as isize, ffi::MAP_READ_BIT) as *const u8;
                if !p.is_null() {
                    let data = std::slice::from_raw_parts(p, bytes);
                    match decode(&data[frame_bytes..]) {
                        None => stats.no_code += 1,
                        Some(n) if !seen.insert(n) => stats.repeats += 1,
                        Some(n) if Some(n) == drop_frame => {}
                        Some(n) => {
                            let mut v = pool.try_recv().unwrap_or_else(|_| vec![0u8; frame_bytes]);
                            v.copy_from_slice(&data[..frame_bytes]);
                            out = Some((n, v));
                        }
                    }
                    gl.UnmapBuffer(ffi::PIXEL_PACK_BUFFER);
                }
                gl.BindBuffer(ffi::PIXEL_PACK_BUFFER, 0);
            })
            .expect("GL context");
        self.slots[i].fence = std::ptr::null();
        self.slots[i].buffer = None; // Chrome may have this buffer back now
        self.stats.map_ms += t0.elapsed().as_secs_f64() * 1e3;
        if let Some((n, v)) = out {
            self.stats.accepted += 1;
            let _ = self.tx.send(Msg::Frame(n, v)); // blocks while ffmpeg is behind: back-pressure all the way to Chrome
        }
        true
    }

    /// Drain everything, stop the writer, and report.
    pub fn finish(&mut self, renderer: &mut GlesRenderer) -> WriterReport {
        while !self.order.is_empty() {
            if !self.retire(renderer, true) {
                break;
            }
        }
        let _ = self.tx.send(Msg::Finish);
        let r = self.writer.take().map(|h| h.join().unwrap_or_default()).unwrap_or_default();
        let (tex, fbo, vao, prog) = (self.tex, self.fbo, self.vao, self.prog);
        let pbos: Vec<_> = self.slots.iter().map(|s| s.pbo).collect();
        let _ = renderer.with_context(|gl| unsafe {
            gl.DeleteTextures(1, &tex);
            gl.DeleteFramebuffers(1, &fbo);
            gl.DeleteVertexArrays(1, &vao);
            gl.DeleteProgram(prog);
            gl.DeleteBuffers(pbos.len() as i32, pbos.as_ptr());
        });
        r
    }
}

/// The frame number in the strip row (40 RGBA texels), if the index and its complement agree.
fn decode(row: &[u8]) -> Option<u32> {
    let mut v: u64 = 0;
    for b in 0..STRIP_BITS as usize {
        v = (v << 1) | (row[b * 4] > 127) as u64;
    }
    let (n, c) = ((v >> 20) as u32, (v & 0xFFFFF) as u32);
    (n ^ c == 0xFFFFF).then_some(n)
}

/// The writer thread: frames in, NV12 out strictly by index. A frame still missing once REORDER_LIMIT later frames
/// have arrived (or at the end) is filled with its predecessor and reported, so the recording keeps its length and
/// timing and the recorder can re-record just those frames.
fn write_frames(
    mut out: File,
    w: usize,
    h: usize,
    do_scan: bool,
    rx: mpsc::Receiver<Msg>,
    pool: mpsc::Sender<Vec<u8>>,
    written: Arc<AtomicU64>,
    complete: Arc<AtomicBool>,
    failed: Arc<Mutex<Option<String>>>,
) -> WriterReport {
    let mut r = WriterReport::default();
    let mut range: Option<(u32, u32)> = None;
    let mut next = 0u32;
    let mut buf: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    let mut last: Option<Vec<u8>> = None;
    let mut write_time = Duration::ZERO;
    let mut scan = Scan::new(w, h);
    let mut put = |data: &[u8], r: &mut WriterReport| -> bool {
        if do_scan {
            scan.push(&data[..w * h], r);
        }
        let t = Instant::now();
        if let Err(e) = out.write_all(data) {
            r.error = Some(format!("writing to the encoder: {e}"));
            *failed.lock().unwrap() = r.error.clone();
            return false;
        }
        write_time += t.elapsed();
        r.written += 1;
        written.store(r.written, Ordering::Relaxed);
        true
    };
    loop {
        let msg = rx.recv().unwrap_or(Msg::Finish);
        let finishing = matches!(msg, Msg::Finish);
        match msg {
            Msg::Range(a, b) => {
                range = Some((a, b));
                next = a;
                let early: Vec<u32> = buf.keys().copied().filter(|&k| k < a || k >= b).collect();
                r.outside += early.len() as u64;
                for k in early {
                    if let Some(v) = buf.remove(&k) {
                        let _ = pool.send(v);
                    }
                }
            }
            Msg::Frame(n, v) => match range {
                Some((a, b)) if n < a || n >= b || n < next => {
                    r.outside += 1;
                    let _ = pool.send(v);
                }
                _ => {
                    buf.insert(n, v);
                }
            },
            Msg::Finish => {}
        }
        let Some((_, end)) = range else {
            if finishing {
                break;
            }
            continue;
        };
        loop {
            if next >= end {
                break;
            }
            if let Some(v) = buf.remove(&next) {
                if !put(&v, &mut r) {
                    return r;
                }
                if let Some(old) = last.replace(v) {
                    let _ = pool.send(old);
                }
                next += 1;
            } else if (finishing || buf.len() > REORDER_LIMIT) && last.is_some() {
                // give up on `next`: repeat the previous frame in its place
                r.missing.push(next);
                let v = last.as_ref().unwrap().clone();
                if !put(&v, &mut r) {
                    return r;
                }
                next += 1;
            } else if finishing && last.is_none() && !buf.is_empty() {
                // the very first frames are missing: take the earliest frame we have
                r.missing.push(next);
                let v = buf.values().next().unwrap().clone();
                if !put(&v, &mut r) {
                    return r;
                }
                next += 1;
            } else {
                break;
            }
        }
        if next >= end {
            complete.store(true, Ordering::Relaxed);
        }
        if finishing {
            break;
        }
    }
    r.write_ms = write_time.as_secs_f64() * 1e3;
    r
}

/// The flicker scan, done on the frames as they are written (so the finished video needn't be decoded for it).
/// A one-frame flicker is a frame unlike both neighbours while the neighbours agree with each other: the mark of a
/// dropped draw call. Same test as recorder.py's scan_frames: on thumbnails of about 160 x 90 luma values (each the
/// mean of a block of the picture), with d = mean absolute difference, frame i is flagged when
/// min(d(i-1, i), d(i, i+1)) > 3 d(i-1, i+1) + 1.5.
struct Scan {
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
}

impl Scan {
    fn new(w: usize, h: usize) -> Scan {
        let (bx, by) = ((w / 160).max(1), (h / 90).clamp(1, 257));
        let (tw, th) = (w / bx, (h / by).min(90 * 4));
        Scan { w, tw, th, bx, by, step: (by / 12).max(1), cols: vec![0; tw * bx], a: Vec::new(), b: Vec::new(), d_ab: 0.0 }
    }

    fn diff(x: &[u8], y: &[u8]) -> f64 {
        let s: u64 = x.iter().zip(y).map(|(&p, &q)| p.abs_diff(q) as u64).sum();
        s as f64 / x.len() as f64
    }

    fn push(&mut self, luma: &[u8], r: &mut WriterReport) {
        let t0 = Instant::now();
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
        let n = r.scanned; // the position of `cur`; `b` is frame n - 1
        let d_bc = if n >= 1 { Scan::diff(&self.b, &cur) } else { 0.0 };
        if n >= 2 && self.d_ab.min(d_bc) > 3.0 * Scan::diff(&self.a, &cur) + 1.5 {
            r.flickers.push(n as u32 - 1);
        }
        self.a = std::mem::replace(&mut self.b, cur);
        self.d_ab = d_bc;
        r.scanned += 1;
        r.scan_ms += t0.elapsed().as_secs_f64() * 1e3;
    }
}

