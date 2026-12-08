//! The recording path: every frame Chrome commits is converted to NV12 on the GPU, its frame number is read from the
//! strip rec.js draws below the picture, and a writer thread hands the frames to ffmpeg strictly in frame order.
//!
//! The strip (protocol.rs) is read from the centre pixel of each of its blocks; a frame without a valid number (e.g.
//! Chrome's frames before recording starts) is ignored.
//!
//! Per frame, on the GPU, into one RGBA8 texture of W/4 x (H * 3/2 + 1) texels, read back with a single glReadPixels:
//!   rows 0 .. H          luma, 4 bytes per texel        (same maths as rec.js FS_NV12: BT.709, limited range)
//!   rows H .. 3H/2       U0 V0 U1 V1 per texel, each the mean of a 2 x 2 block
//!   row  3H/2            texel i = the strip pixel at the centre of block i
//! so the first W * H * 3/2 bytes are exactly an NV12 frame. Readback goes through a ring of pixel buffer objects with
//! fences, so the GPU work of several frames overlaps; Chrome's buffer is held (not released) until its fence signals.

use crate::order::{Order, Put};
use crate::protocol::{decode_strip, STRIP_BITS, STRIP_BLOCK, STRIP_ROWS};
use std::{
    collections::HashSet,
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

const SLOTS: usize = 4;
/// how far frames may run ahead of a missing one before it is given up on (filled with its predecessor)
const REORDER_LIMIT: usize = 90;

const VS: &str = "#version 300 es
void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2. - 1., 0., 1.); }
";
const FS: &str = "#version 300 es
precision highp float;
precision highp int;
uniform sampler2D img; uniform int plane; uniform int H; uniform int stripRow; uniform int stripBits; uniform int stripBlock;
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
  o = p.x < stripBits ? texelFetch(img, ivec2(p.x * stripBlock + stripBlock / 2, stripRow), 0) : vec4(0.);
}
";

struct Slot {
    pbo: ffi::types::GLuint,
    fence: ffi::types::GLsync,
    /// Chrome's buffer: holding it keeps it from being released (and redrawn) while the GPU still reads it
    buffer: Option<Buffer>,
    queued: Instant,
}

/// What the writer thread reports while it runs, for the compositor's loop.
#[derive(Default)]
struct Shared {
    written: AtomicU64,
    complete: AtomicBool,
    failed: Mutex<Option<String>>,
}

impl Shared {
    fn fail(&self, why: impl FnOnce() -> String) {
        self.failed.lock().unwrap().get_or_insert_with(why);
    }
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
    /// the flicker scan (flicker.rs): frames looked at, positions flagged (0 = the first frame written), time spent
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
    shared: Arc<Shared>,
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
        if w % 4 != 0 || h % 2 != 0 || w < STRIP_BLOCK * STRIP_BITS {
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
                gl.Uniform1i(uniform(gl, prog, "stripBlock"), STRIP_BLOCK);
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
        let shared = Arc::new(Shared::default());
        let for_writer = shared.clone();
        // Safety: the fd was handed to us for this purpose and nothing else uses it
        let file = unsafe { File::from_raw_fd(fd) };
        let writer = std::thread::spawn(move || write_frames(file, w as usize, h as usize, scan, rx, pool_tx, for_writer));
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
            shared,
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

    /// Frames written to the video so far.
    pub fn written(&self) -> u64 {
        self.shared.written.load(Ordering::Relaxed)
    }

    /// Every frame of the range has been written.
    pub fn complete(&self) -> bool {
        self.shared.complete.load(Ordering::Relaxed)
    }

    /// Why recording failed, if it did (the first reason given).
    pub fn failure(&self) -> Option<String> {
        self.shared.failed.lock().unwrap().clone()
    }

    /// Fail the recording, unless it already has.
    pub fn fail(&self, why: impl FnOnce() -> String) {
        self.shared.fail(why);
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
                self.shared.fail(|| "GPU fence did not signal within 2 s".into());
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
                    match decode_strip(&data[frame_bytes..]) {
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

/// The writer thread: frames in, NV12 out strictly by frame number (the rules are in order.rs).
fn write_frames(
    mut out: File,
    w: usize,
    h: usize,
    do_scan: bool,
    rx: mpsc::Receiver<Msg>,
    pool: mpsc::Sender<Vec<u8>>,
    shared: Arc<Shared>,
) -> WriterReport {
    let mut r = WriterReport::default();
    let mut order = Order::new(REORDER_LIMIT);
    let mut last: Option<Vec<u8>> = None;
    let mut write_time = Duration::ZERO;
    let mut scan = crate::flicker::Scan::new(w, h); // on the frames as they are written, so the video needn't be decoded for it
    let mut put = |data: &[u8], r: &mut WriterReport| -> bool {
        if do_scan {
            let t = Instant::now();
            if let Some(f) = scan.push(&data[..w * h]) {
                r.flickers.push(f as u32);
            }
            r.scanned = scan.scanned();
            r.scan_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        let t = Instant::now();
        if let Err(e) = out.write_all(data) {
            let why = format!("writing to the encoder: {e}");
            shared.fail(|| why.clone());
            r.error = Some(why);
            return false;
        }
        write_time += t.elapsed();
        r.written += 1;
        shared.written.store(r.written, Ordering::Relaxed);
        true
    };
    loop {
        let msg = rx.recv().unwrap_or(Msg::Finish);
        let finishing = matches!(msg, Msg::Finish);
        match msg {
            Msg::Range(a, b) => order.range(a, b),
            Msg::Frame(n, v) => order.frame(n, v),
            Msg::Finish => {}
        }
        for v in order.spare.drain(..) {
            let _ = pool.send(v);
        }
        while let Some(p) = order.pop(finishing) {
            let ok = match &p {
                Put::Frame(v) | Put::Early(v) => put(v, &mut r),
                Put::Repeat => put(last.as_ref().expect("a previous frame"), &mut r),
            };
            if !ok {
                break;
            }
            if let Put::Frame(v) = p {
                if let Some(old) = last.replace(v) {
                    let _ = pool.send(old);
                }
            }
        }
        if order.complete() && r.error.is_none() {
            shared.complete.store(true, Ordering::Relaxed);
        }
        if finishing || r.error.is_some() {
            break;
        }
    }
    r.missing = std::mem::take(&mut order.missing);
    r.outside = order.outside;
    r.write_ms = write_time.as_secs_f64() * 1e3;
    r
}

