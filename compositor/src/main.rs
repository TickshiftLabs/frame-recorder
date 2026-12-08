//! fr-compositor: frame-recorder's headless Wayland compositor. recorder.py starts it for every recording.
//!
//! Chrome connects to it as to any desktop (WAYLAND_DISPLAY=<socket>) and hands over every frame of its window as a
//! GPU buffer (a dmabuf) with an explicit-sync fence. Nothing is shown on screen: there is no output device, only an
//! EGL context on a GPU render node. Each committed frame is converted to NV12 on the GPU and written to the video fd
//! (ffmpeg's stdin) strictly in frame order; capture.rs has the conversion and the writer.
//!
//! The window is W x (H + 8): rec.js (present mode) draws the picture and, in the 8 rows below it, a strip that carries
//! the frame number (see capture.rs). Chrome is paced by its frame callbacks and presentation feedback: each commit is
//! answered at once and the display reports a 1000 Hz refresh, so Chrome draws the next frame as soon as this one is in.
//!
//! Command line (recorder.py passes `--socket NAME --video WxH --video-fd N --control`):
//!   --video WxH      the picture size (required)
//!   --video-fd N     the file descriptor the NV12 frames are written to (default 1)
//!   --socket NAME    the Wayland socket name, in $XDG_RUNTIME_DIR (default fr-comp-<pid>)
//!   --node PATH      the GPU render node (default /dev/dri/renderD128)
//!   --control        read commands from stdin (below); without them no range is set and nothing is written
//!   --no-scan        don't look for one-frame flickers among the frames written (profiling)
//!   --debug-drop N   testing: discard frame N as if Chrome had never delivered it (exercises the missing-frame path)
//!   --scan-luma WxH  no compositor: scan a finished video for one-frame flickers (flicker.rs). Reads its frames' luma
//!                    planes (W x H bytes each) from stdin until the end, prints `SCAN <frames> <positions>` and exits
//!   -h, --help       print the usage
//! A bad or unknown flag prints one line on stderr and exits with code 2.
//!
//! Commands on stdin, one per line:
//!   range A B   record frames A .. B-1; frames are written once their range is known, the video is complete at B-1
//!   end         the page has drawn its last frame: give up on any still missing and finish the video now
//!   quit        finish the video if it isn't yet, then shut down (the end of stdin counts as quit)
//!
//! Output, one line each on stdout (recorder.py reads it with stderr merged in, and echoes tracing's WARN / ERROR lines):
//!   READY <socket> (node <path>, <n> dmabuf formats, syncobj on|off)   Chrome may connect now
//!   RANGE A B                           a range command was taken
//!   PROGRESS <written> <accepted>       frames written to the fd so far, and frames taken in with a frame number
//!   IMPORT FAILED commit <n>: <error>   a committed buffer could not be imported into the GPU
//!   UNKNOWN COMMAND <line>
//! and once the video is finished, in this order:
//!   STATS written <n> in <s> s (...)    counters and per-frame timings, free text
//!   SCAN <frames scanned> <positions>   one-frame flickers among the frames written (capture.rs), e.g. `3-5,9`, or `-`
//!   MISSING <frames>                    frames that never arrived and were filled with their predecessor, e.g. `3-5,9`;
//!                                       only printed if there are any
//!   DONE <n> frames  |  INCOMPLETE <END|QUIT|STOPPED>: <n> frames written  |  FAILED <reason>
//! FAILED <reason> also comes at start-up if the converter can't be set up (e.g. an unsuitable picture size), with exit
//! code 2. After the last line the display stays up, so Chrome can be shut down cleanly, until `quit`.
//! Diagnostic lines, not parsed: BUFFER, FIRST FRAME, TOPLEVEL, CLIENT, NOTE, and SUMMARY and FENCE WAITS (just before
//! STATS).

mod capture;
mod flicker;

use std::{
    collections::HashMap,
    fs::OpenOptions,
    io::Write as _,
    os::fd::{OwnedFd, RawFd},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use smithay::{
    backend::{
        allocator::{dmabuf::Dmabuf, Buffer as _},
        drm::{DrmDeviceFd, DrmNode},
        egl::{EGLContext, EGLDevice, EGLDisplay},
        renderer::{
            gles::GlesRenderer,
            utils::{on_commit_buffer_handler, with_renderer_surface_state},
            ImportDma,
        },
    },
    delegate_compositor, delegate_dmabuf, delegate_drm_syncobj, delegate_output, delegate_presentation, delegate_seat,
    delegate_shm, delegate_xdg_decoration, delegate_xdg_shell,
    input::{keyboard::XkbConfig, Seat, SeatHandler, SeatState},
    output::{Mode as OutputMode, Output, PhysicalProperties, Scale, Subpixel},
    reexports::{
        calloop::{
            channel::{channel, Event as ChannelEvent},
            generic::Generic,
            timer::{TimeoutAction, Timer},
            EventLoop, Interest, LoopHandle, LoopSignal, Mode, PostAction,
        },
        wayland_protocols::wp::presentation_time::server::wp_presentation_feedback,
        wayland_protocols::xdg::{
            decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as DecorationMode,
            shell::server::xdg_toplevel,
        },
        wayland_server::{
            backend::{ClientData, ClientId, DisconnectReason},
            protocol::{wl_buffer::WlBuffer, wl_output::WlOutput, wl_seat::WlSeat, wl_surface::WlSurface},
            Client, Display, DisplayHandle, Resource,
        },
    },
    utils::{Clock, DeviceFd, Monotonic, Serial, Transform},
    wayland::{
        buffer::BufferHandler,
        compositor::{
            add_blocker, add_pre_commit_hook, with_states, BufferAssignment, CompositorClientState,
            CompositorHandler, CompositorState, SurfaceAttributes,
        },
        dmabuf::{get_dmabuf, DmabufFeedbackBuilder, DmabufGlobal, DmabufHandler, DmabufState, ImportNotifier},
        drm_syncobj::{supports_syncobj_eventfd, DrmSyncobjCachedState, DrmSyncobjHandler, DrmSyncobjState},
        output::{OutputHandler, OutputManagerState},
        presentation::{PresentationFeedbackCachedState, PresentationState, Refresh},
        shell::xdg::{
            decoration::{XdgDecorationHandler, XdgDecorationState},
            PopupSurface, PositionerState, ToplevelSurface, XdgShellHandler, XdgShellState,
        },
        shm::{with_buffer_contents, ShmHandler, ShmState},
        socket::ListeningSocketSource,
    },
};

/// The refresh rate the display reports, and the rate of the clock that answers frame callbacks between commits.
/// Chrome takes its frame interval from it; a fast "display" means it never waits for a vsync between frames.
const REFRESH_HZ: f64 = 1000.0;

const USAGE: &str = "\
usage: fr-compositor --video WxH [--video-fd N] [--socket NAME] [--node PATH] [--control] [--no-scan] [--debug-drop N]
       fr-compositor --scan-luma WxH < frames

frame-recorder's headless Wayland compositor. Chrome connects to it as its display; every frame it commits is
converted to NV12 on the GPU and written, in frame order, to the video fd. recorder.py starts it for each recording.

  --video WxH      the picture size (required); the window is W x (H+8), the 8 rows below carry the frame number
  --video-fd N     the file descriptor the NV12 frames are written to (default 1)
  --socket NAME    the Wayland socket name, in $XDG_RUNTIME_DIR (default fr-comp-<pid>)
  --node PATH      the GPU render node (default /dev/dri/renderD128)
  --control        read commands from stdin: `range A B` (record frames A..B-1; nothing is written before it),
                   `end` (finish the video with the frames that arrived), `quit`
  --no-scan        don't look for one-frame flickers among the frames written
  --debug-drop N   testing: discard frame N as if Chrome had never delivered it
  --scan-luma WxH  no compositor: read a finished video's luma planes (W x H bytes per frame) from stdin, and print
                   `SCAN <frames> <positions>`: its one-frame flickers, by the test used while recording
  -h, --help       print this help
";

struct Args {
    socket: String,
    node: PathBuf,
    /// the picture size; the window is this plus the frame-number strip below it
    video: (i32, i32),
    /// where the NV12 frames go (ffmpeg's stdin)
    video_fd: RawFd,
    /// read `range A B` / `end` / `quit` commands from stdin
    control: bool,
    /// testing: discard this frame as if Chrome never delivered it (exercises the missing-frame path)
    debug_drop: Option<u32>,
    /// don't look for one-frame flickers among the frames written (profiling)
    no_scan: bool,
    /// no compositor: scan the luma planes of this size on stdin for flickers
    scan_luma: Option<(usize, usize)>,
}

impl Args {
    /// Chrome's window: the picture and the strip below it
    fn window_size(&self) -> (i32, i32) {
        (self.video.0, self.video.1 + capture::STRIP_ROWS)
    }
}

/// A bad command line: one line on stderr, exit code 2.
fn bad_args(msg: &str) -> ! {
    eprintln!("fr-compositor: {msg}");
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        socket: format!("fr-comp-{}", std::process::id()),
        node: "/dev/dri/renderD128".into(),
        video: (0, 0),
        video_fd: 1,
        control: false,
        debug_drop: None,
        no_scan: false,
        scan_luma: None,
    };
    let mut video_given = false;
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| bad_args(&format!("{k} needs a value (see --help)")));
        match k.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0)
            }
            "--socket" => a.socket = v(),
            "--node" => a.node = v().into(),
            "--video" => {
                let s = v();
                let size = s.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
                match size {
                    Some((w, h)) if w > 0 && h > 0 => a.video = (w, h),
                    _ => bad_args(&format!("--video {s}: expected WxH, e.g. 1920x1080")),
                }
                video_given = true;
            }
            "--video-fd" => {
                let s = v();
                match s.parse() {
                    Ok(fd) if fd >= 0 => a.video_fd = fd,
                    _ => bad_args(&format!("--video-fd {s}: expected a file descriptor number")),
                }
            }
            "--control" => a.control = true,
            "--no-scan" => a.no_scan = true,
            "--debug-drop" => {
                let s = v();
                match s.parse() {
                    Ok(n) => a.debug_drop = Some(n),
                    Err(_) => bad_args(&format!("--debug-drop {s}: expected a frame number")),
                }
            }
            "--scan-luma" => {
                let s = v();
                let size = s.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
                match size {
                    Some((w, h)) if w > 0 && h > 0 => a.scan_luma = Some((w, h)),
                    _ => bad_args(&format!("--scan-luma {s}: expected WxH, e.g. 1920x1080")),
                }
            }
            _ => bad_args(&format!("unknown argument {k} (see --help)")),
        }
    }
    if !video_given && a.scan_luma.is_none() {
        bad_args("--video WxH is required (see --help)");
    }
    a
}

struct App {
    args: Args,
    dh: DisplayHandle,
    handle: LoopHandle<'static, App>,
    signal: LoopSignal,
    start: Instant,

    compositor_state: CompositorState,
    xdg_shell_state: XdgShellState,
    _xdg_decoration_state: XdgDecorationState,
    shm_state: ShmState,
    _output_manager_state: OutputManagerState,
    seat_state: SeatState<App>,
    dmabuf_state: DmabufState,
    _dmabuf_global: DmabufGlobal,
    syncobj_state: Option<DrmSyncobjState>,
    _presentation_state: PresentationState,
    clock: Clock<Monotonic>,
    present_seq: u64,

    renderer: GlesRenderer,
    output: Output,
    toplevel: Option<ToplevelSurface>,
    /// surfaces that committed and may hold frame callbacks, answered on the next tick
    waiting: Vec<WlSurface>,

    // statistics
    frames: u64,
    fenced: u64,
    /// how long commits waited for their acquire fence (ms); a commit whose fence had already signalled is not counted
    fence_waits: Vec<f64>,
    other_buffers: u64,
    /// each distinct buffer Chrome used, described once (it cycles a few, so this stays small)
    buffers: HashMap<u32, String>,

    capture: Option<capture::Capture>,
    /// set once recording has ended (all frames written, quit, or failure): the loop stops
    finished: Option<String>,
    rec_started: Option<Instant>,
}

impl App {
    fn ms(&self) -> f64 {
        self.start.elapsed().as_secs_f64() * 1e3
    }

    /// A new buffer was committed (its acquire fence, if any, has already signalled).
    fn on_new_buffer(&mut self, surface: &WlSurface, fenced: bool) {
        let Some(buffer) = with_renderer_surface_state(surface, |s| s.buffer().cloned()).flatten() else {
            return;
        };
        let is_main = self.toplevel.as_ref().is_some_and(|t| t.wl_surface() == surface);
        let id = buffer.id().protocol_id();

        let (desc, dmabuf): (String, Option<Dmabuf>) = match get_dmabuf(&buffer) {
            Ok(d) => (
                format!(
                    "dmabuf {}x{} {:?} modifier {:#x} planes {}",
                    d.width(),
                    d.height(),
                    d.format().code,
                    u64::from(d.format().modifier),
                    d.num_planes()
                ),
                Some(d.clone()),
            ),
            Err(_) => (
                with_buffer_contents(&buffer, |_, _, m| format!("shm {}x{} {:?}", m.width, m.height, m.format))
                    .unwrap_or_else(|_| "unknown buffer type".into()),
                None,
            ),
        };
        if !self.buffers.contains_key(&id) {
            println!(
                "BUFFER #{id} {desc} on {} surface {}",
                if is_main { "main" } else { "other" },
                surface.id().protocol_id()
            );
            self.buffers.insert(id, desc.clone());
        }
        if !is_main {
            self.other_buffers += 1;
            return;
        }
        self.frames += 1;
        if fenced {
            self.fenced += 1;
        }
        let n = self.frames;
        if n == 1 {
            println!("FIRST FRAME at {:.0} ms ({desc}, explicit sync: {fenced})", self.ms());
        }
        // Chrome draws in software when it has no GPU (or hardware acceleration is off), and then sends shared-memory
        // buffers, which are never converted. Fail at the first one, not after the page has drawn every frame for nothing.
        if dmabuf.is_none() && self.capture.is_some() {
            self.finished = Some(format!(
                "FAILED Chrome is drawing without the GPU: its window came in a shared-memory buffer ({desc}), not a GPU buffer. \
                 Check chrome://gpu, and that no --chrome-flag (such as --disable-gpu) turns hardware acceleration off"
            ));
            self.signal.stop();
            return;
        }
        if let (Some(dmabuf), Some(cap)) = (dmabuf.as_ref(), self.capture.as_mut()) {
            if !self.renderer.egl_context().dmabuf_render_formats().contains(&dmabuf.format()) {
                self.finished = Some(format!("FAILED Chrome's buffer format {:?} can only be imported as an external texture", dmabuf.format()));
                self.signal.stop();
                return;
            }
            match self.renderer.import_dmabuf(dmabuf, None) {
                Ok(tex) => {
                    self.rec_started.get_or_insert_with(Instant::now);
                    cap.queue(&mut self.renderer, &tex, buffer.clone());
                    cap.poll(&mut self.renderer);
                }
                Err(e) => println!("IMPORT FAILED commit {n}: {e:?}"),
            }
        }
    }

    /// Answer all pending frame callbacks and presentation feedback: this is the "vsync" that paces Chrome.
    /// Chrome takes its frame interval from the refresh we report here.
    fn tick(&mut self) {
        let t = self.start.elapsed().as_millis() as u32;
        let period = Duration::from_secs_f64(1.0 / REFRESH_HZ);
        // like a real display: shown at the next refresh (reporting "now" lands a hair before Chrome's own swap time,
        // which it logs as an error for every frame)
        let now: Duration = Duration::from(self.clock.now()) + period;
        let refresh = Refresh::Fixed(period);
        for s in std::mem::take(&mut self.waiting) {
            if !s.is_alive() {
                continue;
            }
            let feedback = with_states(&s, |states| {
                for cb in states.cached_state.get::<SurfaceAttributes>().current().frame_callbacks.drain(..) {
                    cb.done(t);
                }
                std::mem::take(&mut states.cached_state.get::<PresentationFeedbackCachedState>().current().callbacks)
            });
            for f in feedback {
                self.present_seq += 1;
                f.presented(&self.output, now, refresh, self.present_seq, wp_presentation_feedback::Kind::Vsync);
            }
        }
    }

    fn summary(&self) {
        println!(
            "SUMMARY main-surface frames {} ({} with an explicit-sync acquire point), other-surface buffers {}, \
             distinct buffers {}, syncobj protocol {}, {:.1} s",
            self.frames,
            self.fenced,
            self.other_buffers,
            self.buffers.len(),
            if self.syncobj_state.is_some() { "on" } else { "off" },
            self.start.elapsed().as_secs_f64()
        );
        let mut w = self.fence_waits.clone();
        w.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if !w.is_empty() {
            println!(
                "FENCE WAITS {} commits held for their acquire fence: median {:.2} ms, p95 {:.2} ms, max {:.2} ms",
                w.len(),
                w[w.len() / 2],
                w[(w.len() * 95 / 100).min(w.len() - 1)],
                w[w.len() - 1]
            );
        }
    }
}

// ---------------------------------------------------------------- protocol handlers

impl CompositorHandler for App {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }
    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client.get_data::<ClientState>().unwrap().compositor_state
    }

    /// Hold each commit until the GPU has finished drawing the buffer it attaches (Chrome's acquire fence).
    fn new_surface(&mut self, surface: &WlSurface) {
        add_pre_commit_hook::<Self, _>(surface, move |app, _dh, surface| {
            let (acquire, is_dmabuf) = with_states(surface, |s| {
                let acquire = s.cached_state.get::<DrmSyncobjCachedState>().pending().acquire_point.clone();
                let is_dmabuf = matches!(
                    &s.cached_state.get::<SurfaceAttributes>().pending().buffer,
                    Some(BufferAssignment::NewBuffer(b)) if get_dmabuf(b).is_ok()
                );
                (acquire, is_dmabuf)
            });
            let (true, Some(acquire)) = (is_dmabuf, acquire) else { return };
            match acquire.generate_blocker() {
                Ok((blocker, source)) => {
                    let client = surface.client().unwrap();
                    let t0 = Instant::now();
                    let res = app.handle.insert_source(source, move |_, _, app| {
                        app.fence_waits.push(t0.elapsed().as_secs_f64() * 1e3);
                        let dh = app.dh.clone();
                        app.client_compositor_state(&client).blocker_cleared(app, &dh);
                        Ok(())
                    });
                    if res.is_ok() {
                        add_blocker(surface, blocker);
                    }
                }
                Err(e) => eprintln!("acquire fence blocker failed: {e}"),
            }
        });
    }

    fn commit(&mut self, surface: &WlSurface) {
        // read these before on_commit_buffer_handler, which moves the buffer and its sync points into Smithay's Buffer
        let (new_buffer, fenced) = with_states(surface, |s| {
            let new_buffer = matches!(
                s.cached_state.get::<SurfaceAttributes>().current().buffer,
                Some(BufferAssignment::NewBuffer(_))
            );
            (new_buffer, s.cached_state.get::<DrmSyncobjCachedState>().current().acquire_point.is_some())
        });
        on_commit_buffer_handler::<Self>(surface);
        if let Some(t) = &self.toplevel {
            if t.wl_surface() == surface && !t.is_initial_configure_sent() {
                t.send_configure();
            }
        }
        if new_buffer {
            self.on_new_buffer(surface, fenced);
        }
        if !self.waiting.contains(surface) {
            self.waiting.push(surface.clone());
        }
        // answer at once rather than on the next tick of the clock: Chrome can start its next frame right away
        self.tick();
    }
}

impl BufferHandler for App {
    fn buffer_destroyed(&mut self, _buffer: &WlBuffer) {}
}

impl ShmHandler for App {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

impl DmabufHandler for App {
    fn dmabuf_state(&mut self) -> &mut DmabufState {
        &mut self.dmabuf_state
    }
    fn dmabuf_imported(&mut self, _global: &DmabufGlobal, dmabuf: Dmabuf, notifier: ImportNotifier) {
        match self.renderer.import_dmabuf(&dmabuf, None) {
            Ok(_) => {
                let _ = notifier.successful::<App>();
            }
            Err(e) => {
                eprintln!("dmabuf import failed: {e:?}");
                notifier.failed();
            }
        }
    }
}

impl DrmSyncobjHandler for App {
    fn drm_syncobj_state(&mut self) -> Option<&mut DrmSyncobjState> {
        self.syncobj_state.as_mut()
    }
}

impl XdgShellHandler for App {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }
    fn new_toplevel(&mut self, surface: ToplevelSurface) {
        let (w, h) = self.args.window_size();
        surface.with_pending_state(|s| {
            s.size = Some((w, h).into());
            s.states.set(xdg_toplevel::State::Activated);
            s.decoration_mode = Some(DecorationMode::ServerSide);
        });
        self.output.enter(surface.wl_surface());
        println!("TOPLEVEL surface {} at {:.0} ms", surface.wl_surface().id().protocol_id(), self.ms());
        // a second window (e.g. a popup window) is not our recording target; keep the first
        if self.toplevel.is_none() {
            self.toplevel = Some(surface);
        }
    }
    fn new_popup(&mut self, surface: PopupSurface, _positioner: PositionerState) {
        let _ = surface.send_configure();
    }
    fn grab(&mut self, _surface: PopupSurface, _seat: WlSeat, _serial: Serial) {}
    fn reposition_request(&mut self, surface: PopupSurface, positioner: PositionerState, token: u32) {
        surface.with_pending_state(|s| {
            s.geometry = positioner.get_geometry();
            s.positioner = positioner;
        });
        surface.send_repositioned(token);
    }
    // keep the window at our size whatever Chrome asks for
    fn fullscreen_request(&mut self, surface: ToplevelSurface, _output: Option<WlOutput>) {
        surface.send_configure();
    }
    fn maximize_request(&mut self, surface: ToplevelSurface) {
        surface.send_configure();
    }
}

impl XdgDecorationHandler for App {
    fn new_decoration(&mut self, toplevel: ToplevelSurface) {
        toplevel.with_pending_state(|s| s.decoration_mode = Some(DecorationMode::ServerSide));
        if toplevel.is_initial_configure_sent() {
            toplevel.send_pending_configure();
        }
    }
    fn request_mode(&mut self, toplevel: ToplevelSurface, _mode: DecorationMode) {
        self.new_decoration(toplevel);
    }
    fn unset_mode(&mut self, toplevel: ToplevelSurface) {
        self.new_decoration(toplevel);
    }
}

impl SeatHandler for App {
    type KeyboardFocus = WlSurface;
    type PointerFocus = WlSurface;
    type TouchFocus = WlSurface;
    fn seat_state(&mut self) -> &mut SeatState<App> {
        &mut self.seat_state
    }
}

impl OutputHandler for App {}

delegate_compositor!(App);
delegate_shm!(App);
delegate_dmabuf!(App);
delegate_drm_syncobj!(App);
delegate_xdg_shell!(App);
delegate_xdg_decoration!(App);
delegate_seat!(App);
delegate_output!(App);
delegate_presentation!(App);

#[derive(Default)]
struct ClientState {
    compositor_state: CompositorClientState,
}
impl ClientData for ClientState {
    fn initialized(&self, id: ClientId) {
        println!("CLIENT connected {id:?}");
    }
    fn disconnected(&self, id: ClientId, reason: DisconnectReason) {
        println!("CLIENT disconnected {id:?} {reason:?}");
    }
}

// ---------------------------------------------------------------- set-up

/// give up when this many frames arrive without a readable frame number and none with one
const NO_NUMBER_LIMIT: u64 = 300;

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()))
        .with_writer(std::io::stderr)
        .init();
    let args = parse_args();
    if let Some((w, h)) = args.scan_luma {
        return scan_luma(w, h);
    }

    // 1. GPU: an EGL display straight on the render node (no window system, no screen)
    let device = EGLDevice::enumerate()
        .expect("enumerate EGL devices")
        .find(|d| {
            d.render_device_path().ok().as_ref() == Some(&args.node)
                || d.drm_device_path().ok().as_ref() == Some(&args.node)
        })
        .unwrap_or_else(|| bad_args(&format!("--node {}: no EGL device for it", args.node.display())));
    let egl = unsafe { EGLDisplay::new(device) }.expect("EGL display");
    let context = EGLContext::new(&egl).expect("EGL context");
    let renderer = unsafe { GlesRenderer::new(context) }.expect("GLES renderer");
    let node = DrmNode::from_path(&args.node).expect("DRM node");

    // 2. Wayland display and the globals Chrome looks for
    let mut event_loop: EventLoop<App> = EventLoop::try_new().unwrap();
    let display: Display<App> = Display::new().unwrap();
    let dh = display.handle();

    let formats = renderer.dmabuf_formats();
    let n_formats = formats.iter().count();
    let feedback = DmabufFeedbackBuilder::new(node.dev_id(), formats).build().expect("dmabuf feedback");
    let mut dmabuf_state = DmabufState::new();
    let dmabuf_global = dmabuf_state.create_global_with_default_feedback::<App>(&dh, &feedback);

    let sync_fd: OwnedFd = OpenOptions::new().read(true).write(true).open(&args.node).expect("open render node").into();
    let sync_dev = DrmDeviceFd::new(DeviceFd::from(sync_fd));
    let syncobj_state = if supports_syncobj_eventfd(&sync_dev) {
        Some(DrmSyncobjState::new::<App>(&dh, sync_dev))
    } else {
        println!("NOTE syncobj eventfd unsupported on {}; explicit sync disabled", args.node.display());
        None
    };

    let output = Output::new(
        "FR-1".into(),
        PhysicalProperties {
            size: (0, 0).into(),
            subpixel: Subpixel::Unknown,
            make: "frame-recorder".into(),
            model: "headless".into(),
        },
    );
    let mode = OutputMode { size: args.window_size().into(), refresh: (REFRESH_HZ * 1000.0) as i32 };
    output.change_current_state(Some(mode), Some(Transform::Normal), Some(Scale::Integer(1)), Some((0, 0).into()));
    output.set_preferred(mode);
    output.create_global::<App>(&dh);

    let mut seat_state = SeatState::new();
    let mut seat: Seat<App> = seat_state.new_wl_seat(&dh, "seat0");
    if let Err(e) = seat.add_keyboard(XkbConfig::default(), 200, 25) {
        eprintln!("no keyboard: {e:?}");
    }
    seat.add_pointer();

    let mut app = App {
        compositor_state: CompositorState::new::<App>(&dh),
        xdg_shell_state: XdgShellState::new::<App>(&dh),
        _xdg_decoration_state: XdgDecorationState::new::<App>(&dh),
        shm_state: ShmState::new::<App>(&dh, vec![]),
        _output_manager_state: OutputManagerState::new_with_xdg_output::<App>(&dh),
        seat_state,
        dmabuf_state,
        _dmabuf_global: dmabuf_global,
        syncobj_state,
        _presentation_state: PresentationState::new::<App>(&dh, 1), // 1 = CLOCK_MONOTONIC
        clock: Clock::new(),
        present_seq: 0,
        renderer,
        output,
        toplevel: None,
        waiting: Vec::new(),
        frames: 0,
        fenced: 0,
        fence_waits: Vec::new(),
        other_buffers: 0,
        buffers: HashMap::new(),
        capture: None,
        finished: None,
        rec_started: None,
        dh: dh.clone(),
        handle: event_loop.handle(),
        signal: event_loop.get_signal(),
        start: Instant::now(),
        args,
    };

    let (w, h) = app.args.video;
    let mut cap = capture::Capture::new(&mut app.renderer, w, h, app.args.video_fd, !app.args.no_scan).unwrap_or_else(|e| {
        println!("FAILED {e}");
        std::process::exit(2)
    });
    cap.debug_drop = app.args.debug_drop;
    app.capture = Some(cap);

    // 3. event sources: new clients, client requests, and the frame-callback clock
    let socket = ListeningSocketSource::with_name(&app.args.socket).expect("bind wayland socket");
    let handle = event_loop.handle();
    handle
        .insert_source(socket, |stream, _, app| {
            if let Err(e) = app.dh.insert_client(stream, Arc::new(ClientState::default())) {
                eprintln!("insert client: {e}");
            }
        })
        .unwrap();
    handle
        .insert_source(Generic::new(display, Interest::READ, Mode::Level), |_, display, app| {
            // Safety: the display is never dropped while the loop runs
            unsafe { display.get_mut().dispatch_clients(app).unwrap() };
            Ok(PostAction::Continue)
        })
        .unwrap();
    let period = Duration::from_secs_f64(1.0 / REFRESH_HZ);
    handle
        .insert_source(Timer::from_duration(period), move |_, _, app| {
            app.tick();
            TimeoutAction::ToDuration(period)
        })
        .unwrap();

    // recording: finish GPU work that is done, report progress, notice the end
    if app.capture.is_some() {
        let mut last_report = Instant::now();
        let mut last_written = u64::MAX;
        handle
            .insert_source(Timer::from_duration(Duration::from_millis(1)), move |_, _, app| {
                let Some(cap) = app.capture.as_mut() else { return TimeoutAction::Drop };
                cap.poll(&mut app.renderer);
                let written = cap.written.load(std::sync::atomic::Ordering::Relaxed);
                if written != last_written && last_report.elapsed() >= Duration::from_millis(250) {
                    println!("PROGRESS {written} {}", cap.stats.accepted);
                    last_report = Instant::now();
                    last_written = written;
                }
                // frames keep coming but none carries a readable number: the strip below the picture is moved or covered
                if cap.stats.accepted == 0 && cap.stats.no_code >= NO_NUMBER_LIMIT {
                    cap.failed.lock().unwrap().get_or_insert_with(|| {
                        format!("{} frames arrived and none carries a frame number: the frame-number strip below the picture \
                                 is not visible (does the page's CSS move or cover it?)", cap.stats.no_code)
                    });
                }
                if let Some(e) = cap.failed.lock().unwrap().clone() {
                    app.finished = Some(format!("FAILED {e}"));
                    app.signal.stop();
                } else if cap.complete.load(std::sync::atomic::Ordering::Relaxed) {
                    app.finished = Some("DONE".into());
                    app.signal.stop();
                }
                TimeoutAction::ToDuration(Duration::from_millis(if cap.in_flight() > 0 { 1 } else { 2 }))
            })
            .unwrap();
    }
    // commands from the recorder on stdin
    if app.args.control {
        let (tx, rx) = channel::<String>();
        std::thread::spawn(move || {
            for line in std::io::stdin().lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
            let _ = tx.send("eof".into());
        });
        handle
            .insert_source(rx, |ev, _, app| {
                let ChannelEvent::Msg(line) = ev else { return };
                let w: Vec<&str> = line.split_whitespace().collect();
                match w.as_slice() {
                    ["range", a, b] => {
                        if let (Ok(a), Ok(b), Some(cap)) = (a.parse(), b.parse(), app.capture.as_mut()) {
                            cap.set_range(a, b);
                            println!("RANGE {a} {b}");
                        }
                    }
                    // the page has drawn its last frame: give up on any still missing and finish the video now
                    ["end"] => {
                        app.finished.get_or_insert_with(|| "END".into());
                        app.signal.stop();
                    }
                    ["quit"] | ["eof"] => {
                        app.finished.get_or_insert_with(|| "QUIT".into());
                        app.signal.stop();
                    }
                    _ => println!("UNKNOWN COMMAND {line}"),
                }
            })
            .unwrap();
    }

    println!(
        "READY {} (node {}, {} dmabuf formats, syncobj {})",
        app.args.socket,
        app.args.node.display(),
        n_formats,
        if app.syncobj_state.is_some() { "on" } else { "off" }
    );
    std::io::stdout().flush().ok();

    event_loop
        .run(None, &mut app, |app| {
            app.dh.flush_clients().ok();
            std::io::stdout().flush().ok();
        })
        .unwrap();
    app.summary();
    if let Some(mut cap) = app.capture.take() {
        let report = cap.finish(&mut app.renderer);
        let st = &cap.stats;
        let ended = app.finished.clone().unwrap_or_else(|| "STOPPED".into());
        let complete = cap.complete.load(std::sync::atomic::Ordering::Relaxed);
        let secs = app.rec_started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        let ru = unsafe {
            let mut ru: Rusage = std::mem::zeroed();
            getrusage(0, &mut ru);
            ru
        };
        let cpu = ru.ru_utime.tv_sec as f64 + ru.ru_utime.tv_usec as f64 / 1e6 + ru.ru_stime.tv_sec as f64 + ru.ru_stime.tv_usec as f64 / 1e6;
        let mut g = st.gpu_ms.clone();
        g.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |p: usize| if g.is_empty() { 0.0 } else { g[(g.len() * p / 100).min(g.len() - 1)] };
        let n = report.written.max(1) as f64;
        println!(
            "STATS written {} in {secs:.2} s ({:.1} fps), commits converted {}, without a frame number {}, repeats {}, \
             outside the range {}, slot waits {}; per frame: queue {:.3} ms, map+copy {:.3} ms, GPU latency median {:.2} ms \
             p95 {:.2} ms, blocked writing to the encoder {:.3} ms, flicker scan {:.3} ms; compositor CPU {:.2} ms per frame ({cpu:.2} s)",
            report.written,
            report.written as f64 / secs.max(1e-9),
            st.queued,
            st.no_code,
            st.repeats,
            report.outside,
            st.slot_waits,
            st.queue_ms / n,
            st.map_ms / n,
            pct(50),
            pct(95),
            report.write_ms / n,
            report.scan_ms / n,
            1e3 * cpu / n
        );
        // the flicker scan of the frames as written: how many were looked at, and which positions are flagged
        println!("SCAN {} {}", report.scanned, if report.flickers.is_empty() { "-".into() } else { ranges(&report.flickers) });
        if !report.missing.is_empty() {
            println!("MISSING {}", ranges(&report.missing));
        }
        if let Some(e) = report.error.or_else(|| ended.strip_prefix("FAILED ").map(String::from)) {
            println!("FAILED {e}");
        } else if complete {
            println!("DONE {} frames", report.written);
        } else {
            println!("INCOMPLETE {ended}: {} frames written", report.written);
        }
        std::io::stdout().flush().ok();
        // The video is finished (ffmpeg has its end of input), but Chrome is still connected: keep its display alive
        // until the recorder says quit, so it can shut Chrome down cleanly (and count its CPU time).
        if app.args.control && ended != "QUIT" {
            app.finished = None;
            event_loop
                .run(None, &mut app, |app| {
                    app.dh.flush_clients().ok();
                })
                .unwrap();
        }
    }
}

/// 3,4,5,9 -> "3-5,9"
/// `--scan-luma WxH`: the flicker scan of a finished video, whose decoded luma planes arrive on stdin. A trailing
/// partial frame is ignored.
fn scan_luma(w: usize, h: usize) {
    use std::io::Read;
    let mut input = std::io::stdin().lock();
    let mut frame = vec![0u8; w * h];
    let mut scan = flicker::Scan::new(w, h);
    let mut flagged = Vec::new();
    loop {
        match input.read_exact(&mut frame) {
            Ok(()) => flagged.extend(scan.push(&frame).map(|f| f as u32)),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => {
                println!("FAILED reading the frames: {e}");
                std::process::exit(1)
            }
        }
    }
    println!("SCAN {} {}", scan.scanned(), if flagged.is_empty() { "-".into() } else { ranges(&flagged) });
}

fn ranges(v: &[u32]) -> String {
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

#[repr(C)]
struct Timeval {
    tv_sec: i64,
    tv_usec: i64,
}
#[repr(C)]
struct Rusage {
    ru_utime: Timeval,
    ru_stime: Timeval,
    _rest: [i64; 14],
}
extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}
