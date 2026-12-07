#!/usr/bin/env python3
"""frame-recorder: a frame-exact video recorder for procedural web animations.

  recorder.py record PAGE.html [-o OUT.mp4] [options]   record a page that uses rec.js
  recorder.py scan VIDEO...                             look for one-frame flickers in finished videos
  recorder.py status [--watch]                          running and recent recordings, with live progress
  recorder.py selftest                                  record a test pattern and prove every frame arrived, in order

How a recording works (see README.md for more):
  1. Serve the page's folder over HTTP, plus rec.js at /__rec/rec.js.
  2. Start frame-recorder's own headless Wayland compositor (compositor/) and open Chrome on it, so nothing appears on
     screen.
  3. The page, in record mode, renders each frame for an exact time t, and rec.js shows it to the compositor with its
     frame number in a strip under the picture.
  4. The compositor converts each frame to NV12 on the GPU and writes it to ffmpeg strictly in frame order (NVENC).
  5. Afterwards, one-frame flickers and missing frames are re-recorded and spliced in.
  A watchdog kills the browser if its GPU memory runs away; --gentle (the default) leaves the GPU room for other work.
"""
import argparse, functools, http.server, json, os, re, shutil, signal, socket, subprocess, sys, tempfile, threading, time, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
DEVNULL = subprocess.DEVNULL
COMPOSITOR = os.path.join(HERE, 'compositor', 'target', 'release', 'fr-compositor')
STRIP_ROWS = 8                                       # native backend: rows below the picture carrying the frame number (rec.js present mode)
STATUS_DIR = os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'frame-recorder', 'runs')
RUNNING = ('starting', 'recording', 'finishing')


def say(*a):
    print('[rec]', *a, flush=True)


def fmt_dur(s):
    if s is None: return '?'
    s = int(round(s))
    return f'{s // 3600}h{s % 3600 // 60:02d}m' if s >= 3600 else f'{s // 60}m{s % 60:02d}s' if s >= 60 else f'{s}s'


def bar(frac, width=20):
    n = max(0, min(width, round(frac * width)))
    return '█' * n + '░' * (width - n)


# ───────────────────────────── live progress ─────────────────────────────
class Progress:
    """Live progress for one recording, in three forms:
      - a JSON status file in STATUS_DIR, rewritten about twice a second (read by `recorder.py status`, and by a dashboard later)
      - a progress line every --progress-every seconds
      - a 'MILESTONE n%' line each time another --milestone percent of the frames is done (easy to watch for from outside)"""

    def __init__(self, a, name, page, out, mode):
        os.makedirs(a.status_dir, exist_ok=True)
        self.id = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{name}"
        self.path = os.path.join(a.status_dir, self.id + '.json')
        self.step, self.every = a.milestone, a.progress_every
        self.next_milestone = a.milestone
        self.window, self.last_print, self.last_write, self.t_record = [], 0.0, 0.0, None
        self.d = {'id': self.id, 'name': name, 'page': page, 'output': out, 'pid': os.getpid(), 'mode': mode, 'codec': a.codec,
                  'state': 'starting', 'started_at': time.time(), 'updated_at': time.time(), 'frames': 0, 'total': None, 'percent': 0.0,
                  'fps': 0.0, 'fps_avg': 0.0, 'eta_s': None, 'elapsed_s': 0.0, 'gpu_util': None, 'gpu_mem_mib': None, 'gpu_peak_mib': None,
                  'error': None, 'result': None}
        self.write(force=True)

    def write(self, force=False):
        now = time.time()
        if not force and now - self.last_write < 0.5: return
        self.d['updated_at'] = now
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as f: json.dump(self.d, f)
        os.replace(tmp, self.path)                    # atomic: readers never see half a file
        self.last_write = now

    def tick(self, S, watch):
        now, n, total = time.time(), S.frames, S.total
        if total and self.t_record is None: self.t_record = now
        self.window.append((now, n))
        while len(self.window) > 2 and now - self.window[0][0] > 5: self.window.pop(0)
        (t0, n0) = self.window[0]
        rate = (n - n0) / (now - t0) if now - t0 > 0.5 else 0.0
        eta = (total - n) / rate if total and rate > 0 else None
        self.d.update(state='recording' if total else 'starting', frames=n, total=total, percent=round(100 * n / total, 2) if total else 0.0,
                      fps=round(rate, 2), fps_avg=round(n / max(1e-6, now - self.t_record), 2) if self.t_record else 0.0, eta_s=eta,
                      elapsed_s=round(now - self.d['started_at'], 1),
                      gpu_util=watch.util if watch else None, gpu_mem_mib=watch.mem if watch else None, gpu_peak_mib=watch.peak if watch else None)
        self.write()
        gpu = f'GPU {watch.util}% {watch.mem} MiB' if watch and watch.ok else ''
        if total and self.step > 0:
            while 100 * n / total >= self.next_milestone and self.next_milestone < 100:
                say(f'MILESTONE {self.next_milestone:g}% · frame {n}/{total} · {rate:.1f} fps · ETA {fmt_dur(eta)} · {gpu}')
                self.next_milestone += self.step
        if self.every > 0 and now - self.last_print >= self.every:
            say(f'{bar(n / total if total else 0)} {self.d["percent"]:5.1f}%  frame {n}/{total or "?"}  {rate:5.1f} fps  ETA {fmt_dur(eta)}  {gpu}' if total
                else f'starting: loading the page… ({fmt_dur(now - self.d["started_at"])})')
            self.last_print = now

    def finish(self, state, **extra):
        self.d.update(state=state, elapsed_s=round(time.time() - self.d['started_at'], 1), eta_s=0 if state == 'done' else None, **extra)
        self.write(force=True)


# ───────────────────────────── encoder ─────────────────────────────
class Encoder:
    """ffmpeg reading frames on stdin (NV12 from the compositor, raw frames from the page backend, or PNGs from the
    older protocol) and encoding with NVENC."""
    CODECS = {
        'h264': ['-c:v', 'h264_nvenc', '-profile:v', 'high', '-bf', '0'],
        'hevc': ['-c:v', 'hevc_nvenc', '-profile:v', 'main', '-bf', '0', '-tag:v', 'hvc1'],
        'av1': ['-c:v', 'av1_nvenc'],
    }

    def __init__(self, out, codec='av1', cq=19, fps=60, null=False, preset='p4', maxrate=0):
        self.out, self.codec, self.cq, self.fps, self.proc, self.kind, self.null = out, codec, cq, fps, None, None, null
        self.preset, self.maxrate = preset, maxrate
        self.cpu_s = None                             # ffmpeg's CPU time, filled in by close()

    def start(self, kind, w=None, h=None, pix_fmt='rgba'):
        if self.null: self.kind = kind; return       # profiling: accept frames and throw them away
        if self.proc:
            if kind != self.kind: raise RuntimeError(f'page switched from {self.kind} to {kind} frames')
            return
        fps = f'{self.fps:g}'
        tags = ['-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
        nv12 = pix_fmt == 'nv12' and kind == 'raw'
        # NV12 frames were already converted on the page's GPU (BT.709, limited range). The input must say so: untagged,
        # ffmpeg assumes BT.601 and silently re-converts them through RGB (shifting the colours and costing CPU).
        inp = (['-f', 'rawvideo', '-pix_fmt', pix_fmt, '-s', f'{w}x{h}', '-framerate', fps, *(tags if nv12 else []), '-i', '-'] if kind == 'raw'
               else ['-f', 'image2pipe', '-framerate', fps, '-c:v', 'png', '-i', '-'])
        # RGBA and PNG frames are converted here. Either way the file says BT.709, so players don't guess the colours.
        convert = [] if nv12 else ['-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p']
        extra = os.environ.get('FRAME_RECORDER_ENCODER_ARGS', '').split()   # testing, e.g. "-split_encode_mode forced"
        # No ceiling (maxrate 0) leaves the quality to --cq alone; a ceiling caps the bitrate and so the file size.
        cap = ['-maxrate', f'{self.maxrate:g}M', '-bufsize', f'{2 * self.maxrate:g}M'] if self.maxrate > 0 else []
        args = ['ffmpeg', '-y', '-loglevel', 'error', *inp, *self.CODECS[self.codec], *extra,
                '-preset', self.preset, '-tune', 'hq', '-rc', 'vbr', '-cq', str(self.cq), '-b:v', '0', *cap,
                '-spatial-aq', '1', '-g', str(round(self.fps)), *convert, *tags,
                '-fps_mode', 'cfr', '-r', fps, '-movflags', '+faststart', self.out]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE)
        self.kind = kind
        try:
            import fcntl
            fcntl.fcntl(self.proc.stdin.fileno(), 1031, 1 << 20)   # F_SETPIPE_SZ: a 1 MB pipe means fewer wake-ups per frame
        except Exception:
            pass

    def write(self, data):
        if not self.null: self.proc.stdin.write(data)

    def close(self):
        if self.null: return 0
        if not self.proc: return None
        try: self.proc.stdin.close()
        except BrokenPipeError: pass
        rc, ru = reap(self.proc, 120)
        if ru: self.cpu_s = ru.ru_utime + ru.ru_stime
        return rc


def reap(proc, timeout):
    """Wait for a child and return (exit code, its resource usage incl. the children it waited for), killing it after timeout."""
    deadline = time.time() + timeout
    while True:
        try: pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
        except ChildProcessError:                     # already reaped elsewhere (e.g. by Popen.poll)
            return proc.returncode, None
        if pid:
            proc.returncode = os.waitstatus_to_exitcode(status)
            return proc.returncode, ru
        if time.time() > deadline:
            proc.kill(); deadline = time.time() + 5
        time.sleep(.02)


class FrameSink:
    """Frames can arrive out of order (several are in flight at once); write them to the encoder strictly by index."""

    def __init__(self, enc, max_buffered=8, start=0):
        self.enc, self.max, self.buf, self.next, self.closed, self.err = enc, max_buffered, {}, start, False, None
        self.start = start                            # a parallel slice starts at its first global frame index
        self.t_write = 0.0                            # time spent blocked writing into ffmpeg (its back-pressure)
        self.cv = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def put(self, i, data):
        with self.cv:
            while len(self.buf) >= self.max and i != self.next and not self.err and not self.closed:
                self.cv.wait(1)                       # back-pressure: the page slows down when the encoder can't keep up
            if self.err: raise RuntimeError(f'encoder failed: {self.err}')
            if i < self.next or i in self.buf: raise RuntimeError(f'frame {i} arrived twice')
            self.buf[i] = data
            self.cv.notify_all()

    def _run(self):
        while True:
            with self.cv:
                while self.next not in self.buf and not self.closed: self.cv.wait()
                if self.next not in self.buf: return
                data = self.buf.pop(self.next)
            try:
                t0 = time.perf_counter(); self.enc.write(data); self.t_write += time.perf_counter() - t0
            except Exception as e:
                with self.cv: self.err = e; self.cv.notify_all()
                return
            with self.cv:
                self.next += 1
                self.cv.notify_all()

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.thread.join()
        return self.next - self.start


# ───────────────────────────── the page's side of the conversation ─────────────────────────────
class Session:
    def __init__(self, enc):
        self.enc, self.sink, self.total, self.stats, self.error, self.frame_bytes = enc, None, None, None, None, None
        self.done = threading.Event()
        self.started = threading.Event()              # the page began recording (rec.js /start, or a first legacy frame)
        self.requests = []                            # recent non-frame requests to our server, for start-up diagnosis
        self.last_frame = time.time()
        self.t_read = self.t_put = 0.0; self.n_recv = 0   # profiling: receiving bodies, waiting to hand them to the sink
        self.native = None                            # native backend: the compositor, which writes the frames itself
        self.native_written, self.native_result = 0, {}
        self.page_done = threading.Event()

    def note_request(self, method, path, code):
        if not path.startswith(('/__rec/frame', '/frame')):
            self.requests.append(f'{method} {path.split("?")[0]} {code}')
            del self.requests[:-12]

    @property
    def frames(self):
        if self.native: return self.native_written
        return self.sink.next - self.sink.start if self.sink else 0

    def compositor_line(self, line):
        """A line from the native compositor (see compositor/src/main.rs)."""
        w = line.split()
        if not w: return
        if w[0] == 'PROGRESS':
            self.native_written = int(w[1]); self.last_frame = time.time()
        elif w[0] == 'DONE':
            self.native_written = self.native_result['written'] = int(w[1]); self.done.set()
        elif w[0] == 'MISSING':
            self.native_result['missing'] = frame_list(w[1])
        elif w[0] == 'SCAN':                          # the compositor's flicker scan of the frames it wrote
            self.native_result['scan'] = (int(w[1]), [] if w[2] == '-' else frame_list(w[2]))
        elif w[0] == 'STATS':
            self.native_result['stats'] = line[6:]
        elif w[0] in ('FAILED', 'INCOMPLETE'):
            self.fail('compositor: ' + line)
        elif ' WARN ' in line or ' ERROR ' in line or w[0] in ('IMPORT', 'UNKNOWN'):
            say('compositor:', line[:200])

    def fail(self, msg):
        if not self.error:
            self.error = msg
            say('FAILED:', msg)
        self.done.set()

    def handle(self, path, body, t_read=0.0):
        p, _, qs = path.partition('?')
        q = urllib.parse.parse_qs(qs)
        if p == '/__rec/frame':
            if not self.sink: raise RuntimeError('frame before start')
            if len(body) != self.frame_bytes: raise RuntimeError(f'frame has {len(body)} bytes, expected {self.frame_bytes}')
            t0 = time.perf_counter(); self.sink.put(int(q['i'][0]), body)
            self.t_put += time.perf_counter() - t0; self.t_read += t_read; self.n_recv += 1
            self.last_frame = time.time()
        elif p == '/__rec/start' and self.native:
            cfg = json.loads(body)
            if not cfg.get('present'): raise RuntimeError('the native backend needs a rec.js with present mode (&present=1)')
            self.total = cfg['frames']
            self.native.send(f"range {cfg['first']} {cfg['last']}")
            part = f" (slice {cfg['chunk'] + 1}/{cfg['chunks']}: frames {cfg['first']}-{cfg['last'] - 1} of {cfg['total']}, warm-up {cfg.get('warmup')})" if cfg.get('chunks', 1) > 1 else ''
            say(f"page: {cfg['frames']} frames{part}, {cfg['width']}x{cfg['height']} @ {cfg['fps']:g} fps, from t={cfg['t0']:g}s, "
                f"shown to the native compositor (NV12 on its GPU), scale {cfg.get('scale', 'box')}, {cfg.get('api', 'render')}, gentle {cfg['gentle']:g}")
            self.last_frame = time.time(); self.started.set()
        elif p == '/__rec/start':
            cfg = json.loads(body)
            fmt = cfg.get('format', 'rgba')
            if fmt not in ('rgba', 'nv12'): raise RuntimeError(f'unknown frame format {fmt}')
            self.total, self.frame_bytes = cfg['frames'], cfg['width'] * cfg['height'] * (4 if fmt == 'rgba' else 3) // (1 if fmt == 'rgba' else 2)
            self.enc.start('raw', cfg['width'], cfg['height'], fmt)
            self.sink = FrameSink(self.enc, start=cfg.get('first', 0))
            part = f" (slice {cfg['chunk'] + 1}/{cfg['chunks']}: frames {cfg['first']}-{cfg['last'] - 1} of {cfg['total']}, warm-up {cfg.get('warmup')})" if cfg.get('chunks', 1) > 1 else ''
            say(f"page: {cfg['frames']} frames{part}, {cfg['width']}x{cfg['height']} @ {cfg['fps']:g} fps, from t={cfg['t0']:g}s, "
                f"{fmt.upper()}, verify {cfg['verify']} (tolerance {cfg.get('tol', '?')}, {cfg.get('tolpx', 0)} px), scale {cfg.get('scale', 'box')}, "
                f"{cfg.get('api', 'render')}, gentle {cfg['gentle']:g}")
            self.last_frame = time.time(); self.started.set()
        elif p == '/__rec/log':
            say('page:', body.decode(errors='replace'))
        elif p == '/__rec/fail':
            self.fail('page: ' + body.decode(errors='replace'))
        elif p == '/__rec/done':
            self.stats = json.loads(body or b'{}')
            self.page_done.set()
            if not self.native: self.done.set()      # native: done once the compositor has written the last frame
        # an older protocol, from before rec.js (PNG frames, /info, /done); page backend only
        elif p == '/frame':
            if not self.sink:
                self.enc.start('png')
                self.sink = FrameSink(self.enc)
                self.started.set()
            self.sink.put(int(q['i'][0]), body)
            self.last_frame = time.time()
        elif p == '/info':
            say('page:', body.decode(errors='replace'))
        elif p == '/done':
            self.done.set()
        else:
            raise RuntimeError('unknown endpoint ' + p)


def frame_list(text):
    """'3-5,9' -> [3, 4, 5, 9]"""
    return [x for part in text.split(',') for x in (range(int(part.split('-')[0]), int(part.split('-')[1]) + 1) if '-' in part else [int(part)])]


class Handler(http.server.SimpleHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'   # keep-alive: frames reuse connections

    def __init__(self, *a, session=None, **k):
        self.session = session
        super().__init__(*a, **k)

    def log_message(self, *a):
        pass

    def log_request(self, code='-', size='-'):
        self.session.note_request(self.command, self.path, code)

    def do_GET(self):
        if self.path.split('?')[0] == '/__rec/blank':  # the native backend's first page: an app window at our own address
            body = b'<!doctype html><meta charset="utf-8"><title>frame-recorder</title><body style="margin:0;background:#000">'
            self.send_response(200); self.send_header('Content-Type', 'text/html'); self.send_header('Content-Length', str(len(body))); self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split('?')[0] == '/favicon.ico' and not os.path.exists(self.translate_path(self.path)):
            self.send_response(204); self.send_header('Content-Length', '0'); self.end_headers()   # no icon, and no console error about it
            return
        super().do_GET()

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def translate_path(self, path):
        p = urllib.parse.unquote(path.split('?', 1)[0])
        if p.startswith('/__rec/'):
            return os.path.join(HERE, 'rec.js') if p == '/__rec/rec.js' else os.path.join(HERE, '__missing__')
        return super().translate_path(path)

    def do_POST(self):
        t0 = time.perf_counter()
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        status = 200
        try:
            self.session.handle(self.path, body, time.perf_counter() - t0)
        except Exception as e:
            self.session.fail(str(e))
            status = 500
        self.send_response(status)
        self.send_header('Content-Length', '0')
        self.end_headers()


# ───────────────────────────── browser, display, watchdog ─────────────────────────────
class InvisibleDisplay:
    """A private KWin compositor that renders into memory: Chrome gets a real, GPU-backed window that nobody sees."""

    def __init__(self, name, w=1920, h=1080):
        self.name = name
        self.path = os.path.join(os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}'), name)
        env = {k: v for k, v in os.environ.items() if k not in ('DISPLAY', 'WAYLAND_DISPLAY')}
        self.proc = subprocess.Popen(['dbus-run-session', 'kwin_wayland', '--virtual', '--socket', name, '--width', str(w), '--height', str(h)],
                                     env=env, stdout=DEVNULL, stderr=DEVNULL, start_new_session=True)
        deadline = time.time() + 15
        while time.time() < deadline:
            if self.proc.poll() is not None: raise RuntimeError('kwin_wayland exited during start-up')
            try:
                s = socket.socket(socket.AF_UNIX); s.connect(self.path); s.close()
                return
            except OSError:
                time.sleep(.05)
        self.stop()
        raise RuntimeError('the invisible display did not start')

    def stop(self):
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(5)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)


CDN_PATTERNS = ['https://cdn.jsdelivr.net/*', 'https://unpkg.com/*', 'https://cdnjs.cloudflare.com/*', 'https://esm.sh/*', 'https://cdn.skypack.dev/*']


class NativeDisplay:
    """frame-recorder's own headless compositor (compositor/): Chrome shows its frames to it as GPU buffers,
    and it converts them to NV12 on the GPU and writes them straight into ffmpeg, in frame order. Nothing is on screen."""

    def __init__(self, name, w, h, video_fd, on_line):
        if not os.access(COMPOSITOR, os.X_OK):
            raise RuntimeError(f'{COMPOSITOR} is missing: run "cargo build --release" in {os.path.dirname(os.path.dirname(os.path.dirname(COMPOSITOR)))}')
        self.name, self.lines, self.ready = name, [], threading.Event()
        extra = os.environ.get('FRAME_RECORDER_COMPOSITOR_ARGS', '').split()   # testing, e.g. "--debug-drop 100"
        self.proc = subprocess.Popen([COMPOSITOR, '--socket', name, '--video', f'{w}x{h}', '--video-fd', str(video_fd), '--control', *extra],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     pass_fds=(video_fd,), start_new_session=True)
        threading.Thread(target=self._read, args=(on_line,), daemon=True).start()
        if not self.ready.wait(15) or self.proc.poll() is not None:
            self.stop(5)
            raise RuntimeError('the native compositor did not start: ' + ' | '.join(self.lines[-5:]))

    def _read(self, on_line):
        for line in self.proc.stdout:
            line = line.rstrip()
            self.lines.append(line); del self.lines[:-50]
            if line.startswith('READY'): self.ready.set()
            try: on_line(line)
            except Exception as e: say('compositor line not understood:', line[:120], e)
        self.ready.set()

    def send(self, cmd):
        try: self.proc.stdin.write(cmd + '\n'); self.proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError): pass

    def stop(self, timeout=60):
        """Ask it to finish (it drains the GPU and the writer first) and wait; kill it if it hangs."""
        if self.proc.poll() is None: self.send('quit')
        try: self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL); self.proc.wait()


def cdn_get(url, cache_dir, tries=3, timeout=20):
    """A CDN file from the local cache, downloading it once (with a timeout and retries) if it isn't there yet."""
    import hashlib, urllib.request, urllib.error
    path = os.path.join(cache_dir, hashlib.sha1(url.encode()).hexdigest())
    if os.path.exists(path + '.body'):
        with open(path + '.body', 'rb') as f: body = f.read()
        with open(path + '.type') as f: ctype = f.read()
        return body, ctype, True
    last = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'frame-recorder'}), timeout=timeout) as r:
                body, ctype = r.read(), r.headers.get('Content-Type', 'application/octet-stream')
            os.makedirs(cache_dir, exist_ok=True)
            for ext, data, mode in (('.body', body, 'wb'), ('.type', ctype, 'w')):
                with open(path + ext + '.tmp', mode) as f: f.write(data)
                os.replace(path + ext + '.tmp', path + ext)
            with open(os.path.join(cache_dir, 'index.txt'), 'a') as f: f.write(f'{os.path.basename(path)} {url}\n')
            return body, ctype, False
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500: raise RuntimeError(f'{url}: HTTP {e.code}')
            last = e
        except Exception as e:
            last = e
        time.sleep(1 + k)
    raise RuntimeError(f'{url}: {last}')


class DevTools:
    """Chrome DevTools protocol over --remote-debugging-pipe (Chrome reads fd 3, writes fd 4). It gives us:
      - the page's console messages and uncaught errors (errors are echoed; everything with --page-console)
      - which requests are still pending, for diagnosing a page that never starts
      - CDN files (three.js etc.) served from a local cache: downloaded once with a timeout and retries, then from disk,
        so a stalled CDN download can no longer freeze a recording at start-up."""

    def __init__(self, rfd, wfd, cdn_dir=None, echo_all=False):
        self.rfd, self.wfd, self.cdn_dir, self.echo_all = rfd, wfd, cdn_dir, echo_all
        self.lock, self.next_id, self.waiting = threading.Lock(), 0, {}
        self.session, self.closed, self.js_profile = None, False, False
        self.console, self.pending, self.failed = [], {}, []
        self.cdn = {'cache': 0, 'download': 0, 'errors': []}
        threading.Thread(target=self._read, daemon=True).start()

    def _write(self, data):
        while data:
            n = os.write(self.wfd, data)
            data = data[n:]

    def call(self, method, params=None, session=None, timeout=15):
        with self.lock:
            self.next_id += 1
            i = self.next_id
            box = self.waiting[i] = [threading.Event(), None]
            msg = {'id': i, 'method': method, 'params': params or {}}
            if session: msg['sessionId'] = session
            self._write(json.dumps(msg).encode() + b'\0')
        if not box[0].wait(timeout) or box[1] is None:
            self.waiting.pop(i, None)
            raise RuntimeError(f'DevTools {method}: no reply' + (' (browser gone)' if self.closed else ''))
        self.waiting.pop(i, None)
        if 'error' in box[1]: raise RuntimeError(f"DevTools {method}: {box[1]['error'].get('message')}")
        return box[1].get('result', {})

    def _read(self):
        buf = b''
        while True:
            try: chunk = os.read(self.rfd, 1 << 20)
            except OSError: chunk = b''
            if not chunk:
                self.closed = True
                for box in list(self.waiting.values()): box[0].set()
                return
            buf += chunk
            while b'\0' in buf:
                raw, buf = buf.split(b'\0', 1)
                try: m = json.loads(raw)
                except ValueError: continue
                if 'id' in m:
                    box = self.waiting.get(m['id'])
                    if box: box[1] = m; box[0].set()
                else:
                    try: self._event(m)
                    except Exception as e: say('devtools event error:', e)

    def _event(self, m):
        meth, p = m.get('method'), m.get('params', {})
        if meth == 'Fetch.requestPaused':
            threading.Thread(target=self._serve_cdn, args=(p, m.get('sessionId')), daemon=True).start()
        elif meth == 'Runtime.consoleAPICalled':
            text = ' '.join(str(a.get('value', a.get('description', a.get('type', '')))) for a in p.get('args', []))
            self._console(p.get('type', 'log'), text)
        elif meth == 'Runtime.exceptionThrown':
            d = p.get('exceptionDetails', {})
            self._console('exception', f"{(d.get('exception') or {}).get('description') or d.get('text')} ({d.get('url', '')}:{d.get('lineNumber', '?')})")
        elif meth == 'Log.entryAdded':
            e = p.get('entry', {})
            self._console(e.get('level', 'log'), f"{e.get('text', '')} {e.get('url', '')}".strip())
        elif meth == 'Network.requestWillBeSent':
            self.pending[p['requestId']] = (p['request']['url'], time.time())
        elif meth == 'Network.loadingFinished':
            self.pending.pop(p['requestId'], None)
        elif meth == 'Network.loadingFailed':
            url = self.pending.pop(p['requestId'], ('?', 0))[0]
            self.failed.append(f"{url}: {p.get('errorText')}")

    def _console(self, level, text):
        self.console.append((time.time(), level, text))
        del self.console[:-40]
        if level in ('error', 'exception', 'assert') or self.echo_all:
            say(f'page console {level}: {text[:400]}')

    def _serve_cdn(self, p, session):
        url, rid = p['request']['url'], p['requestId']
        try:
            body, ctype, cached = cdn_get(url, self.cdn_dir)
            self.cdn['cache' if cached else 'download'] += 1
            import base64
            self.call('Fetch.fulfillRequest', {'requestId': rid, 'responseCode': 200, 'body': base64.b64encode(body).decode(), 'responseHeaders': [
                {'name': 'Content-Type', 'value': ctype}, {'name': 'Access-Control-Allow-Origin', 'value': '*'}]}, session, timeout=30)
        except Exception as e:
            self.cdn['errors'].append(str(e))
            say(f'cdn: could not serve {url}: {e}')
            try: self.call('Fetch.failRequest', {'requestId': rid, 'errorReason': 'Failed'}, session)
            except Exception: pass

    def open(self, url):
        """Attach to the blank start page, switch on what we watch, then navigate (so even the first request is seen)."""
        deadline = time.time() + 20
        while True:
            pages = [t for t in self.call('Target.getTargets')['targetInfos'] if t['type'] == 'page']
            if pages: break
            if time.time() > deadline: raise RuntimeError('the browser opened no page')
            time.sleep(.1)
        s = self.session = self.call('Target.attachToTarget', {'targetId': pages[0]['targetId'], 'flatten': True})['sessionId']
        for meth, params in (('Runtime.enable', {}), ('Log.enable', {}), ('Network.enable', {'maxPostDataSize': 0})):
            self.call(meth, params, s)
        if self.cdn_dir:
            self.call('Fetch.enable', {'patterns': [{'urlPattern': u, 'requestStage': 'Request'} for u in CDN_PATTERNS]}, s)
        if self.js_profile:                           # V8's sampling profiler, from before the page loads
            self.call('Profiler.enable', None, s)
            self.call('Profiler.setSamplingInterval', {'interval': 200}, s)   # microseconds
            self.call('Profiler.start', None, s)
        self.call('Page.navigate', {'url': url}, s)

    def save_js_profile(self, path):
        """Stop the profiler and write a .cpuprofile (opens in Chrome DevTools' Performance panel; tools/jsprofile.py summarises it)."""
        prof = self.call('Profiler.stop', None, self.session, timeout=60)['profile']
        with open(path, 'w') as f: json.dump(prof, f)
        say(f'js profile: {len(prof.get("samples", []))} samples -> {path}')

    def recording_started(self):
        """Stop tracking requests once frames flow: each frame is a request, and we only need these to diagnose start-up."""
        try: self.call('Network.disable', None, self.session, timeout=5)
        except Exception: pass

    def diagnosis(self):
        now, out = time.time(), []
        if self.pending: out.append('requests still pending: ' + '; '.join(f'{u[:120]} ({now - t:.0f}s)' for u, t in list(self.pending.values())[:6]))
        if self.failed: out.append('requests that failed: ' + '; '.join(f[:160] for f in self.failed[-5:]))
        if self.cdn['errors']: out.append('CDN errors: ' + '; '.join(self.cdn['errors'][-3:]))
        msgs = [f'{lv}: {tx[:200]}' for _, lv, tx in self.console[-6:]]
        if msgs: out.append('last console messages: ' + ' | '.join(msgs))
        return out


def launch_browser(browser, display, profile, extra, log_path, window=(1920, 1080), native=None):
    """Chrome on the invisible display, on a blank page, with a DevTools pipe; returns (process, read fd, write fd).
    native: the URL of a blank page to open as an app window. The window itself is recorded then, so nothing may add
    browser UI to it: no tab strip or toolbar, and no --no-sandbox (it adds a warning bar). about:blank as an app opens a
    normal browser window instead, hence a page of our own, at the same address as the page to record."""
    env = dict(os.environ, __NV_PRIME_RENDER_OFFLOAD='1', __GLX_VENDOR_LIBRARY_NAME='nvidia')
    flags = ['--no-first-run', '--no-default-browser-check', *([] if native else ['--no-sandbox']), '--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl-egl',
             '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding', '--disable-background-timer-throttling',
             '--disable-extensions', '--disable-component-update', '--disable-sync', '--hide-scrollbars', '--force-device-scale-factor=1',
             f'--window-size={window[0]},{window[1]}', '--user-data-dir=' + profile, '--remote-debugging-pipe', '--enable-logging=stderr', '--v=0',
             '--disable-background-networking',           # no push-messaging sign-ins, update checks etc. from the recording browser
             '--enable-features=NetworkServiceInProcess2,WebGPU']  # frames go through one process fewer on their way to the recorder; WebGPU so pages
             # that use it get the real thing (WebGL pages record byte-identically with it on). Never add 'Vulkan' here: see resolve_backend
    if display:
        env['WAYLAND_DISPLAY'] = display.name
        env.pop('DISPLAY', None)
        flags.append('--ozone-platform=wayland')
    import fcntl
    def high(fd):                                     # park pipe ends at fd >= 10, so moving them onto 3 and 4 can't clobber one another
        h = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 10); os.close(fd); return h
    to_chrome_r, to_chrome_w = map(high, os.pipe())
    from_chrome_r, from_chrome_w = map(high, os.pipe())
    # Chrome wants the pipe on fds 3 and 4; let a tiny shell move them there and exec Chrome (same pid, no preexec_fn)
    sh = f'exec 3<&{to_chrome_r} 4>&{from_chrome_w} {to_chrome_r}<&- {from_chrome_w}>&-; exec "$0" "$@"'
    log = open(log_path, 'w')
    start = [f'--app={native}'] if native else ['about:blank']
    proc = subprocess.Popen(['sh', '-c', sh, browser, *flags, *extra, *start], env=env, stdout=DEVNULL, stderr=log,
                            pass_fds=(to_chrome_r, from_chrome_w))
    log.close()
    os.close(to_chrome_r); os.close(from_chrome_w)
    return proc, from_chrome_r, to_chrome_w


CHROME_LOG_NOISE = ("is not compatible with Vulkan",     # harmless with our Wayland + GL set-up
                    "google_apis/gcm",                    # Chrome's push-messaging sign-in chatter, unrelated to the page
                    "Frame latency is negative")          # native backend: our display reports frames shown within ~1 ms; pacing is unaffected


def tree_cpu(root_pid):
    """CPU seconds used so far by a process and all its descendants, by kind (read from /proc while they still run, so it
    does not depend on who reaps whom)."""
    hz, procs = os.sysconf('SC_CLK_TCK'), {}
    for pid in os.listdir('/proc'):
        if not pid.isdigit(): continue
        try:
            st = open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()
            args = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\0', b' ').decode(errors='replace')
            procs[int(pid)] = (int(st[1]), (int(st[11]) + int(st[12])) / hz, args)
        except (OSError, IndexError, ValueError):
            pass
    tree, new = {root_pid}, True
    while new:
        new = {p for p, (pp, _, _) in procs.items() if pp in tree} - tree
        tree |= new
    kinds = {}
    for p in tree & procs.keys():
        args = procs[p][2]
        k = next((name for flag, name in (('--type=renderer', 'renderer'), ('--type=gpu-process', 'gpu'), ('--type=utility', 'utility'),
                                          ('--type=zygote', 'zygote')) if flag in args), 'browser')
        kinds[k] = kinds.get(k, 0.0) + procs[p][1]
    return kinds


def tail_lines(path, n=8, match=('ERROR', 'FATAL', 'error')):
    try:
        with open(path, errors='replace') as f:
            lines = [l.rstrip() for l in f if any(m in l for m in match) and not any(x in l for x in CHROME_LOG_NOISE)]
        return lines[-n:]
    except OSError:
        return []


class GPUWatch(threading.Thread):
    """Samples the browser's GPU memory and the GPU's load every 2 s; calls on_limit if memory passes the limit."""

    def __init__(self, browser_pid, limit, on_limit):
        super().__init__(daemon=True)
        self.pid, self.limit, self.on_limit = str(browser_pid), limit, on_limit
        self.stop, self.peak, self.utils, self.mem, self.util = threading.Event(), 0, [], 0, 0
        self.ok = shutil.which('nvidia-smi') is not None

    def sample(self):
        rows = [r.split(None, 2) for r in subprocess.run(['ps', '-eo', 'pid=,ppid=,args='], capture_output=True, text=True).stdout.splitlines()]
        tree, new = {self.pid}, True
        while new:
            new = {r[0] for r in rows if len(r) == 3 and r[1] in tree} - tree
            tree |= new
        gpu = {r[0] for r in rows if len(r) == 3 and r[0] in tree and '--type=gpu-process' in r[2]}
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
        mem = sum(int(m) for p, m in (l.split(', ') for l in apps.strip().splitlines() if ', ' in l) if p in gpu)
        util = int(subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0])
        return mem, util

    def run(self):
        while self.ok and not self.stop.is_set():
            try:
                self.mem, self.util = self.sample()
                self.peak = max(self.peak, self.mem)
                self.utils.append(self.util)
                if self.mem > self.limit:
                    self.on_limit(self.mem)
                    return
            except Exception as e:
                say('watchdog error:', e)
            self.stop.wait(2)


# ───────────────────────────── commands ─────────────────────────────
def _sigterm(*_):
    raise KeyboardInterrupt


def resolve_backend(a):
    """'auto' (the default) is the native backend, unless an option needs the page backend."""
    needs_page = [opt for opt, on in (('--visible', getattr(a, 'visible', False)), ('--verify', a.verify != 'off')) if on]
    if a.backend == 'auto': return 'page' if needs_page else 'native'
    if a.backend == 'native' and needs_page: sys.exit(f'{needs_page[0]} needs the page backend (--backend page)')
    if a.backend == 'page' and not needs_page:
        say("DEPRECATED: --backend page is the old capture method and about half as fast. It is kept only for --visible and --verify. "
            "If the native backend recorded no frames, find out why instead of switching: usually a browser switch stopped Chrome "
            "sending GPU buffers (see the chrome log), e.g. 'Vulkan' in --enable-features.")
    for f in getattr(a, 'chrome_flag', None) or []:
        if f.startswith('--enable-features=') and 'vulkan' in f.lower().split('=', 1)[1].split(','):
            say("WARNING: 'Vulkan' in --enable-features makes Chrome on Wayland stop sending GPU buffers, so the native backend records "
                "0 frames. It is not needed for WebGPU, which the recorder already switches on.")
        if f == '--enable-unsafe-webgpu':
            say("WARNING: --enable-unsafe-webgpu adds a warning bar that makes the window too short to record. It is not needed for WebGPU.")
    return a.backend


def cmd_record(a):
    a.backend = resolve_backend(a)
    if a.parallel > 1: return cmd_parallel(a)
    signal.signal(signal.SIGTERM, _sigterm)
    page = os.path.abspath(a.page)
    if not os.path.isfile(page): sys.exit(f'no such page: {page}')
    root = os.path.abspath(a.root) if a.root else os.path.dirname(page)
    rel = os.path.relpath(page, root).replace(os.sep, '/')
    if rel.startswith('..'): sys.exit('the page must be inside --root')
    out = os.path.abspath(a.output or os.path.splitext(os.path.basename(page))[0] + '.mp4')
    gentle = 0.0 if a.fast else a.gentle
    native = a.backend == 'native'
    q = {'record': '1', 'fps': f'{a.fps:g}', 'verify': a.verify, 'gentle': f'{gentle:g}'}
    if native: q['present'] = '1'
    vw, vh = (int(x) for x in a.size.lower().split('x')) if a.size else (1920, 1080)
    if a.debug_nosend: q['nosend'] = '1'
    if a.tolerance is not None: q['tol'] = f'{a.tolerance:g}'
    if a.tolerance_pixels is not None: q['tolpx'] = str(a.tolerance_pixels)
    if a.scale: q['scale'] = a.scale
    if a.chunk:
        k, n = (int(x) for x in a.chunk.split('/'))
        q['chunk'], q['chunks'] = str(k), str(n)
    if a.frames:
        f0, f1 = (int(x) for x in a.frames.split(':'))
        q['from'], q['to'] = str(f0), str(f1)
    if a.secs: q['secs'] = f'{a.secs:g}'
    if a.t0: q['t0'] = f'{a.t0:g}'
    if a.size:
        w, h = a.size.lower().split('x')
        q['w'], q['h'] = w, h
    query = urllib.parse.urlencode(q) + ('&' + a.query if a.query else '')

    enc = Encoder(out, a.codec, a.cq, a.fps, null=a.debug_sink == 'null', preset=a.preset, maxrate=a.maxrate)
    import resource
    host_cpu0 = resource.getrusage(resource.RUSAGE_SELF)
    browser_cpu = None
    S = Session(enc)
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', a.port), functools.partial(Handler, directory=root, session=S))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True).start()   # shutdown() waits up to one interval (the default 0.5 s cost 0.2-0.3 s per recording)
    url = f'http://127.0.0.1:{srv.server_address[1]}/{urllib.parse.quote(rel)}?{query}'
    mode = 'fast' if gentle == 0 else f'gentle {gentle:g}'
    say(f'recording {rel} -> {out}  ({mode}, {a.codec}, {"VISIBLE window" if a.visible else "native compositor" if native else "invisible display"})')
    stem = os.path.splitext(os.path.basename(page))[0]
    name = a.name or (os.path.basename(os.path.dirname(page)) if stem == 'index' else stem)
    prog = Progress(a, name, page, out, mode)
    say(f'status: {prog.path}')

    display = browser = watch = dt = None
    browser_kinds = None
    profile, chrome_log = None, os.path.join(a.status_dir, prog.id + '.chrome.log')
    t_start = time.time()
    marks = []                                        # (what just finished, when): where start-up and shutdown time goes (--profile)
    mark = lambda what: marks.append((what, time.time()))

    def stop_browser():
        nonlocal browser, browser_cpu, browser_kinds
        if not browser: return
        if a.profile: browser_kinds = tree_cpu(browser.pid)
        browser.terminate()
        _, ru = reap(browser, 10)
        browser_cpu = ru.ru_utime + ru.ru_stime if ru else None   # includes the renderer/GPU processes it reaped
        if browser_kinds: browser_cpu = sum(browser_kinds.values())  # measured from /proc while they ran: complete
        if watch: watch.stop.set()
        if dt:
            for fd in (dt.rfd, dt.wfd):
                try: os.close(fd)
                except OSError: pass
        shutil.rmtree(profile, ignore_errors=True)
        browser = None

    def diagnose():
        lines = [f'requests to the recorder: {", ".join(S.requests) or "none"}']
        if dt: lines += dt.diagnosis()
        lines += [f'chrome log: {l[:200]}' for l in tail_lines(chrome_log, 5)]
        for l in lines: say('  ' + l)

    try:
        if native:                                     # ffmpeg first: the compositor writes into it directly
            if enc.null:                               # profiling: the compositor's frames go nowhere, so the encoder can't hold anything back
                sink = os.open(os.devnull, os.O_WRONLY)
                display = NativeDisplay(f'frame-recorder-{os.getpid()}', vw, vh, sink, S.compositor_line)
                os.close(sink)
            else:
                enc.start('raw', vw, vh, 'nv12')
                display = NativeDisplay(f'frame-recorder-{os.getpid()}', vw, vh, enc.proc.stdin.fileno(), S.compositor_line)
                enc.proc.stdin.close()                 # the compositor holds the pipe now; ffmpeg sees the end when it exits
            mark('ffmpeg + compositor started')
            S.native = display
        else:
            display = None if a.visible else InvisibleDisplay(f'frame-recorder-{os.getpid()}')
        attempts = 1 + max(0, a.start_retries)
        for attempt in range(1, attempts + 1):            # start-up: the page must begin recording within --start-timeout
            profile = tempfile.mkdtemp(prefix='frame-recorder-profile-')
            browser, rfd, wfd = launch_browser(a.browser, display, profile, a.chrome_flag or [], chrome_log,
                                               window=(vw, vh + STRIP_ROWS) if native else (1920, 1080),
                                               native=f'http://127.0.0.1:{srv.server_address[1]}/__rec/blank' if native else None)
            dt = DevTools(rfd, wfd, None if a.no_cdn_cache else a.cdn_cache, a.page_console)
            watch = GPUWatch(browser.pid, a.gpu_mem_limit, lambda mem: S.fail(f'GPU watchdog: the browser is using {mem} MiB of GPU memory (limit {a.gpu_mem_limit} MiB)'))
            watch.start()
            dt.js_profile = bool(a.js_profile)
            t_attempt, why = time.time(), None
            mark('browser launched')
            try: dt.open(url); mark('browser ready, page opened')
            except Exception as e: why = f'could not open the page ({e})'
            while not why and not S.started.wait(0.25) and not S.done.is_set():
                if browser.poll() is not None: why = 'the browser exited'
                elif time.time() - t_attempt > a.start_timeout: why = f'the page did not start recording within {a.start_timeout:g} s'
                prog.tick(S, watch)
            if S.started.is_set() or (S.done.is_set() and not why): break
            why = why or S.error or 'the page failed before recording'
            say(f'start-up attempt {attempt}/{attempts} failed: {why}')
            diagnose()
            stop_browser()
            if attempt == attempts or S.error: S.fail(why); break
            say('retrying with a fresh browser…')
            prog.d['attempt'] = attempt + 1
        if S.started.is_set():
            mark('page loaded, recording starts')
            dt.recording_started()
            cdn = dt.cdn
            if cdn['cache'] or cdn['download']: say(f"cdn: {cdn['cache']} file(s) from the local cache, {cdn['download']} downloaded into it")
        end_sent = False
        while S.started.is_set() and not S.done.wait(0.25):  # recording
            now = time.time()
            if native and display.proc.poll() is not None and not S.done.is_set():
                S.fail('the native compositor exited: ' + ' | '.join(display.lines[-3:])); break
            if native and S.page_done.is_set() and now - S.last_frame > 1 and not end_sent:
                say('the page has finished but frames are missing; finishing the video with what arrived')
                display.send('end'); end_sent = now
            if native and end_sent and now - max(S.last_frame, end_sent) > 15:
                S.fail('the native compositor did not finish the video'); break
            if browser.poll() is not None: S.fail('the browser exited'); break
            if a.timeout and now - t_start > a.timeout: S.fail(f'timed out after {a.timeout:g} s'); break
            if now - S.last_frame > a.stall: S.fail(f'no new frame for {a.stall:g} s'); break
            prog.tick(S, watch)
        if S.error and browser: diagnose()
    except KeyboardInterrupt:
        S.fail('interrupted')
    except Exception as e:
        S.fail(str(e))
    finally:
        prog.tick(S, watch)
        mark('recording (first to last frame)')
        prog.finish('finishing')
        if native and S.done.is_set() and not S.page_done.is_set():
            S.page_done.wait(3)                      # the page's own statistics follow the last frame closely
        mark("page's statistics")
        if a.js_profile and dt and browser and browser.poll() is None:
            try: dt.save_js_profile(a.js_profile)
            except Exception as e: say('js profile failed:', e)
        stop_browser(); mark('browser stopped')
        if display: display.stop(); mark('display stopped')
        srv.shutdown(); srv.server_close(); mark('server stopped')
        written = S.sink.close() if S.sink else S.native_result.get('written', 0)
        rc = enc.close(); mark('encoder finished the file')

    wall = time.time() - t_start
    complete = S.total is None or written == S.total or a.debug_nosend
    missing = S.native_result.get('missing', [])
    ok = not S.error and rc == 0 and (written > 0 or a.debug_nosend) and complete
    if a.profile:
        say('profile, timeline (s): ' + ' · '.join(f'{what} {t - t0:.2f}' for (what, t), t0 in zip(marks, [t_start] + [t for _, t in marks])))
        n = max(1, (S.stats or {}).get('frames') or written)
        hc = resource.getrusage(resource.RUSAGE_SELF)
        host_cpu = (hc.ru_utime - host_cpu0.ru_utime) + (hc.ru_stime - host_cpu0.ru_stime)
        per = lambda s: f'{1000 * s / n:6.2f}' if s is not None else '   n/a'
        say(f'profile, wall per frame: {1000 * wall / n:.2f} ms over {n} frames (incl. ~{fmt_dur(wall - (S.stats or {}).get("wallMs", 0) / 1000)} start-up)')
        say(f'profile, host per frame (ms): body read {per(S.t_read)} · wait for reorder slot {per(S.t_put)} · blocked writing to ffmpeg {per(S.sink.t_write if S.sink else 0)}')
        say(f'profile, CPU per frame (ms): browser {per(browser_cpu)} · host {per(host_cpu)} · ffmpeg {per(enc.cpu_s)}')
        if browser_kinds: say('profile, browser CPU per frame by process (ms, incl. start-up): ' + ' · '.join(f'{k} {per(v).strip()}' for k, v in sorted(browser_kinds.items(), key=lambda kv: -kv[1])))
        if native and S.native_result.get('stats'): say('profile, compositor:', S.native_result['stats'])
    size = os.path.getsize(out) / 1e6 if os.path.exists(out) else 0
    say(f'{"done" if ok else "INCOMPLETE"}: {written}/{S.total if S.total is not None else "?"} frames in {wall:.1f} s '
        f'({written / max(wall, 1e-6):.1f} fps overall) -> {out} ({size:.1f} MB)')
    if S.stats:
        m = S.stats.get('ms', {})
        say('page, per frame (ms): ' + ', '.join(f'{k} {v:.2f}' for k, v in m.items()) +
            f" | re-renders {S.stats.get('rerenders', 0)}, unstable {S.stats.get('unstable', 0)}"
            f" | {S.stats['frames'] / max(1e-6, S.stats.get('wallMs', 0) / 1000):.1f} fps in the page"
            + (f" | fetch round trip {S.stats['fetchMs']:.2f} ms, max in flight {S.stats.get('maxInFlight')}" if 'fetchMs' in S.stats else ''))
    if watch and watch.utils:
        say(f'gpu: peak browser memory {watch.peak} MiB, mean utilisation {sum(watch.utils) / len(watch.utils):.0f}%')
    flick, chk = None, None
    if missing:
        say(f'native: {len(missing)} frame(s) never reached the compositor ({", ".join(map(str, missing[:10]))}{"…" if len(missing) > 10 else ""}); '
            'they hold copies of their predecessor' + ('' if a.chunk or a.frames else ' and are re-recorded now'))
        if a.chunk or a.frames: ok = False             # a helper recording: the parent decides
    if ok and (a.check != 'none' or missing) and not a.chunk and not a.frames:
        prescan = S.native_result.get('scan') if a.check == 'after' else None   # native: scanned while recording
        chk = check_and_repair(a, page, out, force=missing, scan_too=a.check != 'none', prescan=prescan); flick = chk['remaining']; ok = chk['ok']
    elif ok and a.scan:
        flick = scan([out])
    if not ok and rc not in (0, None):
        say(f'ffmpeg exited with {rc}')
    result = {'frames': written, 'total': S.total, 'wall_s': round(wall, 1), 'fps': round(written / max(wall, 1e-6), 2), 'mb': round(size, 1),
              'gpu_peak_mib': watch.peak if watch else None, 'gpu_mean_util': round(sum(watch.utils) / len(watch.utils), 1) if watch and watch.utils else None,
              'page_ms': (S.stats or {}).get('ms'), 'rerenders': (S.stats or {}).get('rerenders'), 'flickers': flick, 'check': chk,
              'backend': a.backend, 'missing': len(missing)}
    prog.d['frames'] = written
    prog.finish('done' if ok else 'failed', error=None if ok else (S.error or f'incomplete: {written}/{S.total} frames'), result=result,
                percent=round(100 * written / S.total, 2) if S.total else prog.d['percent'])
    if ok:
        try: os.remove(chrome_log)                    # keep Chrome's log only when something went wrong
        except OSError: pass
    elif os.path.exists(chrome_log):
        say(f'chrome log kept: {chrome_log}')
    return 0 if ok else 1


class GPUTotal(threading.Thread):
    """Whole-GPU load and memory every second; calls on_full when free memory drops below the margin."""

    def __init__(self, margin_mib, on_full):
        super().__init__(daemon=True)
        self.margin, self.on_full, self.stop = margin_mib, on_full, threading.Event()
        self.ok, self.util, self.mem, self.peak, self.utils = shutil.which('nvidia-smi') is not None, 0, 0, 0, []

    def run(self):
        while self.ok and not self.stop.is_set():
            try:
                u, used, total = (int(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                                                                  capture_output=True, text=True).stdout.split(','))
                self.util, self.mem, self.peak = u, used, max(self.peak, used); self.utils.append(u)
                if total - used < self.margin: self.on_full(used, total); return
            except Exception as e:
                say('gpu sampler error:', e)
            self.stop.wait(1)


def child_args(a, page, out, name, extra):
    """The command line for a helper recording (a parallel slice or a repair): the same recording options, plus `extra`
    (--chunk or --frames), a quiet console, its own name and no check of its own (the joined video is checked once)."""
    args = [sys.executable, os.path.abspath(__file__), 'record', page, '-o', out, '--name', name, '--milestone', '0', '--progress-every', '0', '--check', 'none']
    for opt, val in (('--root', a.root), ('--fps', a.fps), ('--secs', a.secs), ('--t0', a.t0), ('--size', a.size), ('--verify', a.verify), ('--codec', a.codec),
                     ('--cq', a.cq), ('--preset', a.preset), ('--maxrate', a.maxrate), ('--query', a.query), ('--gpu-mem-limit', a.gpu_mem_limit), ('--timeout', a.timeout), ('--stall', a.stall),
                     ('--browser', a.browser), ('--scale', a.scale), ('--tolerance', a.tolerance), ('--tolerance-pixels', a.tolerance_pixels),
                     ('--start-timeout', a.start_timeout), ('--start-retries', a.start_retries), ('--cdn-cache', a.cdn_cache), ('--status-dir', a.status_dir)):
        if val is not None and val != '': args += [opt, f'{val:g}' if isinstance(val, float) else str(val)]
    args += ['--fast'] if a.fast else ['--gentle', f'{a.gentle:g}']
    args += ['--backend', 'page' if '--verify' in extra else a.backend]   # repairs render twice, which only the page backend does
    for flag in ('page_console', 'no_cdn_cache', 'visible'):
        if getattr(a, flag): args.append('--' + flag.replace('_', '-'))
    for f in a.chrome_flag or []: args += ['--chrome-flag', f]
    return args + extra


def cmd_parallel(a):
    """Record with N browsers at once. Each records one slice of the timeline (stateful scenes replay their updates up
    to the slice start, so slices are identical to one continuous run); the slices are then joined without re-encoding."""
    page = os.path.abspath(a.page)
    if not os.path.isfile(page): sys.exit(f'no such page: {page}')
    out = os.path.abspath(a.output or os.path.splitext(os.path.basename(page))[0] + '.mp4')
    n = a.parallel
    stem = os.path.splitext(os.path.basename(page))[0]
    name = a.name or (os.path.basename(os.path.dirname(page)) if stem == 'index' else stem)
    tmp = tempfile.mkdtemp(prefix='frame-recorder-parallel-')
    mode = 'fast' if a.fast else f'gentle {a.gentle:g}'
    say(f'recording {os.path.basename(page)} -> {out} with {n} browsers in parallel ({mode}, {a.codec})')
    prog = Progress(a, f'{name}×{n}', page, out, f'{mode}, {n} browsers')
    say(f'status: {prog.path}')

    class Agg:                                        # what Progress needs: frames done and total, summed over slices
        frames, total = 0, None
    agg, failed, children, logs, status = Agg(), [], [], [], [None] * n

    def stop_all(why):
        if not failed: failed.append(why); say('FAILED:', why)
        for c in children:
            if c.poll() is None: c.terminate()
    gpu = GPUTotal(a.gpu_free_min, lambda used, total: stop_all(f'GPU memory nearly full ({used}/{total} MiB in use); fewer browsers needed'))
    gpu.start()
    t0 = time.time()
    try:
        for k in range(n):
            logs.append(open(os.path.join(tmp, f'slice{k}.log'), 'w+'))
            children.append(subprocess.Popen(child_args(a, page, os.path.join(tmp, f'slice{k:02d}.mp4'), f'{name}#{k + 1}', ['--chunk', f'{k}/{n}']),
                                             stdout=logs[k], stderr=subprocess.STDOUT, start_new_session=True))
            time.sleep(a.stagger)
        while any(c.poll() is None for c in children):
            for k, lg in enumerate(logs):              # each slice prints its status file path first thing
                if status[k] is None:
                    m = re.search(r'status: (\S+\.json)', open(lg.name).read())   # own handle: never move the child's write position
                    if m: status[k] = m.group(1)
            done, totals = 0, []
            for path in status:
                try: d = json.load(open(path)) if path else {}
                except (OSError, ValueError): d = {}
                done += d.get('frames') or 0
                if d.get('total'): totals.append(d['total'])
            agg.frames, agg.total = done, sum(totals) if len(totals) == n else None
            for k, c in enumerate(children):
                if c.poll() not in (None, 0): stop_all(f'slice {k + 1} failed (log: {logs[k].name})')
            prog.tick(agg, gpu)
            time.sleep(0.5)
    except KeyboardInterrupt:
        stop_all('interrupted')
    finally:
        for c in children:
            try: c.wait(30)
            except subprocess.TimeoutExpired: os.killpg(c.pid, signal.SIGKILL)
        gpu.stop.set()
    rec_wall = time.time() - t0

    ok = not failed and all(c.returncode == 0 for c in children)
    for k, lg in enumerate(logs):
        text = open(lg.name).read()
        if not ok or a.page_console:
            for line in text.splitlines():
                if any(w in line for w in ('FAILED', 'attempt', 'console', 'INCOMPLETE', 'diagnos', 'requests', 'chrome log')): say(f'  slice {k + 1}: {line[6:]}')
    frames = 0
    if ok:                                            # join: every slice starts on a keyframe, so this is a plain stream copy
        lst = os.path.join(tmp, 'slices.txt')
        with open(lst, 'w') as f:
            for k in range(n): f.write(f"file '{os.path.join(tmp, f'slice{k:02d}.mp4')}'\n")
        j0 = time.time()
        r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-movflags', '+faststart', out], capture_output=True, text=True)
        if r.returncode: ok = False; say('FAILED: joining the slices:', r.stderr.strip()[:300])
        else:
            frames = int(subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', out],
                                        capture_output=True, text=True).stdout.strip() or 0)
            if agg.total and frames != agg.total: ok = False; say(f'FAILED: joined video has {frames} frames, slices recorded {agg.total}')
            say(f'joined {n} slices in {time.time() - j0:.1f} s')
    wall = time.time() - t0
    size = os.path.getsize(out) / 1e6 if ok and os.path.exists(out) else 0
    say(f'{"done" if ok else "INCOMPLETE"}: {frames}/{agg.total or "?"} frames in {wall:.1f} s ({frames / max(wall, 1e-6):.1f} fps overall, '
        f'{n} browsers; recording {rec_wall:.1f} s) -> {out} ({size:.1f} MB)')
    per = []
    for k, path in enumerate(status):
        try: d = json.load(open(path)); per.append(f"#{k + 1} {d.get('elapsed_s', 0):.0f}s")
        except (OSError, ValueError, TypeError): per.append(f'#{k + 1} ?')
    say('slices: ' + ', '.join(per))
    if gpu.utils: say(f'gpu (whole card): peak memory {gpu.peak} MiB, mean utilisation {sum(gpu.utils) / len(gpu.utils):.0f}%')
    flick, chk = None, None
    if ok and a.check != 'none':
        chk = check_and_repair(a, page, out); flick = chk['remaining']; ok = chk['ok']
    elif ok and a.scan:
        flick = scan([out])
    prog.d['frames'] = frames
    prog.finish('done' if ok else 'failed', error=None if ok else (failed[0] if failed else 'a slice failed'),
                result={'frames': frames, 'wall_s': round(wall, 1), 'fps': round(frames / max(wall, 1e-6), 2), 'browsers': n, 'mb': round(size, 1),
                        'gpu_peak_mib': gpu.peak, 'flickers': flick, 'check': chk}, percent=100.0 if ok else prog.d['percent'])
    if ok: shutil.rmtree(tmp, ignore_errors=True)
    else: say(f'slice files and logs kept in {tmp}')
    return 0 if ok else 1


def cmd_status(a):
    """Every recording's status file, newest first: running ones always, plus the most recent finished ones."""
    def load():
        runs = []
        for f in os.listdir(a.status_dir) if os.path.isdir(a.status_dir) else []:
            if not f.endswith('.json'): continue
            try: d = json.load(open(os.path.join(a.status_dir, f)))
            except (OSError, ValueError): continue
            if d.get('state') in RUNNING:
                try: os.kill(d['pid'], 0)
                except ProcessLookupError: d['state'] = 'died'
                except PermissionError: pass
            runs.append(d)
        runs.sort(key=lambda d: d.get('started_at', 0), reverse=True)
        live = [d for d in runs if d['state'] in RUNNING]
        return live + [d for d in runs if d['state'] not in RUNNING][:a.recent], len(runs)

    def table(runs, n_all):
        lines = [f"{'RECORDING':<26} {'STATE':<10} {'PROGRESS':<28} {'FRAMES':>11} {'FPS':>6} {'ETA/TOOK':>8}  GPU"]
        for d in runs:
            tot, fr = d.get('total'), d.get('frames', 0)
            when = time.strftime('%H:%M', time.localtime(d.get('started_at', 0)))
            took = fmt_dur(d.get('eta_s')) if d['state'] in RUNNING else fmt_dur(d.get('elapsed_s'))
            fps = d.get('fps') if d['state'] in RUNNING else (d.get('result') or {}).get('fps', 0)
            gpu = f"{d.get('gpu_util')}% {d.get('gpu_mem_mib')} MiB" if d['state'] in RUNNING and d.get('gpu_util') is not None else ''
            lines.append(f"{(d['name'] + ' · ' + when)[:26]:<26} {d['state']:<10} {bar(fr / tot if tot else 0)} {d.get('percent', 0):5.1f}% "
                         f"{f'{fr}/{tot or chr(63)}':>11} {fps or 0:6.1f} {took:>8}  {gpu}")
            if d.get('error'): lines.append(f"{'':<26} └ {d['error'][:110]}")
        if not runs: lines.append('(no recordings yet)')
        lines.append(f'{n_all} status files in {a.status_dir}')
        return '\n'.join(lines)

    if a.clean:
        n = 0
        for f in os.listdir(a.status_dir) if os.path.isdir(a.status_dir) else []:
            p = os.path.join(a.status_dir, f)
            try: d = json.load(open(p))
            except (OSError, ValueError): os.remove(p); n += 1; continue
            alive = d.get('state') in RUNNING
            if alive:
                try: os.kill(d['pid'], 0)
                except ProcessLookupError: alive = False
            if not alive: os.remove(p); n += 1
        say(f'removed {n} finished status files')
        return 0
    if a.json:
        print(json.dumps(load()[0], indent=1))
        return 0
    if not a.watch:
        print(table(*load()))
        return 0
    try:
        while True:
            print('\x1b[H\x1b[2J' + time.strftime('%H:%M:%S') + '  (Ctrl-C to stop)\n' + table(*load()), flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        return 0


def scan_frames(f):
    """One-frame flickers: frames that differ from both neighbours while the neighbours agree with each other (the mark
    of a dropped draw call: something vanishes for exactly one frame). Returns (frames in the video, flagged indices)."""
    import numpy as np
    W, H = 160, 90
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', f, '-vf', f'scale={W}:{H}', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
    d = lambda a, b: float(np.abs(a - b).mean())
    return len(v), [i for i in range(1, len(v) - 1) if min(d(v[i - 1], v[i]), d(v[i], v[i + 1])) > 3 * d(v[i - 1], v[i + 1]) + 1.5]


def scan(videos):
    worst = 0
    for f in videos:
        n, bad = scan_frames(f)
        say(f'scan {os.path.basename(f)}: {n} frames, {len(bad)} one-frame flickers', [round(i / 60, 2) for i in bad[:12]] if bad else '')
        worst = max(worst, len(bad))
    return worst


def count_frames(f):
    out = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', f],
                         capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def keyframes(f):
    flags = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'packet=flags', '-of', 'csv=p=0', f], capture_output=True, text=True).stdout.split()
    return [i for i, fl in enumerate(flags) if fl.startswith('K')], len(flags)


def cut(src, s, e, fps, dst):
    """Frames [s, e) of src by stream copy; s must be a keyframe (every second, and at every slice start)."""
    pre = ['-ss', f'{(s + 0.5) / fps:.6f}'] if s > 0 else []
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *pre, '-i', src, '-map', '0:v', '-frames:v', str(e - s), '-c', 'copy', dst], check=True)
    if count_frames(dst) != e - s: raise RuntimeError(f'cutting frames {s}-{e - 1} gave {count_frames(dst)} frames')
    return dst


def join(pieces, dst, tmp):
    lst = os.path.join(tmp, 'pieces.txt')
    with open(lst, 'w') as f:
        for p in pieces: f.write(f"file '{p}'\n")
    r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-movflags', '+faststart', dst], capture_output=True, text=True)
    if r.returncode: raise RuntimeError('joining: ' + r.stderr.strip()[:300])


def check_and_repair(a, page, out, force=(), scan_too=True, prescan=None):
    """'Check afterwards': scan the video for one-frame flickers. For each, re-record only the keyframe-aligned
    stretch around it (about a second, with the render-twice check on), splice it in with stream copies, scan again.
    force: frames to re-record regardless (the native backend's missing frames).
    prescan: (frames, flagged) from the native compositor, which scans the frames as it writes them; the finished file
    is then only counted, not decoded. Without it (page backend, parallel, --check file) the file itself is scanned."""
    t0 = time.time()
    where = ''
    if prescan and scan_too:
        in_file = count_frames(out)
        if in_file == prescan[0]: (n, bad), where = prescan, ' while recording'
        else: say(f'check: the file holds {in_file} frames but {prescan[0]} were scanned while recording; scanning the file instead')
    if not where: n, bad = scan_frames(out) if scan_too else (count_frames(out), [])
    bad = sorted(set(bad) | set(force))
    if not bad:
        say(f'check: {n} frames scanned{where}, 0 one-frame flickers ({time.time() - t0:.1f} s)')
        return {'ok': True, 'flagged': 0, 'repaired': 0, 'remaining': 0}
    say(f"check: {len(bad)} frame(s) to redo: {', '.join(f'{i} ({i / a.fps:.2f} s)' for i in bad[:8])}; re-recording the stretch around each")
    keys, total = keyframes(out)
    keys = sorted(set(keys + [total]))
    spans = sorted({(max(k for k in keys if k <= f), min(k for k in keys if k > f)) for f in bad})
    tmp = tempfile.mkdtemp(prefix='frame-recorder-repair-')
    try:
        pieces, cur = [], 0
        for i, (s, e) in enumerate(spans):
            if cur < s: pieces.append(cut(out, cur, s, a.fps, os.path.join(tmp, f'keep{i}.mp4')))
            seg = os.path.join(tmp, f'fix{i}.mp4')
            r = subprocess.run(child_args(a, page, seg, f'repair {s}-{e - 1}', ['--frames', f'{s}:{e}', '--verify', 'every']), capture_output=True, text=True)
            if r.returncode:
                say(f'check: re-recording frames {s}-{e - 1} failed:', ' | '.join(l for l in r.stdout.splitlines() if 'FAILED' in l or 'INCOMPLETE' in l)[:300])
                return {'ok': False, 'flagged': len(bad), 'repaired': 0, 'remaining': len(bad)}
            pieces.append(seg); cur = e
        if cur < total: pieces.append(cut(out, cur, total, a.fps, os.path.join(tmp, 'keep_end.mp4')))
        fixed = os.path.join(tmp, 'fixed.mp4')
        join(pieces, fixed, tmp)
        if count_frames(fixed) != total: raise RuntimeError(f'repaired video has {count_frames(fixed)} frames, expected {total}')
        shutil.move(fixed, out)
    except Exception as e:
        say('check: repair failed:', e)
        return {'ok': False, 'flagged': len(bad), 'repaired': 0, 'remaining': len(bad)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _, after = scan_frames(out) if scan_too else (0, [])
    again = sorted(set(after) & set(bad))
    say(f'check: re-recorded {len(spans)} stretch(es), {sum(e - s for s, e in spans)} frames, in {time.time() - t0:.1f} s; '
        + (f'{len(again)} frame(s) flagged again after re-rendering: part of the animation itself, not glitches' if again else 'scan is clean now')
        + (f'; {len(set(after) - set(bad))} new flag(s)' if set(after) - set(bad) else ''))
    return {'ok': True, 'flagged': len(bad), 'repaired': len(spans), 'remaining': len(after), 'confirmed': again}


def cmd_scan(a):
    return 1 if scan(a.videos) else 0


def cmd_selftest(a):
    """Record selftest/index.html (a 4K test pattern carrying its frame number) and check the video frame by frame."""
    import numpy as np
    tmp = tempfile.mkdtemp(prefix='frame-recorder-selftest-')
    out = os.path.join(tmp, 'selftest.mp4')
    secs, fps = a.secs, 60
    args = ['record', os.path.join(HERE, 'selftest', 'index.html'), '-o', out, '--secs', f'{secs:g}', '--verify', a.verify]
    args += ['--fast'] if a.fast else ['--gentle', f'{a.gentle:g}']
    qs = (['api=ud'] if a.api == 'ud' else []) + ([f'glitch={a.glitch}'] if a.glitch is not None else [])
    if qs: args += ['--query', '&'.join(qs)]
    if a.parallel > 1: args += ['--parallel', str(a.parallel)]
    args += ['--backend', a.backend]
    rc = cmd_record(build_parser().parse_args(args))
    if rc: say(f'selftest FAILED: recording did not complete (kept {tmp})'); return 1
    w, h = 960, 540
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', out, '-vf', f'scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
    # the 12 code blocks sit at x = 160 + 280 b .. +240, y = 160..400 in the 4K source, i.e. centre (70 + 70 b, 70) at 960x540
    codes = [sum(int(f[70, 70 + 70 * b] > 128) << (11 - b) for b in range(12)) for f in v]
    expected = list(range(round(secs * fps)))
    checker = float(v[:, 405:495, 45:235].mean())        # a 1-px checkerboard at 4K must average to mid-grey
    problems = []
    if codes != expected:
        first = next((i for i, (c, e) in enumerate(zip(codes, expected)) if c != e), min(len(codes), len(expected)))
        problems.append(f'frame order: {len(codes)} frames decoded, first mismatch at {first} (got {codes[first:first + 5]})')
    if a.glitch is not None and 0 < a.glitch < len(v) - 1:   # the blanked frame must have been repaired: it looks like its neighbours
        g, nb = float(v[a.glitch, 160:390].mean()), float(v[a.glitch - 1, 160:390].mean())
        if g < 25 or abs(g - nb) > 15: problems.append(f'glitch: frame {a.glitch} still looks blanked (brightness {g:.0f} vs {nb:.0f} next to it)')
        else: say(f'selftest: frame {a.glitch} was blanked in the recording and is repaired (brightness {g:.0f}, neighbour {nb:.0f})')
    if not 110 <= checker <= 145:
        problems.append(f'downscale: the checkerboard averages {checker:.1f}, expected about 127 (box filter)')
    if problems:
        say('selftest FAILED:', *problems, f'(video kept at {out})')
        return 1
    say(f'selftest passed: {len(codes)} frames, every frame present exactly once and in order; checkerboard {checker:.1f} (box-filtered)')
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog='recorder.py', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('record', help='record a page to a video')
    r.add_argument('page', help='the HTML page (its folder is served unless --root says otherwise)')
    r.add_argument('-o', '--output', help='output video (default: PAGE name .mp4 in the current folder)')
    r.add_argument('--root', help='folder to serve (default: the page\'s folder)')
    r.add_argument('--fps', type=float, default=60)
    r.add_argument('--secs', type=float, help='duration (default: the page decides)')
    r.add_argument('--t0', type=float, default=0, help='start time in seconds')
    r.add_argument('--size', help='output size, e.g. 1920x1080 (default: the page decides, normally 1920x1080)')
    speed = r.add_mutually_exclusive_group()
    speed.add_argument('--gentle', type=float, default=1.0, help='idle k x each frame\'s work time so the desktop stays smooth (default 1 = about half load)')
    speed.add_argument('--fast', action='store_true', help='full speed, frames overlapped (use when you are away from the PC)')
    r.add_argument('--verify', default='off', help="render every frame twice and compare while recording: 'off' (default), 'every', or N for every Nth frame")
    r.add_argument('--backend', choices=['auto', 'native', 'page'], default='auto',
                   help="'native': Chrome shows each frame to frame-recorder's own compositor, which converts it on the GPU and "
                        "feeds ffmpeg directly (compositor/); 'page' (DEPRECATED, the old and slower method): rec.js copies each frame out of the page (kept for "
                        "--visible, --verify and --debug-sink null); 'auto' (default): native unless one of those is given")
    r.add_argument('--check', choices=['after', 'file', 'none'], default='after',
                   help="'after' (default): look for one-frame flickers and re-record just the second around any; the native backend scans the "
                        "frames while it records, otherwise the finished file is scanned. 'file': always scan the finished file")
    r.add_argument('--codec', choices=sorted(Encoder.CODECS), default='av1', help='default av1')
    r.add_argument('--cq', type=int, default=19, help='NVENC constant quality (lower = better, bigger)')
    r.add_argument('--maxrate', type=float, default=0, metavar='MBIT', help='bitrate ceiling in Mbit/s. Default 0: no ceiling, the quality is set by --cq alone (tools/shrink.py finds the smallest ceiling that still looks the same)')
    r.add_argument('--preset', choices=[f'p{i}' for i in range(1, 8)], default='p4', help='NVENC preset, p1 (fastest) to p7 (slowest). Default p4: about 1.7x the encoding speed of p7 at the same file size, for 0.03-0.10 dB PSNR')
    r.add_argument('--query', help='extra URL parameters for the page, e.g. "night=1"')
    r.add_argument('--gpu-mem-limit', type=int, default=3000, metavar='MIB', help='kill the browser above this much GPU memory (default 3000)')
    r.add_argument('--timeout', type=float, default=0, help='give up after this many seconds (default: never)')
    r.add_argument('--stall', type=float, default=120, help='give up if no frame arrives for this long (default 120 s)')
    r.add_argument('--port', type=int, default=0, help='HTTP port (default: any free port)')
    r.add_argument('--browser', default='google-chrome-stable')
    r.add_argument('--chrome-flag', action='append', help='extra browser flag (repeatable)')
    r.add_argument('--visible', action='store_true', help='show the browser window on your desktop (debugging only)')
    r.add_argument('--scan', action='store_true', help='scan the finished video for one-frame flickers')
    r.add_argument('--milestone', type=float, default=10, metavar='PCT', help="print a 'MILESTONE n%%' line every PCT percent (default 10, 0 = off)")
    r.add_argument('--progress-every', type=float, default=5, metavar='SECS', help='print a progress line this often (default 5, 0 = off)')
    r.add_argument('--name', help='name shown in status/dashboards (default: the page name)')
    r.add_argument('--status-dir', default=STATUS_DIR, help=f'where live status files go (default {STATUS_DIR})')
    r.add_argument('--scale', choices=['box', 'nearest'], help="downscaling: 'box' averages (default), 'nearest' keeps hard pixels (pixel art)")
    r.add_argument('--tolerance', type=float, help='render-twice check: per-pixel RGB difference still counted as the same (default 24)')
    r.add_argument('--tolerance-pixels', type=int, help='render-twice check: thumbnail pixels allowed beyond the tolerance (default 0)')
    r.add_argument('--start-timeout', type=float, default=60, help='the page must start recording within this many seconds (default 60)')
    r.add_argument('--start-retries', type=int, default=1, help='relaunch the browser this many times if start-up fails (default 1)')
    r.add_argument('--page-console', action='store_true', help="echo all of the page's console output (errors are always shown)")
    r.add_argument('--cdn-cache', default=os.path.join(os.path.dirname(STATUS_DIR), 'cdn'), help='where CDN files (three.js etc.) are cached')
    r.add_argument('--no-cdn-cache', action='store_true', help='let the browser fetch CDN files itself')
    r.add_argument('--parallel', type=int, default=1, metavar='N', help='record with N browsers at once, each a slice of the timeline, then join (default 1)')
    r.add_argument('--stagger', type=float, default=0.3, metavar='SECS', help='with --parallel: delay between browser launches (default 0.3)')
    r.add_argument('--gpu-free-min', type=int, default=700, metavar='MIB', help='with --parallel: stop everything if free GPU memory falls below this (default 700)')
    r.add_argument('--chunk', metavar='K/N', help=argparse.SUPPRESS)   # internal: this process records slice K of N
    r.add_argument('--frames', metavar='A:B', help=argparse.SUPPRESS)  # internal: this process records frames A..B-1 (a repair)
    r.add_argument('--profile', action='store_true', help='print where the time went: host stages and CPU per process, per frame')
    r.add_argument('--js-profile', metavar='FILE', help="profiling: save the page's JavaScript CPU profile (a .cpuprofile) to FILE")
    r.add_argument('--debug-sink', choices=['ffmpeg', 'null'], default='ffmpeg', help='profiling: null = receive frames but do not encode')
    r.add_argument('--debug-nosend', action='store_true', help='profiling: the page reads frames back but does not send them')
    r.set_defaults(func=cmd_record)
    s = sub.add_parser('scan', help='look for one-frame flickers in videos')
    s.add_argument('videos', nargs='+')
    s.set_defaults(func=cmd_scan)
    st = sub.add_parser('status', help='show running and recent recordings with their progress')
    st.add_argument('--watch', '-w', action='store_true', help='refresh every second until Ctrl-C')
    st.add_argument('--json', action='store_true', help='print the status records as JSON')
    st.add_argument('--recent', type=int, default=5, help='how many finished recordings to show (default 5)')
    st.add_argument('--clean', action='store_true', help='delete the status files of finished recordings')
    st.add_argument('--status-dir', default=STATUS_DIR)
    st.set_defaults(func=cmd_status)
    t = sub.add_parser('selftest', help='record a test pattern and verify every frame')
    t.add_argument('--secs', type=float, default=3)
    t.add_argument('--verify', default='off')
    t.add_argument('--api', choices=['render', 'ud'], default='render', help="page API to exercise: render(t), or update(t) + draw() ('ud')")
    t.add_argument('--parallel', type=int, default=1, metavar='N', help='record with N browsers and check the joins too')
    t.add_argument('--glitch', type=int, metavar='F', help='blank most of frame F in the main recording and expect the check to repair it')
    t.add_argument('--backend', choices=['auto', 'native', 'page'], default='auto')
    sp = t.add_mutually_exclusive_group()
    sp.add_argument('--gentle', type=float, default=1.0)
    sp.add_argument('--fast', action='store_true')
    t.set_defaults(func=cmd_selftest)
    return ap


if __name__ == '__main__':
    a = build_parser().parse_args()
    sys.exit(a.func(a))
