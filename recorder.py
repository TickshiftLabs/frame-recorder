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
import argparse, functools, http.server, json, os, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
DEVNULL = subprocess.DEVNULL
COMPOSITOR = os.path.join(HERE, 'compositor', 'target', 'release', 'fr-compositor')
STATUS_DIR = os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'frame-recorder', 'runs')
RUNNING = ('starting', 'recording', 'finishing')
KEEP_RUNS = 200                                       # status files kept: the newest recordings' (and any still running)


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
      - a JSON status file in STATUS_DIR, rewritten about twice a second (read by `recorder.py status`)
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
    """ffmpeg reading NV12 frames (from the compositor) on its stdin and encoding them with NVENC."""
    CODECS = {
        'h264': ['-c:v', 'h264_nvenc', '-profile:v', 'high', '-bf', '0'],
        'hevc': ['-c:v', 'hevc_nvenc', '-profile:v', 'main', '-bf', '0', '-tag:v', 'hvc1'],
        'av1': ['-c:v', 'av1_nvenc'],
    }

    def __init__(self, out, codec='av1', cq=19, fps=60, null=False, preset='p4', maxrate=0):
        self.out, self.codec, self.cq, self.fps, self.proc, self.null = out, codec, cq, fps, None, null
        self.preset, self.maxrate = preset, maxrate
        self.cpu_s = None                             # ffmpeg's CPU time, filled in by close()

    def start(self, w, h):
        fps = f'{self.fps:g}'
        tags = ['-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
        # The frames were already converted on the GPU (BT.709, limited range). The input must say so: untagged, ffmpeg
        # assumes BT.601 and silently re-converts them through RGB (shifting the colours and costing CPU). The file says
        # BT.709 too, so players don't guess the colours.
        inp = ['-f', 'rawvideo', '-pix_fmt', 'nv12', '-s', f'{w}x{h}', '-framerate', fps, *tags, '-i', '-']
        extra = os.environ.get('FRAME_RECORDER_ENCODER_ARGS', '').split()   # testing, e.g. "-split_encode_mode forced"
        # No ceiling (maxrate 0) leaves the quality to --cq alone; a ceiling caps the bitrate and so the file size.
        cap = ['-maxrate', f'{self.maxrate:g}M', '-bufsize', f'{2 * self.maxrate:g}M'] if self.maxrate > 0 else []
        args = ['ffmpeg', '-y', '-loglevel', 'error', *inp, *self.CODECS[self.codec], *extra,
                '-preset', self.preset, '-tune', 'hq', '-rc', 'vbr', '-cq', str(self.cq), '-b:v', '0', *cap,
                '-spatial-aq', '1', '-g', str(round(self.fps)), *tags,
                '-fps_mode', 'cfr', '-r', fps, '-movflags', '+faststart', self.out]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE)
        try:
            import fcntl
            fcntl.fcntl(self.proc.stdin.fileno(), 1031, 1 << 20)   # F_SETPIPE_SZ: a 1 MB pipe means fewer wake-ups per frame
        except Exception:
            pass

    def abort(self):
        """Stop it without finishing the file (nothing was recorded)."""
        if self.proc and self.proc.poll() is None: self.proc.kill(); reap(self.proc, 5)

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


# ───────────────────────────── the page's side of the conversation ─────────────────────────────
class Session:
    def __init__(self, expect):
        self.expect = expect                          # (width, height, fps) the display and encoder were set up for
        self.wants = self.cfg = None                  # what the page asked for instead / what it is recording
        self.total, self.stats, self.error = None, None, None
        self.done = threading.Event()
        self.started = threading.Event()              # the page began recording (rec.js /start)
        self.requests = []                            # recent non-frame requests to our server, for start-up diagnosis
        self.last_frame = time.time()
        self.native = None                            # the compositor, which writes the frames itself
        self.native_written, self.native_result = 0, {}
        self.page_done = threading.Event()

    def reset(self, expect):
        """Start again, set up for `expect`: forget the first page load (its requests stay, for diagnosis)."""
        self.expect, self.wants, self.cfg, self.total, self.stats = expect, None, None, None, None
        self.started.clear(); self.page_done.clear()
        self.native_written, self.native_result, self.last_frame = 0, {}, time.time()

    def note_request(self, method, path, code):
        self.requests.append(f'{method} {path.split("?")[0]} {code}')
        del self.requests[:-12]

    @property
    def frames(self):
        return self.native_written

    def compositor_line(self, line):
        """A line from the compositor (its stdout with its stderr merged in)."""
        kind, v = compositor_says(line)
        if kind == 'PROGRESS':
            self.native_written = v[0]; self.last_frame = time.time()
        elif kind == 'DONE':
            self.native_written = self.native_result['written'] = v; self.done.set()
        elif kind == 'MISSING':
            self.native_result['missing'] = v
        elif kind == 'SCAN':                          # the compositor's flicker scan of the frames it wrote
            self.native_result['scan'] = v
        elif kind == 'STATS':
            self.native_result['stats'] = v
        elif kind in ('FAILED', 'INCOMPLETE'):
            self.fail('compositor: ' + line)
        elif kind in ('IMPORT FAILED', 'UNKNOWN COMMAND') or ' WARN ' in line or ' ERROR ' in line:
            say('compositor:', line[:200])

    def fail(self, msg):
        if not self.error:
            self.error = msg
            say('FAILED:', msg)
        self.done.set()

    def handle(self, path, body):
        """A message from rec.js; returns the reply's body."""
        p = path.partition('?')[0]
        if self.wants: return b''                     # the page being replaced: it has stopped and is about to be closed
        if p == '/__rec/start':
            cfg = json.loads(body)
            if (cfg['width'], cfg['height'], cfg['fps']) != self.expect:
                self.wants = (cfg['width'], cfg['height'], cfg['fps'])
                return b'restart'                     # the recorder starts again at this size and frame rate
            self.cfg, self.total = cfg, cfg['frames']
            self.native.send(f"range {cfg['first']} {cfg['last']}")
            part = f" (frames {cfg['first']}-{cfg['last'] - 1} of {cfg['total']}, warm-up {cfg.get('warmup')})" if cfg['frames'] != cfg['total'] else ''
            say(f"page: {cfg['frames']} frames{part}, {cfg['width']}x{cfg['height']} @ {cfg['fps']:g} fps, from t={cfg['t0']:g}s, "
                f"scale {cfg.get('scale', 'box')}, {cfg.get('api', 'render')}, gentle {cfg['gentle']:g}")
            self.last_frame = time.time(); self.started.set()
        elif p == '/__rec/log':
            say('page:', body.decode(errors='replace'))
        elif p == '/__rec/fail':
            self.fail('page: ' + body.decode(errors='replace'))
        elif p == '/__rec/done':
            self.stats = json.loads(body or b'{}')
            self.page_done.set()                     # the video is done once the compositor has written the last frame
        else:
            raise RuntimeError('unknown endpoint ' + p)
        return b''


def frame_list(text):
    """'3-5,9' -> [3, 4, 5, 9]"""
    return [x for part in text.split(',') for x in (range(int(part.split('-')[0]), int(part.split('-')[1]) + 1) if '-' in part else [int(part)])]


def compositor_says(line):
    """A line fr-compositor prints (compositor/src/protocol.rs; tests/protocol.txt has an example of each) as
    (kind, value), e.g. ('SCAN', (180, [3, 4, 5, 9])). Lines recorder.py doesn't act on (logs, diagnostics) are
    (None, line). A protocol line that doesn't parse raises ValueError."""
    w = line.split()
    try:
        if not w: return None, line
        if w[0] == 'READY': return 'READY', w[1]
        if w[0] in ('RANGE', 'PROGRESS'): return w[0], (int(w[1]), int(w[2]))
        if line.startswith('IMPORT FAILED '): return 'IMPORT FAILED', line[14:]
        if line.startswith('UNKNOWN COMMAND '): return 'UNKNOWN COMMAND', line[16:]
        if w[0] == 'STATS': return 'STATS', line[6:]
        if w[0] == 'SCAN': return 'SCAN', (int(w[1]), [] if w[2] == '-' else frame_list(w[2]))
        if w[0] == 'MISSING': return 'MISSING', frame_list(w[1])
        if w[0] == 'DONE': return 'DONE', int(w[1])
        if w[0] == 'INCOMPLETE': return 'INCOMPLETE', (w[1].rstrip(':'), int(w[2]))
        if w[0] == 'FAILED': return 'FAILED', line[7:]
    except (IndexError, ValueError):
        raise ValueError(f'not a valid {w[0]} line: {line!r}')
    return None, line


class Handler(http.server.SimpleHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def __init__(self, *a, session=None, **k):
        self.session = session
        super().__init__(*a, **k)

    def log_message(self, *a):
        pass

    def log_request(self, code='-', size='-'):
        self.session.note_request(self.command, self.path, code)

    def do_GET(self):
        if self.path.split('?')[0] == '/__rec/blank':  # the browser's first page: an app window at our own address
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
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        status, reply = 200, b''
        try:
            reply = self.session.handle(self.path, body)
        except Exception as e:
            self.session.fail(str(e))
            status = 500
        self.send_response(status)
        self.send_header('Content-Length', str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


# ───────────────────────────── browser, display, watchdog ─────────────────────────────
CDN_PATTERNS = ['https://cdn.jsdelivr.net/*', 'https://unpkg.com/*', 'https://cdnjs.cloudflare.com/*', 'https://esm.sh/*', 'https://cdn.skypack.dev/*']


def nvidia_node():
    """The NVIDIA GPU's render node (/dev/dri/renderD*), or None."""
    for d in sorted(os.listdir('/sys/class/drm')) if os.path.isdir('/sys/class/drm') else []:
        if d.startswith('renderD') and os.path.basename(os.path.realpath(f'/sys/class/drm/{d}/device/driver')) == 'nvidia':
            return '/dev/dri/' + d
    return None


class NativeDisplay:
    """frame-recorder's own headless compositor (compositor/): Chrome shows its frames to it as GPU buffers,
    and it converts them to NV12 on the GPU and writes them straight into ffmpeg, in frame order. Nothing is on screen."""

    def __init__(self, name, w, h, video_fd, on_line, node=None):
        if not os.access(COMPOSITOR, os.X_OK):
            raise RuntimeError(f'{COMPOSITOR} is missing: run "cargo build --release" in {os.path.dirname(os.path.dirname(os.path.dirname(COMPOSITOR)))}')
        self.name, self.lines, self.ready, self.muted = name, [], threading.Event(), False
        extra = os.environ.get('FRAME_RECORDER_COMPOSITOR_ARGS', '').split()   # testing, e.g. "--debug-drop 100"
        node = ['--node', node] if node else []
        self.proc = subprocess.Popen([COMPOSITOR, '--socket', name, '--video', f'{w}x{h}', '--video-fd', str(video_fd), '--control', *node, *extra],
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
            try:
                if compositor_says(line)[0] == 'READY': self.ready.set()
            except ValueError: pass
            if self.muted: continue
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


def launch_browser(browser, display, profile, extra, log_path, app):
    """Chrome on frame-recorder's compositor, with a DevTools pipe; returns (process, read fd, write fd).
    app: the URL of a blank page to open as an app window. The window itself is recorded, so nothing may add browser UI
    to it: no tab strip or toolbar, and no --no-sandbox (it adds a warning bar). about:blank as an app opens a normal
    browser window instead, hence a page of our own, at the same address as the page to record. The window's size is
    the compositor's: it configures the window as the picture plus the frame-number strip."""
    env = dict(os.environ, __NV_PRIME_RENDER_OFFLOAD='1', __GLX_VENDOR_LIBRARY_NAME='nvidia')
    flags = ['--no-first-run', '--no-default-browser-check', '--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl-egl',
             '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding', '--disable-background-timer-throttling',
             '--disable-extensions', '--disable-component-update', '--disable-sync', '--hide-scrollbars', '--force-device-scale-factor=1',
             '--user-data-dir=' + profile, '--remote-debugging-pipe', '--enable-logging=stderr', '--v=0',
             '--disable-background-networking',           # no push-messaging sign-ins, update checks etc. from the recording browser
             '--enable-features=NetworkServiceInProcess2,WebGPU',  # WebGPU so pages that use it get the real thing (WebGL pages record
             '--ozone-platform=wayland']                           # byte-identically with it on). Never add 'Vulkan' here: see check_chrome_flags
    env['WAYLAND_DISPLAY'] = display.name
    env.pop('DISPLAY', None)
    import fcntl
    def high(fd):                                     # park pipe ends at fd >= 10, so moving them onto 3 and 4 can't clobber one another
        h = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 10); os.close(fd); return h
    to_chrome_r, to_chrome_w = map(high, os.pipe())
    from_chrome_r, from_chrome_w = map(high, os.pipe())
    # Chrome wants the pipe on fds 3 and 4; let a tiny shell move them there and exec Chrome (same pid, no preexec_fn)
    sh = f'exec 3<&{to_chrome_r} 4>&{from_chrome_w} {to_chrome_r}<&- {from_chrome_w}>&-; exec "$0" "$@"'
    log = open(log_path, 'w')
    proc = subprocess.Popen(['sh', '-c', sh, browser, *flags, *extra, f'--app={app}'], env=env, stdout=DEVNULL, stderr=log,
                            pass_fds=(to_chrome_r, from_chrome_w))
    log.close()
    os.close(to_chrome_r); os.close(from_chrome_w)
    return proc, from_chrome_r, to_chrome_w


CHROME_LOG_NOISE = ("is not compatible with Vulkan",     # harmless with our Wayland + GL set-up
                    "google_apis/gcm",                    # Chrome's push-messaging sign-in chatter, unrelated to the page
                    "Frame latency is negative")          # our display reports frames shown within ~1 ms; pacing is unaffected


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


def check_chrome_flags(a):
    """Warn about browser flags that are known to break recording."""
    for f in getattr(a, 'chrome_flag', None) or []:
        if f.startswith('--enable-features=') and 'vulkan' in f.lower().split('=', 1)[1].split(','):
            say("WARNING: 'Vulkan' in --enable-features makes Chrome on Wayland stop sending GPU buffers, so the recorder gets "
                "0 frames. It is not needed for WebGPU, which the recorder already switches on.")
        if f == '--enable-unsafe-webgpu':
            say("WARNING: --enable-unsafe-webgpu adds a warning bar that makes the window too short to record. It is not needed for WebGPU.")


def page_query(a):
    """What the command line asks of the page: the query for its URL, in which only the options given count (the
    page's own apply to the rest), and the (width, height, fps) to start ffmpeg and the compositor with. They start
    before the page says what it records, so they are set up for the command line's values, else for rec.js's defaults;
    a page that asks for another size or frame rate gets everything started again with its own."""
    gentle = 0.0 if a.fast else a.gentle             # None: the page's (rec.js: default 1)
    q = {'record': '1'}
    if gentle is not None: q['gentle'] = f'{gentle:g}'
    if a.fps: q['fps'] = f'{a.fps:g}'
    if a.scale: q['scale'] = a.scale
    if a.frames:
        f0, f1 = (int(x) for x in a.frames.split(':'))
        q['from'], q['to'] = str(f0), str(f1)
    if a.secs: q['secs'] = f'{a.secs:g}'
    if a.t0 is not None: q['t0'] = f'{a.t0:g}'
    vw, vh = 1920, 1080
    if a.size:
        vw, vh = (int(x) for x in a.size.lower().split('x'))
        q['w'], q['h'] = str(vw), str(vh)
    return q, (vw, vh, a.fps or 60)


class Recording:
    """One `record`: ffmpeg, the compositor, Chrome and the page, from start-up to the finished and checked file.
    cmd_record runs start_up(), record() and shut_down() in turn, then finish()."""

    def __init__(self, a):
        self.a = a
        self.page = os.path.abspath(a.page)
        if not os.path.isfile(self.page): sys.exit(f'no such page: {self.page}')
        self.root = os.path.abspath(a.root) if a.root else os.path.dirname(self.page)
        self.rel = os.path.relpath(self.page, self.root).replace(os.sep, '/')
        if self.rel.startswith('..'): sys.exit('the page must be inside --root')
        self.out = os.path.abspath(a.output or os.path.splitext(os.path.basename(self.page))[0] + '.mp4')
        self.q, self.expect = page_query(a)          # expect: the (width, height, fps) ffmpeg and the compositor are set up for
        a.node = a.node or nvidia_node()              # None: the compositor's default
        import resource
        self.host_cpu0 = resource.getrusage(resource.RUSAGE_SELF)
        self.S = Session(self.expect)
        self.srv = http.server.ThreadingHTTPServer(('127.0.0.1', a.port), functools.partial(Handler, directory=self.root, session=self.S))
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True).start()   # shutdown() waits up to one interval (the default 0.5 s cost 0.2-0.3 s per recording)
        gentle = self.q.get('gentle')
        mode = None if gentle is None else 'fast' if float(gentle) == 0 else f'gentle {gentle}'
        say(f'recording {self.rel} -> {self.out}  ({mode + ", " if mode else ""}{a.codec})')
        stem = os.path.splitext(os.path.basename(self.page))[0]
        name = a.name or (os.path.basename(os.path.dirname(self.page)) if stem == 'index' else stem)
        self.prog = Progress(a, name, self.page, self.out, mode)
        say(f'status: {self.prog.path}')
        self.enc = self.display = self.browser = self.gpu = self.dt = None
        self.browser_cpu = self.browser_kinds = self.rc = None
        self.profile, self.chrome_log = None, os.path.join(a.status_dir, self.prog.id + '.chrome.log')
        self.t_start = time.time()
        self.marks = []                               # (what just finished, when): where start-up and shutdown time goes (--profile)

    def mark(self, what):
        self.marks.append((what, time.time()))

    def page_url(self):
        return (f'http://127.0.0.1:{self.srv.server_address[1]}/{urllib.parse.quote(self.rel)}?' + urllib.parse.urlencode(self.q)
                + ('&' + self.a.query if self.a.query else ''))

    def start_output(self):
        """ffmpeg, then the compositor, which writes into it directly, at the size and frame rate set up for now."""
        a = self.a
        vw, vh, fps = self.expect
        self.enc = Encoder(self.out, a.codec, a.cq, fps, null=a.debug_sink == 'null', preset=a.preset, maxrate=a.maxrate)
        name = f'frame-recorder-{os.getpid()}' + (f'-{vw}x{vh}' if self.display else '')
        if self.enc.null:                             # profiling: the compositor's frames go nowhere, so the encoder can't hold anything back
            sink = os.open(os.devnull, os.O_WRONLY)
            self.display = NativeDisplay(name, vw, vh, sink, self.S.compositor_line, a.node)
            os.close(sink)
        else:
            self.enc.start(vw, vh)
            self.display = NativeDisplay(name, vw, vh, self.enc.proc.stdin.fileno(), self.S.compositor_line, a.node)
            self.enc.proc.stdin.close()               # the compositor holds the pipe now; ffmpeg sees the end when it exits
        self.S.native = self.display

    def start_browser(self):
        a, S = self.a, self.S
        self.profile = tempfile.mkdtemp(prefix='frame-recorder-profile-')
        self.browser, rfd, wfd = launch_browser(a.browser, self.display, self.profile, a.chrome_flag or [], self.chrome_log,
                                                app=f'http://127.0.0.1:{self.srv.server_address[1]}/__rec/blank')
        self.dt = DevTools(rfd, wfd, None if a.no_cdn_cache else a.cdn_cache, a.page_console)
        self.gpu = GPUWatch(self.browser.pid, a.gpu_mem_limit, lambda mem: S.fail(f'GPU watchdog: the browser is using {mem} MiB of GPU memory (limit {a.gpu_mem_limit} MiB)'))
        self.gpu.start()
        self.dt.js_profile = bool(a.js_profile)

    def stop_browser(self):
        if not self.browser: return
        if self.a.profile: self.browser_kinds = tree_cpu(self.browser.pid)
        self.browser.terminate()
        _, ru = reap(self.browser, 10)
        self.browser_cpu = ru.ru_utime + ru.ru_stime if ru else None   # includes the renderer/GPU processes it reaped
        if self.browser_kinds: self.browser_cpu = sum(self.browser_kinds.values())  # measured from /proc while they ran: complete
        if self.gpu: self.gpu.stop.set()
        if self.dt:
            for fd in (self.dt.rfd, self.dt.wfd):
                try: os.close(fd)
                except OSError: pass
        shutil.rmtree(self.profile, ignore_errors=True)
        self.browser = None

    def diagnose(self):
        lines = [f'requests to the recorder: {", ".join(self.S.requests) or "none"}']
        if self.dt: lines += self.dt.diagnosis()
        lines += [f'chrome log: {l[:200]}' for l in tail_lines(self.chrome_log, 5)]
        for l in lines: say('  ' + l)

    def start_up(self):
        """Start everything, until the page begins recording. A page that fails to start gets --start-retries more
        tries, each in a fresh browser; one that asks for another size or frame rate is started again at its own, once."""
        a, S = self.a, self.S
        self.start_output()
        self.mark('ffmpeg + compositor started')
        attempts, attempt, restarted = 1 + max(0, a.start_retries), 1, False
        while True:                                   # the page must begin recording within --start-timeout
            self.start_browser()
            t_attempt, why = time.time(), None
            self.mark('browser launched')
            try: self.dt.open(self.page_url()); self.mark('browser ready, page opened')
            except Exception as e: why = f'could not open the page ({e})'
            while not why and not S.started.wait(0.25) and not S.done.is_set() and not S.wants:
                if self.browser.poll() is not None: why = 'the browser exited'
                elif time.time() - t_attempt > a.start_timeout: why = f'the page did not start recording within {a.start_timeout:g} s'
                self.prog.tick(S, self.gpu)
            if S.wants and not why and not S.done.is_set():
                (w, h, f), (vw, vh, fps) = S.wants, self.expect
                if restarted: S.fail(f'the page asked for {w}x{h} at {f:g} fps after the recorder had started again at {vw}x{vh} at {fps:g} fps'); break
                say(f'the page records {w}x{h} at {f:g} fps, not {vw}x{vh} at {fps:g}: starting again at its size and frame rate')
                self.stop_browser()
                self.enc.abort(); self.display.muted = True; self.display.stop(5)   # nothing was recorded yet
                self.expect, restarted = (w, h, f), True
                self.q.update(w=str(w), h=str(h), fps=f'{f:g}')  # from now on the page is held to them, as if given on the command line
                S.reset(self.expect)
                self.start_output()
                self.mark('started again at the page\'s size and frame rate')
                continue
            if S.started.is_set() or (S.done.is_set() and not why): break
            why = why or S.error or 'the page failed before recording'
            say(f'start-up attempt {attempt}/{attempts} failed: {why}')
            self.diagnose()
            self.stop_browser()
            if attempt == attempts or S.error: S.fail(why); break
            say('retrying with a fresh browser…')
            attempt += 1
            self.prog.d['attempt'] = attempt
        if S.started.is_set():
            self.mark('page loaded, recording starts')
            cfg = S.cfg                               # what is recorded: repairs record the same (and need the frame rate)
            a.fps, a.size = cfg['fps'], f"{cfg['width']}x{cfg['height']}"
            if not a.fast and a.gentle is None: a.gentle = cfg['gentle']
            self.prog.d['mode'] = 'fast' if cfg['gentle'] == 0 else f"gentle {cfg['gentle']:g}"
            self.dt.recording_started()
            cdn = self.dt.cdn
            if cdn['cache'] or cdn['download']: say(f"cdn: {cdn['cache']} file(s) from the local cache, {cdn['download']} downloaded into it")

    def record(self):
        """Follow the recording until the compositor has finished the video, or something fails."""
        a, S = self.a, self.S
        end_sent = False
        while S.started.is_set() and not S.done.wait(0.25):
            now = time.time()
            if self.display.proc.poll() is not None and not S.done.is_set():
                S.fail('the native compositor exited: ' + ' | '.join(self.display.lines[-3:])); break
            if S.page_done.is_set() and now - S.last_frame > 1 and not end_sent:
                say('the page has finished but frames are missing; finishing the video with what arrived')
                self.display.send('end'); end_sent = now
            if end_sent and now - max(S.last_frame, end_sent) > 15:
                S.fail('the native compositor did not finish the video'); break
            if self.browser.poll() is not None: S.fail('the browser exited'); break
            if a.timeout and now - self.t_start > a.timeout: S.fail(f'timed out after {a.timeout:g} s'); break
            if now - S.last_frame > a.stall: S.fail(f'no new frame for {a.stall:g} s'); break
            self.prog.tick(S, self.gpu)
        if S.error and self.browser: self.diagnose()

    def shut_down(self):
        """Stop everything, whatever happened; the encoder last: it finishes the file once the compositor has stopped."""
        a, S = self.a, self.S
        self.prog.tick(S, self.gpu)
        self.mark('recording (first to last frame)')
        self.prog.finish('finishing')
        if S.done.is_set() and not S.page_done.is_set():
            S.page_done.wait(3)                       # the page's own statistics follow the last frame closely
        self.mark("page's statistics")
        if a.js_profile and self.dt and self.browser and self.browser.poll() is None:
            try: self.dt.save_js_profile(a.js_profile)
            except Exception as e: say('js profile failed:', e)
        self.stop_browser(); self.mark('browser stopped')
        if self.display: self.display.stop(); self.mark('display stopped')
        self.srv.shutdown(); self.srv.server_close(); self.mark('server stopped')
        self.rc = self.enc.close() if self.enc else None; self.mark('encoder finished the file')

    def profile_report(self, wall, written):
        """--profile: where the time and the CPU went."""
        import resource
        S, enc = self.S, self.enc
        say('profile, timeline (s): ' + ' · '.join(f'{what} {t - t0:.2f}' for (what, t), t0 in zip(self.marks, [self.t_start] + [t for _, t in self.marks])))
        n = max(1, (S.stats or {}).get('frames') or written)
        hc = resource.getrusage(resource.RUSAGE_SELF)
        host_cpu = (hc.ru_utime - self.host_cpu0.ru_utime) + (hc.ru_stime - self.host_cpu0.ru_stime)
        per = lambda s: f'{1000 * s / n:6.2f}' if s is not None else '   n/a'
        say(f'profile, wall per frame: {1000 * wall / n:.2f} ms over {n} frames (incl. ~{fmt_dur(wall - (S.stats or {}).get("wallMs", 0) / 1000)} start-up)')
        say(f'profile, CPU per frame (ms): browser {per(self.browser_cpu)} · host {per(host_cpu)} · ffmpeg {per(enc.cpu_s if enc else None)}')
        if self.browser_kinds: say('profile, browser CPU per frame by process (ms, incl. start-up): ' + ' · '.join(f'{k} {per(v).strip()}' for k, v in sorted(self.browser_kinds.items(), key=lambda kv: -kv[1])))
        if S.native_result.get('stats'): say('profile, compositor:', S.native_result['stats'])

    def finish(self):
        """Report, check and repair the video, write the final status; returns the exit code."""
        a, S, gpu, out = self.a, self.S, self.gpu, self.out
        written = S.native_result.get('written', 0)
        wall = time.time() - self.t_start
        complete = S.total is None or written == S.total
        missing = S.native_result.get('missing', [])
        ok = not S.error and self.rc == 0 and written > 0 and complete
        if a.profile: self.profile_report(wall, written)
        size = os.path.getsize(out) / 1e6 if os.path.exists(out) else 0
        say(f'{"done" if ok else "INCOMPLETE"}: {written}/{S.total if S.total is not None else "?"} frames in {wall:.1f} s '
            f'({written / max(wall, 1e-6):.1f} fps overall) -> {out} ({size:.1f} MB)')
        if S.stats:
            m = S.stats.get('ms', {})
            say('page, per frame (ms): ' + ', '.join(f'{k} {v:.2f}' for k, v in m.items()) +
                f" | {S.stats['frames'] / max(1e-6, S.stats.get('wallMs', 0) / 1000):.1f} fps in the page")
        if gpu and gpu.utils:
            say(f'gpu: peak browser memory {gpu.peak} MiB, mean utilisation {sum(gpu.utils) / len(gpu.utils):.0f}%')
        flick, chk = None, None
        if missing:
            say(f'{len(missing)} frame(s) never reached the compositor ({", ".join(map(str, missing[:10]))}{"…" if len(missing) > 10 else ""}); '
                'they hold copies of their predecessor' + ('' if a.frames else ' and are re-recorded now'))
            if a.frames: ok = False                    # a repair recording: the parent decides
        if ok and (a.check != 'none' or missing) and not a.frames:
            prescan = S.native_result.get('scan') if a.check == 'after' else None   # the compositor scanned while recording
            try: chk = check_and_repair(a, self.page, out, force=missing, scan_too=a.check != 'none', prescan=prescan); flick = chk['remaining']; ok = chk['ok']
            except KeyboardInterrupt: S.fail('interrupted during the check'); ok = False
        elif ok and a.scan:
            found = scan([out])[0]; flick = len(found) if found is not None else None
        if not ok and self.rc not in (0, None):
            say(f'ffmpeg exited with {self.rc}')
        result = {'frames': written, 'total': S.total, 'wall_s': round(wall, 1), 'fps': round(written / max(wall, 1e-6), 2), 'mb': round(size, 1),
                  'gpu_peak_mib': gpu.peak if gpu else None, 'gpu_mean_util': round(sum(gpu.utils) / len(gpu.utils), 1) if gpu and gpu.utils else None,
                  'page_ms': (S.stats or {}).get('ms'), 'flickers': flick, 'check': chk, 'missing': len(missing)}
        self.prog.d['frames'] = written
        self.prog.finish('done' if ok else 'failed', error=None if ok else (S.error or f'incomplete: {written}/{S.total} frames'), result=result,
                         percent=round(100 * written / S.total, 2) if S.total else self.prog.d['percent'])
        if ok:
            try: os.remove(self.chrome_log)            # keep Chrome's log only when something went wrong
            except OSError: pass
        elif os.path.exists(self.chrome_log):
            say(f'chrome log kept: {self.chrome_log}')
        prune_status(a.status_dir)
        return 0 if ok else 1


def cmd_record(a):
    check_chrome_flags(a)
    signal.signal(signal.SIGTERM, _sigterm)
    r = Recording(a)
    try:
        r.start_up()
        r.record()
    except KeyboardInterrupt:
        r.S.fail('interrupted')
    except Exception as e:
        r.S.fail(str(e))
    finally:
        r.shut_down()
    return r.finish()


def child_args(a, page, out, name, extra):
    """The command line for a repair recording: the same recording options, plus `extra` (--frames), a quiet console,
    its own name and no check of its own (the repaired video is checked once)."""
    args = [sys.executable, os.path.abspath(__file__), 'record', page, '-o', out, '--name', name, '--milestone', '0', '--progress-every', '0', '--check', 'none']
    for opt, val in (('--root', a.root), ('--fps', a.fps), ('--secs', a.secs), ('--t0', a.t0), ('--size', a.size), ('--codec', a.codec),
                     ('--cq', a.cq), ('--preset', a.preset), ('--maxrate', a.maxrate), ('--query', a.query), ('--gpu-mem-limit', a.gpu_mem_limit), ('--timeout', a.timeout), ('--stall', a.stall),
                     ('--browser', a.browser), ('--node', a.node), ('--scale', a.scale),
                     ('--start-timeout', a.start_timeout), ('--start-retries', a.start_retries), ('--cdn-cache', a.cdn_cache), ('--status-dir', a.status_dir)):
        if val is not None and val != '': args += [opt, f'{val:g}' if isinstance(val, float) else str(val)]
    args += ['--fast'] if a.fast else ['--gentle', f'{a.gentle:g}'] if a.gentle is not None else []
    for flag in ('page_console', 'no_cdn_cache'):
        if getattr(a, flag): args.append('--' + flag.replace('_', '-'))
    for f in a.chrome_flag or []: args.append('--chrome-flag=' + f)   # '=': the flag itself starts with '--'
    return args + extra


def prune_status(status_dir, keep=KEEP_RUNS):
    """Delete the status files and kept Chrome logs of all but the newest `keep` recordings, except those still running."""
    try: names = os.listdir(status_dir)
    except OSError: return
    ends = ('.json', '.chrome.log', '.json.tmp')      # .tmp: a status write cut short
    ids = sorted({f[:-len(e)] for f in names for e in ends if f.endswith(e)}, reverse=True)   # ids start with the date and time: newest first
    for i in ids[keep:]:
        try:
            with open(os.path.join(status_dir, i + '.json')) as f: d = json.load(f)
        except (OSError, ValueError): d = {}
        if d.get('state') in RUNNING:
            try: os.kill(int(d['pid']), 0); continue  # still running
            except PermissionError: continue
            except (ProcessLookupError, KeyError, TypeError, ValueError): pass
        for ext in ends:
            try: os.remove(os.path.join(status_dir, i + ext))
            except OSError: pass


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


def video_info(f):
    """(width, height, frames per second) of a video."""
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,r_frame_rate', '-of', 'csv=p=0', f],
                         capture_output=True, text=True).stdout.strip()
    try:
        w, h, rate = out.split(',')
        num, _, den = rate.partition('/')
        return int(w), int(h), float(num) / float(den or 1)
    except ValueError:
        raise RuntimeError(f'{f}: not a video ({out or "ffprobe found no video stream"})')


def scan_frames(f, start=None, count=None):
    """One-frame flickers in a video, by the same test as while recording (compositor/src/flicker.rs): the video's luma
    is decoded frame by frame and streamed through `fr-compositor --scan-luma`, so memory stays flat however long it is.
    Returns (frames scanned, flagged frames). With start (a keyframe's time, as ffprobe prints it) and count, only those
    frames are scanned, and the flagged ones are counted from there."""
    if not os.access(COMPOSITOR, os.X_OK):
        raise RuntimeError(f'{COMPOSITOR} is missing: run "cargo build --release" in {os.path.dirname(os.path.dirname(os.path.dirname(COMPOSITOR)))}')
    w, h, _ = video_info(f)
    # NVDEC decodes about 3x faster than the CPU, to the same bytes; ffmpeg falls back to the CPU by itself without it
    dec = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-hwaccel', 'cuda', *(['-ss', start] if start is not None else []), '-i', f,
                            *(['-frames:v', str(count)] if count else []), '-map', '0:v:0',
                            '-vf', 'extractplanes=y,format=gray', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    sc = subprocess.Popen([COMPOSITOR, '--scan-luma', f'{w}x{h}'], stdin=dec.stdout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dec.stdout.close()                                # the scan holds the pipe now
    try:
        out = sc.communicate()[0]
        dec.wait()
    except BaseException:                             # interrupted: don't leave a long decode running
        for p in (dec, sc): p.kill(); p.wait()
        raise
    said = [v for kind, v in map(compositor_says, out.splitlines()) if kind == 'SCAN']
    if dec.returncode or sc.returncode or not said:
        raise RuntimeError(f'scanning {f} failed: ' + (out.strip()[-300:] or f'ffmpeg exited with {dec.returncode}'))
    return said[-1]


def scan(videos):
    """Scan each video and print what was found. Returns each one's flagged frames (None: it could not be scanned)."""
    found = []
    for f in videos:
        try: n, bad = scan_frames(f); fps = video_info(f)[2]
        except RuntimeError as e: say(f'scan: {e}'); found.append(None); continue
        say(f'scan {os.path.basename(f)}: {n} frames, {len(bad)} one-frame flickers'
            + (': ' + ', '.join(f'{i} ({i / fps:.2f} s)' for i in bad[:12]) + (' …' if len(bad) > 12 else '') if bad else ''))
        found.append(bad)
    return found


def count_frames(f):
    out = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', f],
                         capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def packets(f):
    """(keyframe indices, every packet's time in seconds as ffprobe prints it) of a video's packets, in order."""
    rows = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0', f],
                          capture_output=True, text=True).stdout.split()
    rows = [r.split(',') for r in rows]
    return [i for i, (_, fl) in enumerate(rows) if fl.startswith('K')], [t for t, _ in rows]


def join(pieces, dst, tmp):
    """Join pieces without re-encoding. A piece is a whole file, or (file, in, out): its packets from time `in` (a
    keyframe's own timestamp, exactly as ffprobe prints it) up to `out` (None: to the end). Reading the original file
    between exact timestamps keeps every frame's time; cutting it into files first (ffmpeg -ss with stream copy) made
    each such piece start one frame early, and the frame before it lasted 1/15360 s: a skipped frame at every repair."""
    lst = os.path.join(tmp, 'pieces.txt')
    with open(lst, 'w') as f:
        for p in pieces:
            path, t_in, t_out = (p, None, None) if isinstance(p, str) else p
            f.write(f"file '{path}'\n" + (f'inpoint {t_in}\n' if t_in is not None else '') + (f'outpoint {t_out}\n' if t_out is not None else ''))
    r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-movflags', '+faststart', dst], capture_output=True, text=True)
    if r.returncode: raise RuntimeError('joining: ' + r.stderr.strip()[:300])


def first_uneven(times, fps):
    """None if frame i is at i / fps for every frame (to within a tenth of a frame), else the first frame that is not."""
    return next((i for i, t in enumerate(times) if abs(float(t) - i / fps) > 0.1 / fps), None)


def stretches(frames, keys, total):
    """The keyframe-aligned stretches [(start, end), ...] to re-record so that `frames` are redone: each from the
    keyframe at or before a frame to the next keyframe (or the end of the video, `total` frames)."""
    keys = sorted(set(keys) | {total})
    return sorted({(max(k for k in keys if k <= f), min(k for k in keys if k > f)) for f in frames})


def rescan_window(s, e, keys, total):
    """After stretch s .. e-1 is replaced, the frames whose flicker verdict can have changed are lo .. hi: the stretch
    and the frame on either side (a neighbour of theirs changed). Each needs its own neighbours, so decoding starts at
    the keyframe before lo - 1. Returns (that keyframe, frames to decode from it, lo, hi)."""
    lo, hi = max(0, s - 1), min(total - 1, e)
    k0 = max(k for k in keys if k <= max(0, lo - 1))
    return k0, min(total, hi + 2) - k0, lo, hi


def repair_env():
    """The environment for a re-recording: without the compositor's --debug-drop test hook, which (like the selftest
    page's glitch) breaks only the main recording, so the repair can be tested."""
    args = os.environ.get('FRAME_RECORDER_COMPOSITOR_ARGS', '').split()
    keep = [x for i, x in enumerate(args) if x != '--debug-drop' and (i == 0 or args[i - 1] != '--debug-drop')]
    return dict(os.environ, FRAME_RECORDER_COMPOSITOR_ARGS=' '.join(keep))


def run_repair(args):
    """Run a re-recording; returns (exit code, its output). It runs in its own session, so Ctrl-C reaches only this
    process, which then stops it with SIGTERM and waits while it shuts its browser and compositor down and removes its
    browser profile. (subprocess.run would kill it outright after 0.25 s, leaving the profile behind in /tmp.)"""
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=repair_env(), start_new_session=True)
    try:
        log = p.communicate()[0]
        return p.returncode, log
    except BaseException:
        p.terminate()
        try: p.wait(20)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
        raise


def check_and_repair(a, page, out, force=(), scan_too=True, prescan=None):
    """'Check afterwards': scan the video for one-frame flickers. For each, re-record only the keyframe-aligned
    stretch around it (about a second), splice it in with stream copies, scan again. A frame flagged again after that
    is part of the animation: the re-recording drew the same picture.
    force: frames to re-record regardless (frames that never reached the compositor).
    prescan: (frames, flagged) from the compositor, which scans the frames as it writes them; the finished file is then
    only counted, not decoded. Without it (--check file) the file itself is scanned. After a repair only the frames
    whose verdict can have changed are scanned again: each re-recorded stretch and the frame on either side of it."""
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
    keys, times = packets(out)
    total = len(times)
    spans = stretches(bad, keys, total)
    tmp = tempfile.mkdtemp(prefix='frame-recorder-repair-')
    swap = out + '.repaired'
    try:
        pieces, cur = [], 0
        for i, (s, e) in enumerate(spans):
            if cur < s: pieces.append((out, times[cur], times[s]))
            seg = os.path.join(tmp, f'fix{i}.mp4')
            for attempt in (1, 2):                    # a second try if the re-recording itself lost a frame
                rc, log = run_repair(child_args(a, page, seg, f'repair {s}-{e - 1}', ['--frames', f'{s}:{e}']))
                if not rc: break
            if rc:
                why = [l[6:] for l in log.splitlines() if any(w in l for w in ('FAILED', 'INCOMPLETE', 'never reached'))] or log.splitlines()[-3:]
                say(f'check: re-recording frames {s}-{e - 1} failed twice:', ' | '.join(why)[:400])
                return {'ok': False, 'flagged': len(bad), 'repaired': 0, 'remaining': len(bad)}
            pieces.append(seg); cur = e
        if cur < total: pieces.append((out, times[cur], None))
        fixed = os.path.join(tmp, 'fixed.mp4')
        join(pieces, fixed, tmp)
        fkeys, ftimes = packets(fixed)
        if len(ftimes) != total: raise RuntimeError(f'repaired video has {len(ftimes)} frames, expected {total}')
        odd = first_uneven(ftimes, a.fps)
        if odd is not None: raise RuntimeError(f'repaired video: frame {odd} is not at {odd / a.fps:.4f} s')
        shutil.copyfile(fixed, swap)                  # beside the video first, then one rename: an interruption leaves
        os.replace(swap, out)                         # the recorded video whole (/tmp is often another filesystem)
    except KeyboardInterrupt:
        say('check: interrupted; the video is as recorded, without repairs')
        raise
    except Exception as e:
        say('check: repair failed:', e)
        return {'ok': False, 'flagged': len(bad), 'repaired': 0, 'remaining': len(bad)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if os.path.exists(swap): os.remove(swap)
    after = set()
    for s, e in spans if scan_too else []:
        k0, count, lo, hi = rescan_window(s, e, fkeys, total)
        _, flagged = scan_frames(out, ftimes[k0], count)
        after |= {k0 + i for i in flagged if lo <= k0 + i <= hi}
    after = sorted(after)
    again = sorted(set(after) & set(bad))
    say(f'check: re-recorded {len(spans)} stretch(es), {sum(e - s for s, e in spans)} frames, in {time.time() - t0:.1f} s; '
        + (f'{len(again)} frame(s) flagged again after re-rendering: part of the animation itself, not glitches' if again else 'scan is clean now')
        + (f'; {len(set(after) - set(bad))} new flag(s)' if set(after) - set(bad) else ''))
    return {'ok': True, 'flagged': len(bad), 'repaired': len(spans), 'remaining': len(after), 'confirmed': again}


def cmd_scan(a):
    found = scan(a.videos)
    return 2 if None in found else 1 if any(found) else 0


def cmd_selftest(a):
    """Record selftest/index.html (a 4K test pattern carrying its frame number) and check the video frame by frame."""
    import numpy as np
    tmp = tempfile.mkdtemp(prefix='frame-recorder-selftest-')
    out = os.path.join(tmp, 'selftest.mp4')
    secs, fps = a.secs, 60
    args = ['record', os.path.join(HERE, 'selftest', 'index.html'), '-o', out, '--secs', f'{secs:g}']
    args += ['--fast'] if a.fast else ['--gentle', f'{a.gentle:g}']
    qs = (['api=ud'] if a.api == 'ud' else []) + ([f'glitch={a.glitch}'] if a.glitch is not None else [])
    if qs: args += ['--query', '&'.join(qs)]
    rc = cmd_record(build_parser().parse_args(args))
    if rc: say(f'selftest FAILED: recording did not complete (kept {tmp})'); return 1
    # Frame by frame, so memory stays flat however long the test. The 20 code blocks sit at x = 160 + 180 b .. +150,
    # y = 160..400 in the 4K source, i.e. centre (58.75 + 45 b, 70) at 960x540.
    w, h = 960, 540
    dec = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', out, '-vf', f'scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], stdout=subprocess.PIPE)
    xs = [round(58.75 + 45 * b) for b in range(20)]
    codes, checker, bright = [], 0.0, {}
    while len(buf := dec.stdout.read(w * h)) == w * h:
        f = np.frombuffer(buf, np.uint8).reshape(h, w)
        codes.append(sum(int(f[70, x] > 128) << (19 - b) for b, x in enumerate(xs)))
        checker += float(f[405:495, 45:235].mean())  # a 1-px checkerboard at 4K must average to mid-grey
        if a.glitch is not None and len(codes) - 1 in (a.glitch - 1, a.glitch): bright[len(codes) - 1] = float(f[160:390].mean())
    dec.wait()
    checker /= max(1, len(codes))
    expected = list(range(round(secs * fps)))
    problems = []
    if codes != expected:
        first = next((i for i, (c, e) in enumerate(zip(codes, expected)) if c != e), min(len(codes), len(expected)))
        problems.append(f'frame order: {len(codes)} frames decoded, first mismatch at {first} (got {codes[first:first + 5]})')
    if a.glitch is not None and 0 < a.glitch < len(codes) - 1:   # the blanked frame must have been repaired: it looks like its neighbours
        g, nb = bright[a.glitch], bright[a.glitch - 1]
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
    r.add_argument('--fps', type=float, help="frames per second (default: the page's, else 60)")
    r.add_argument('--secs', type=float, help='duration (default: the page decides)')
    r.add_argument('--t0', type=float, help="start time in seconds (default: the page's, else 0)")
    r.add_argument('--size', help="output size, e.g. 1280x720 (default: the page's width and height, else 1920x1080)")
    speed = r.add_mutually_exclusive_group()
    speed.add_argument('--gentle', type=float, help="idle k x each frame's work time so the desktop stays smooth (default: the page's, else 1 = about half load)")
    speed.add_argument('--fast', action='store_true', help='full speed, no idling (use when you are away from the PC)')
    r.add_argument('--check', choices=['after', 'file', 'none'], default='after',
                   help="'after' (default): look for one-frame flickers (the compositor checks every frame as it writes it) and "
                        "re-record just the second around any. 'file': scan the finished file instead. 'none': no check")
    r.add_argument('--codec', choices=sorted(Encoder.CODECS), default='av1', help='default av1')
    r.add_argument('--cq', type=int, default=19, help='NVENC constant quality (lower = better, bigger)')
    r.add_argument('--maxrate', type=float, default=0, metavar='MBIT', help='bitrate ceiling in Mbit/s. Default 0: no ceiling, the quality is set by --cq alone (tools/shrink.py finds the smallest ceiling that still looks the same)')
    r.add_argument('--preset', choices=[f'p{i}' for i in range(1, 8)], default='p4', help='NVENC preset, p1 (fastest) to p7 (slowest). Default p4: about 1.7x the encoding speed of p7 at the same file size, for 0.03-0.10 dB PSNR')
    r.add_argument('--query', help='extra URL parameters for the page, e.g. "night=1"')
    r.add_argument('--gpu-mem-limit', type=int, default=3000, metavar='MIB', help='kill the browser above this much GPU memory (default 3000)')
    r.add_argument('--timeout', type=float, default=0, help='give up after this many seconds (default: never)')
    r.add_argument('--stall', type=float, default=120, help='give up if no frame arrives for this long (default 120 s)')
    r.add_argument('--port', type=int, default=0, help='HTTP port (default: any free port)')
    r.add_argument('--browser', default='google-chrome-stable', help='the Chrome binary (default google-chrome-stable)')
    r.add_argument('--node', metavar='PATH', help='the GPU Chrome draws on and the compositor converts on, as its render node '
                   '(default: the NVIDIA GPU\'s, where NVENC encodes; e.g. /dev/dri/renderD128)')
    r.add_argument('--chrome-flag', action='append', help='extra browser flag (repeatable)')
    r.add_argument('--scan', action='store_true', help='with --check none: only report one-frame flickers, without repairing them')
    r.add_argument('--milestone', type=float, default=10, metavar='PCT', help="print a 'MILESTONE n%%' line every PCT percent (default 10, 0 = off)")
    r.add_argument('--progress-every', type=float, default=5, metavar='SECS', help='print a progress line this often (default 5, 0 = off)')
    r.add_argument('--name', help='name shown by `recorder.py status` (default: the page name)')
    r.add_argument('--status-dir', default=STATUS_DIR, help=f'where live status files go (default {STATUS_DIR})')
    r.add_argument('--scale', choices=['box', 'nearest'], help="downscaling: 'box' averages (default), 'nearest' keeps hard pixels (pixel art)")
    r.add_argument('--start-timeout', type=float, default=60, help='the page must start recording within this many seconds (default 60)')
    r.add_argument('--start-retries', type=int, default=1, help='relaunch the browser this many times if start-up fails (default 1)')
    r.add_argument('--page-console', action='store_true', help="echo all of the page's console output (errors are always shown)")
    r.add_argument('--cdn-cache', default=os.path.join(os.path.dirname(STATUS_DIR), 'cdn'), help='where CDN files (three.js etc.) are cached')
    r.add_argument('--no-cdn-cache', action='store_true', help='let the browser fetch CDN files itself')
    r.add_argument('--frames', metavar='A:B', help=argparse.SUPPRESS)  # internal: this process records frames A..B-1 (a repair)
    r.add_argument('--profile', action='store_true', help='print where the time went: host stages and CPU per process, per frame')
    r.add_argument('--js-profile', metavar='FILE', help="profiling: save the page's JavaScript CPU profile (a .cpuprofile) to FILE")
    r.add_argument('--debug-sink', choices=['ffmpeg', 'null'], default='ffmpeg', help='profiling: null = receive frames but do not encode')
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
    t.add_argument('--api', choices=['render', 'ud'], default='render', help="page API to exercise: render(t), or update(t) + draw() ('ud')")
    t.add_argument('--glitch', type=int, metavar='F', help='blank most of frame F in the main recording and expect the check to repair it')
    sp = t.add_mutually_exclusive_group()
    sp.add_argument('--gentle', type=float, default=1.0)
    sp.add_argument('--fast', action='store_true')
    t.set_defaults(func=cmd_selftest)
    return ap


if __name__ == '__main__':
    a = build_parser().parse_args()
    signal.signal(signal.SIGTERM, _sigterm)          # SIGTERM stops any command the way Ctrl-C does, so it cleans up
    try: sys.exit(a.func(a))
    except KeyboardInterrupt: say('interrupted'); sys.exit(130)
