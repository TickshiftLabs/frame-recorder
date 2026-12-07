#!/usr/bin/env python3
"""Measure a recording: CPU and GPU load, sampled several times a second and split by phase, plus CPU time per process.

  tools/measure.py PAGE.html [recorder options...]     record PAGE with recorder.py and measure it
  tools/measure.py -- command args...                  measure any other command (one phase, 'run')

  options (before PAGE or --):
    --label NAME      name of this series (default: the page name); runs with the same label are compared
    --interval SECS   sampling interval (default 0.2)
    --baseline SECS   sample the idle machine this long first (default 3, 0 = skip)
    --compare FILE    compare with this result instead of the previous run with the same label ('none' = don't)
    --dir DIR         where results go (default ~/.cache/frame-recorder/measurements)
    --quiet           don't echo the command's output

For a page, the recorder runs with --profile and no progress lines, and writes DIR/LABEL.mp4 unless -o is given.
Phases come from the recorder's own lines: start-up (until 'page: ...'), recording (until 'done:'), check (the flicker
scan and any repair). Each run is saved as DIR/LABEL/<time>.json, with every sample in it.

What is measured:
  machine CPU    busy share of all threads, from /proc/stat
  CPU by process CPU seconds of the command's process tree, by kind (Chrome renderer / GPU process / browser, ffmpeg,
                 fr-compositor, kwin, recorder.py), from /proc; processes shorter-lived than the interval can be missed
  GPU            load, NVENC and decoder load, memory, power and temperature of the whole card, from nvidia-smi
"""
import json, os, re, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDER = os.path.join(os.path.dirname(HERE), 'recorder.py')
HZ, NCPU = os.sysconf('SC_CLK_TCK'), os.cpu_count()
NOISE = 5                                            # percent: smaller differences between two runs are not called better or worse
GPU_FIELDS = ('utilization.gpu', 'utilization.encoder', 'utilization.decoder', 'memory.used', 'power.draw', 'temperature.gpu')
KINDS = (('--type=renderer', 'chrome renderer'), ('--type=gpu-process', 'chrome gpu-process'), ('--type=utility', 'chrome utility'),
         ('--type=zygote', 'chrome zygote'), ('fr-compositor', 'fr-compositor'), ('kwin_wayland', 'kwin'), ('recorder.py', 'recorder.py'))


def kind_of(args):
    first = os.path.basename(args.split(' ')[0])
    if first.startswith(('ffmpeg', 'ffprobe')): return 'ffmpeg'
    for flag, k in KINDS:
        if flag in args: return k
    return 'chrome browser' if 'chrome' in first else 'other'


def machine_cpu():
    with open('/proc/stat') as f: v = [int(x) for x in f.readline().split()[1:]]
    return sum(v) - v[3] - v[4], sum(v)


def stats(xs):
    s = sorted(x for x in xs if x is not None)
    if not s: return None
    return {'mean': round(sum(s) / len(s), 1), 'p50': s[len(s) // 2], 'p95': s[min(len(s) - 1, int(len(s) * .95))], 'max': s[-1], 'n': len(s)}


class Sampler:
    """Samples until stop(). cpu: (time, machine busy %). gpu: (time, *GPU_FIELDS). procs: (time, {kind: CPU seconds so far})."""

    def __init__(self, interval, root=None):
        self.interval, self.root, self.cpu, self.gpu, self.procs = interval, root, [], [], []
        self.tree, self.kind, self.used = ({root} if root else set()), {}, {}
        self.halt = threading.Event()
        try:
            self.smi = subprocess.Popen(['nvidia-smi', '--query-gpu=' + ','.join(GPU_FIELDS), '--format=csv,noheader,nounits', '-lms', str(max(20, round(interval * 1000)))],
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.smi = None
        self.threads = [threading.Thread(target=f, daemon=True) for f in ((self._gpu, self._cpu) if self.smi else (self._cpu,))]
        for t in self.threads: t.start()

    def _gpu(self):
        def num(x):
            try: return float(x)
            except ValueError: return None                # e.g. "[N/A]"
        for line in self.smi.stdout:
            v = [num(x.strip()) for x in line.split(',')]
            if len(v) == len(GPU_FIELDS): self.gpu.append((time.time(), *v))

    def _tree(self):
        """CPU seconds per kind for the root and everything descended from it. A process keeps the kind it was first seen
        with (a finished one has no command line any more) and its last CPU time (so finished ones still count)."""
        ppid = {}
        for pid in os.listdir('/proc'):
            if not pid.isdigit(): continue
            try:
                with open(f'/proc/{pid}/stat') as f: st = f.read().rsplit(')', 1)[1].split()
                ppid[int(pid)] = (int(st[1]), (int(st[11]) + int(st[12])) / HZ)
            except (OSError, IndexError, ValueError):
                pass
        new = True
        while new:
            new = {p for p, (pp, _) in ppid.items() if pp in self.tree} - self.tree
            self.tree |= new
        for p in self.tree & ppid.keys():
            if p not in self.kind:
                try:
                    with open(f'/proc/{p}/cmdline', 'rb') as f: args = f.read().replace(b'\0', b' ').decode(errors='replace').strip()
                except OSError: args = ''
                if args: self.kind[p] = kind_of(args)
            self.used[p] = ppid[p][1]
        out = {}
        for p, s in self.used.items():
            k = self.kind.get(p, 'other'); out[k] = out.get(k, 0.0) + s
        return out

    def _cpu(self):
        b0, t0 = machine_cpu()
        while not self.halt.wait(self.interval):
            b1, t1 = machine_cpu()
            now = time.time()
            self.cpu.append((now, round(100 * (b1 - b0) / max(1, t1 - t0), 1))); b0, t0 = b1, t1
            if self.root: self.procs.append((now, self._tree()))

    def stop(self):
        self.halt.set()
        if self.smi: self.smi.terminate()
        for t in self.threads: t.join(2)
        if self.root: self.procs.append((time.time(), self._tree()))


def phase_stats(s, a, b, last=False):
    """Everything sampled between times a and b (last: the final phase also takes the samples that land just after b)."""
    secs = round(b - a, 2)
    if last: b += 1
    g = [r for r in s.gpu if a <= r[0] < b]
    col = lambda i: stats([r[i] for r in g])
    at = lambda t: next((d for ts, d in reversed(s.procs) if ts <= t), {})
    p0, p1 = at(a), at(b)
    by = {k: round(p1.get(k, 0) - p0.get(k, 0), 2) for k in p1 if p1.get(k, 0) - p0.get(k, 0) >= 0.005}
    return {'seconds': secs, 'machine_cpu_pct': stats([v for t, v in s.cpu if a <= t < b]),
            'gpu_pct': col(1), 'nvenc_pct': col(2), 'decoder_pct': col(3), 'gpu_mem_mib': col(4), 'gpu_power_w': col(5), 'gpu_temp_c': col(6),
            'cpu_s': dict(sorted(by.items(), key=lambda kv: -kv[1])), 'cpu_s_total': round(sum(by.values()), 2)}


def parse_log(lines):
    """The recorder's own figures, from its output."""
    text, r = '\n'.join(lines), {}
    for key, pat, cast in (('frames', r'(?:done|INCOMPLETE): (\d+)/', int), ('total', r'(?:done|INCOMPLETE): \d+/(\d+)', int), ('wall_s', r'frames in ([\d.]+) s', float),
                           ('fps_recording', r'written \d+ in [\d.]+ s \(([\d.]+) fps\)', float), ('fps_in_page', r'([\d.]+) fps in the page', float),
                           ('mb', r'\(([\d.]+) MB\)', float), ('flickers', r'(\d+) one-frame flickers', int), ('missing', r'native: (\d+) frame\(s\) never', int),
                           ('browser_gpu_peak_mib', r'peak browser memory (\d+) MiB', int), ('rerenders', r're-renders (\d+)', int)):
        m = re.search(pat, text)
        if m: r[key] = cast(m.group(1))
    m = re.search(r'page, per frame \(ms\): ([^|]*)', text)
    if m: r['page_ms'] = {k: float(v) for k, v in re.findall(r'(\w+) ([\d.]+)', m.group(1))}
    r['ok'] = bool(re.search(r'\[rec\] done:', text)) and 'FAILED' not in text
    r['problems'] = [l for l in lines if re.search(r'FAILED|INCOMPLETE|page console (error|exception)|never reached|flagged again', l)][:10]
    return r


def fmt(v, unit=''):
    return '–' if v is None else f'{v:.1f}{unit}' if isinstance(v, float) else f'{v}{unit}'


def delta(new, old, lower_is_better=True):
    if new is None or old is None or not old: return ''
    d = 100 * (new - old) / old
    if abs(d) < 0.5: return '='
    return f'{d:+.0f}%' + ('' if abs(d) < NOISE else ' better' if (d < 0) == lower_is_better else ' worse')   # small changes are run-to-run noise


def report(res, prev):
    ph, rec = res['phases'], res.get('recorder', {})
    names = [n for n in ('idle', 'start-up', 'recording', 'check', 'run') if n in ph]
    main = 'recording' if 'recording' in ph else 'run'
    pm = (prev or {}).get('phases', {}).get(main)
    out = [f"\n── measure: {res['label']} · {res['wall_s']} s wall · exit {res['exit']} · sampled every {res['interval']} s" +
           (f" · compared with {time.strftime('%d %b %H:%M:%S', time.localtime(prev['started_at']))}" if prev else '')]
    if rec:
        pr = (prev or {}).get('recorder', {})
        out.append(f"   {rec.get('frames', '?')}/{rec.get('total', '?')} frames · {fmt(rec.get('fps_recording') or rec.get('fps_in_page'))} fps while recording "
                   f"{delta(rec.get('fps_recording') or rec.get('fps_in_page'), pr.get('fps_recording') or pr.get('fps_in_page'), False)} · "
                   f"flickers {rec.get('flickers', '–')} · missing {rec.get('missing', 0)} · {'OK' if rec.get('ok') else 'NOT OK'}")
        for p in rec.get('problems', []): out.append('   ! ' + p[:150])
    w = 20
    out.append('\n' + f"{'':<24}" + ''.join(f'{n:>{w}}' for n in names) + (f"{'vs previous':>{w}}" if pm else ''))
    out.append(f"{'seconds':<24}" + ''.join(f"{fmt(ph[n]['seconds']):>{w}}" for n in names) + (f"{delta(ph[main]['seconds'], pm['seconds']):>{w}}" if pm else ''))
    for label, key, unit in (('machine CPU %', 'machine_cpu_pct', ''), ('GPU %', 'gpu_pct', ''), ('NVENC %', 'nvenc_pct', ''), ('GPU decoder %', 'decoder_pct', ''),
                             ('GPU memory MiB', 'gpu_mem_mib', ''), ('GPU power W', 'gpu_power_w', ''), ('GPU temperature °C', 'gpu_temp_c', '')):
        if not any(ph[n].get(key) for n in names): continue
        cell = lambda s: '–' if not s else f"{s['mean']:.0f} · {s['p95']:.0f} · {s['max']:.0f}"
        d = delta(ph[main][key]['mean'], pm[key]['mean']) if pm and ph[main].get(key) and pm.get(key) else ''
        out.append(f'{label:<24}' + ''.join(f'{cell(ph[n].get(key)):>{w}}' for n in names) + (f'{d:>{w}}' if pm else ''))
    out.append(f"{'':<24}(mean · p95 · max)")
    frames = rec.get('frames') or 0
    kinds = sorted({k for n in names if n != 'idle' for k in ph[n]['cpu_s']}, key=lambda k: -sum(ph[n]['cpu_s'].get(k, 0) for n in names if n != 'idle'))
    if kinds:
        act = [n for n in names if n != 'idle']
        per = f'ms/frame ({main})' if frames else ''
        out.append('\n' + f"{'CPU seconds':<24}" + ''.join(f'{n:>{w}}' for n in act) + f'{per:>22}' + (f"{'vs previous':>{w}}" if pm else ''))
        for k in kinds + ['total']:
            get = lambda p, k=k: p['cpu_s_total'] if k == 'total' else p['cpu_s'].get(k, 0)
            cur = get(ph[main])
            out.append(f'{k:<24}' + ''.join(f'{get(ph[n]):>{w}.2f}' for n in act) + (f'{1000 * cur / frames:>22.2f}' if frames else f"{'':>22}" if per else '')
                       + (f'{delta(cur, get(pm)):>{w}}' if pm else ''))
        out.append(f"{'':<24}total while {main}: {ph[main]['cpu_s_total'] / max(ph[main]['seconds'], 1e-6):.2f} cores busy on average "
                   f"({100 * ph[main]['cpu_s_total'] / max(ph[main]['seconds'], 1e-6) / NCPU:.0f}% of {NCPU} threads)")
    out.append(f"\n   sampler's own CPU: {res['sampler_cpu_s']:.2f} s · saved: {res['file']}")
    return '\n'.join(out)


def main():
    argv = sys.argv[1:]
    o = {'label': None, 'interval': 0.2, 'baseline': 3.0, 'compare': None, 'dir': os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'frame-recorder', 'measurements'), 'quiet': False}
    while argv and argv[0].startswith('--') and argv[0] != '--':
        k = argv.pop(0)[2:]
        if k in ('help', 'h'): print(__doc__); return 0
        if k not in o: sys.exit(f'unknown option --{k} (see --help)')
        o[k] = True if k == 'quiet' else type(o[k])(argv.pop(0)) if isinstance(o[k], float) else argv.pop(0)
    if not argv: print(__doc__); return 2
    if argv[0] == '--':
        cmd, is_rec = argv[1:], False
        if not cmd: sys.exit('no command after --')
        label = o['label'] or os.path.basename(cmd[0])
    else:
        page, is_rec = argv[0], True
        label = o['label'] or os.path.splitext(os.path.basename(page))[0]
        cmd = [sys.executable, RECORDER, 'record', page, '--profile', '--milestone', '0', '--progress-every', '0', *argv[1:]]
        if not any(a in ('-o', '--output') for a in argv[1:]): cmd += ['-o', os.path.join(o['dir'], label + '.mp4')]
    out_dir = os.path.join(o['dir'], re.sub(r'[^\w.+-]', '_', label))
    os.makedirs(out_dir, exist_ok=True)
    earlier = sorted(f for f in os.listdir(out_dir) if f.endswith('.json'))
    prev_path = None if o['compare'] == 'none' else o['compare'] or (os.path.join(out_dir, earlier[-1]) if earlier else None)

    import resource
    marks, phases = {}, {}
    if o['baseline'] > 0:
        s0 = Sampler(o['interval']); a = time.time(); time.sleep(o['baseline']); s0.stop()
        phases['idle'] = phase_stats(s0, a, time.time())
    lines, t0 = [], time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    s = Sampler(o['interval'], proc.pid)
    try:
        for line in proc.stdout:
            line = line.rstrip('\n'); lines.append(line)
            if not o['quiet']: print(line, flush=True)
            if is_rec and line.startswith('[rec] page: ') and 'rec' not in marks: marks['rec'] = time.time()
            if is_rec and re.match(r'\[rec\] (done|INCOMPLETE):', line) and 'end' not in marks: marks['end'] = time.time()
    except KeyboardInterrupt:
        proc.terminate()
    rc = proc.wait(); t1 = time.time(); s.stop()
    if is_rec and 'rec' in marks:
        end = marks.get('end', t1)
        phases['start-up'], phases['recording'] = phase_stats(s, t0, marks['rec']), phase_stats(s, marks['rec'], end)
        if t1 - end > 2 * o['interval']: phases['check'] = phase_stats(s, end, t1, last=True)
    else:
        phases['run'] = phase_stats(s, t0, t1, last=True)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    res = {'label': label, 'command': cmd, 'started_at': t0, 'wall_s': round(t1 - t0, 2), 'exit': rc, 'interval': o['interval'], 'threads': NCPU, 'phases': phases,
           'sampler_cpu_s': round(ru.ru_utime + ru.ru_stime, 2)}
    if is_rec: res['recorder'] = parse_log(lines)
    res['file'] = os.path.join(out_dir, time.strftime('%Y%m%d-%H%M%S', time.localtime(t0)) + '.json')
    prev = None
    if prev_path:
        try: prev = json.load(open(prev_path))
        except (OSError, ValueError) as e: print(f'measure: cannot read {prev_path}: {e}')
    print(report(res, prev))
    with open(res['file'], 'w') as f:
        json.dump(dict(res, log=lines, samples={'t0': t0, 'marks': marks, 'cpu': s.cpu, 'gpu_fields': GPU_FIELDS, 'gpu': s.gpu, 'procs': s.procs}), f)
    return rc


if __name__ == '__main__':
    sys.exit(main())
