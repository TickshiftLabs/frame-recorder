#!/usr/bin/env python3
"""Suggest the smallest bitrate ceiling at which a page's recording still looks like its uncapped recording, and
save that smaller video.

    recorder.py record page.html -o page.mp4      # 1. the uncapped recording (the recorder's default)
    tools/shrink.py page.html                     # 2. optional: writes page-small.mp4

    recorder.py record page.html -o page-uncapped.mp4      # or: keep the plain name for the small one
    tools/shrink.py page.html                              # writes page.mp4

The uncapped recording is looked for beside the page as <page>-uncapped.mp4, then <page>.mp4. The small video drops
"-uncapped" from that name, or adds "-small" to it (-i and -o say otherwise).

The page is recorded again at ceilings from the ladder (it is not converted from the uncapped file, which would lose
quality twice). Each candidate is scored against the uncapped recording with VMAF, and the smallest one that passes
is kept. The ladder is searched by halving, so six ceilings cost about three recordings.

A candidate passes when its average VMAF is at least --target and its worst 1% of frames score at least --floor.

THE SCORE IS A SUGGESTION, NOT A VERDICT. On 37 films judged by eye it was wrong both ways:
  - too strict where a small part of the picture is very busy (a flock of birds, an ordered dither): files scoring
    84.7 / 58.1 and 91.5 / 57.9 looked the same as uncapped;
  - too lenient on banding in dark, smooth gradients: a file scoring 94.8 / 84.6 showed clear steps in dark water.
So look at the result (the script prints a link to tools/sidebyside.html with both videos; H shows where they
differ), and then say what you saw with --ceiling:

    tools/shrink.py page.html --ceiling 8         # no search: record at 8 Mbit/s, score it, save it

When no ceiling passes, nothing is written: try --ceiling, or keep the uncapped recording.

Everything after a lone -- is passed on to recorder.py; give the options the uncapped recording was made with:

    tools/shrink.py page.html -- --fast --query night=1
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, time, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDER = os.path.join(os.path.dirname(HERE), 'recorder.py')
TARGET, FLOOR = 95.0, 85.0
LADDER = '3,5,8,12,16,20'


def probe(path):
    """(width, height, fps, frames, codec) of a video's first stream."""
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
                          'stream=width,height,r_frame_rate,nb_read_packets,codec_name', '-of', 'json', path],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)['streams'][0]
    num, den = s['r_frame_rate'].split('/')
    return s['width'], s['height'], float(num) / float(den), int(s['nb_read_packets']), s['codec_name']


def score(video, reference, subsample, threads):
    """VMAF of `video` against `reference`: (average, the score the worst 1% of frames fall below)."""
    with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f: log = f.name
    try:
        graph = (f'[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];'
                 f'[d][r]libvmaf=n_threads={threads}:n_subsample={subsample}:log_fmt=json:log_path={log}')
        subprocess.run(['ffmpeg', '-v', 'error', '-i', video, '-i', reference, '-lavfi', graph, '-f', 'null', '-'], check=True)
        x = sorted(f['metrics']['vmaf'] for f in json.load(open(log))['frames'])
    finally:
        os.unlink(log)
    return sum(x) / len(x), x[len(x) // 100]


def record(page, out, extra):
    r = subprocess.run([sys.executable, RECORDER, 'record', page, '-o', out, '--milestone', '0', '--progress-every', '0', *extra],
                       capture_output=True, text=True)
    if r.returncode or not os.path.exists(out):
        sys.exit(f'recording failed: {out}\n' + '\n'.join((r.stdout + r.stderr).strip().splitlines()[-5:]))


def shrink(page, a, extra):
    stem = os.path.splitext(page)[0]
    ref = a.input or next((f for f in (stem + '-uncapped.mp4', stem + '.mp4') if os.path.exists(f)), stem + '.mp4')
    base = os.path.splitext(ref)[0]
    out = a.output or (base[:-len('-uncapped')] + '.mp4' if base.endswith('-uncapped') else base + '-small.mp4')
    name = os.path.basename(stem)
    if not os.path.exists(ref):
        print(f'{name}: no uncapped recording at {ref}, recording it first')
        record(page, ref, extra)
    w, h, fps, frames, codec = probe(ref)
    ref_mb = os.path.getsize(ref) / 1e6
    print(f'{name}: uncapped recording {ref_mb:.0f} MB ({codec}, {w}x{h}, {fps:g} fps, {frames} frames)')
    ladder = sorted(float(x) for x in a.ladder.split(','))
    work = tempfile.mkdtemp(prefix='shrink-', dir=a.work)
    same = ['--size', f'{w}x{h}', '--fps', f'{fps:g}', '--codec', a.codec, *extra]
    tried = {}                                        # ceiling -> (path, MB, average, low, passes)

    def attempt(rate):
        path = os.path.join(work, f'{name}-{rate:g}.mp4')
        t0 = time.time()
        record(page, path, ['--maxrate', f'{rate:g}', *same])
        n = probe(path)[3]
        if n != frames:
            sys.exit(f'{name}: the recording at {rate:g} Mbit/s has {n} frames and the uncapped one {frames}. Was the page '
                     'changed since, or recorded with other options (--secs, --query)? Record the uncapped video again.')
        avg, low = score(path, ref, a.subsample, a.threads)
        ok = avg >= a.target and low >= a.floor
        tried[rate] = (path, os.path.getsize(path) / 1e6, avg, low, ok)
        print(f'  {rate:>4g} Mbit/s  {tried[rate][1]:5.0f} MB  VMAF {avg:5.1f} average, {low:5.1f} worst 1%  '
              f'{"passes" if ok else "fails "}  ({time.time() - t0:.0f} s)', flush=True)
        return ok

    try:
        if a.ceiling:                                 # the ceiling was chosen by eye: no search
            attempt(a.ceiling); rate, why = a.ceiling, 'as asked'
        else:
            lo, hi = 0, len(ladder)                   # the smallest passing ceiling is ladder[hi], if hi < len(ladder)
            while lo < hi:
                mid = (lo + hi) // 2
                if attempt(ladder[mid]): hi = mid
                else: lo = mid + 1
            if hi == len(ladder):
                best = max(tried.values(), key=lambda t: t[2])
                print(f'{name}: no ceiling up to {ladder[-1]:g} Mbit/s reaches VMAF {a.target:g} average / {a.floor:g} worst 1% '
                      f'(best {best[2]:.1f} / {best[3]:.1f}). Nothing written. The score is strict on busy detail: look at a '
                      f'candidate (--keep) and choose one with --ceiling, or keep the uncapped recording.')
                return None
            rate, why = ladder[hi], 'suggested: the smallest that passes'
        path, mb, avg, low, _ = tried[rate]
        shutil.move(path, out)
        print(f'{name}: {rate:g} Mbit/s ({why}): {mb:.0f} MB against {ref_mb:.0f} MB uncapped, '
              f'{100 - 100 * mb / ref_mb:.0f}% smaller (VMAF {avg:.1f} / {low:.1f}) -> {out}')
        q = urllib.parse.urlencode(dict(a=ref, b=out, la=f'{name} uncapped, {ref_mb:.0f} MB', lb=f'{name} {rate:g} Mbit/s, {mb:.0f} MB'))
        print(f'  check it by eye (H: where they differ; dark gradients band without lowering the score):\n'
              f'  file://{os.path.join(HERE, "sidebyside.html")}?{q}')
        return dict(page=page, ceiling=rate, mb=mb, uncapped_mb=ref_mb, vmaf=avg, low=low, out=out)
    finally:
        if not a.keep: shutil.rmtree(work, ignore_errors=True)
        else: print(f'  candidates kept in {work}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('pages', nargs='+', help='the page(s) to shrink; the uncapped recording is looked for beside each, as <page>-uncapped.mp4 or <page>.mp4')
    p.add_argument('-i', '--input', help='the uncapped recording. One page only')
    p.add_argument('-o', '--output', help='where to save the small video. One page only')
    p.add_argument('--target', type=float, default=TARGET, help=f'average VMAF against the uncapped recording that a candidate must reach (default {TARGET:g})')
    p.add_argument('--floor', type=float, default=FLOOR, help=f'VMAF its worst 1%% of frames must reach (default {FLOOR:g})')
    p.add_argument('--ceiling', type=float, metavar='MBIT', help='skip the search: record at this ceiling, score it and save it (a ceiling chosen by eye)')
    p.add_argument('--ladder', default=LADDER, help=f'bitrate ceilings to try, in Mbit/s (default {LADDER})')
    p.add_argument('--codec', default='av1', choices=['av1', 'hevc', 'h264'], help='codec of the small video (default av1)')
    p.add_argument('--subsample', type=int, default=4, help='score every Nth frame (default 4)')
    p.add_argument('--threads', type=int, default=min(8, os.cpu_count() or 1), help='CPU threads for scoring (default 8)')
    p.add_argument('--work', help='folder for the candidate recordings (default: the system temp folder)')
    p.add_argument('--keep', action='store_true', help='keep every candidate recording')
    argv = sys.argv[1:]
    extra = argv[argv.index('--') + 1:] if '--' in argv else []
    a = p.parse_args(argv[:argv.index('--')] if '--' in argv else argv)
    if len(a.pages) > 1 and (a.input or a.output): p.error('-i and -o need a single page')
    done = [r for r in (shrink(os.path.abspath(pg), a, extra) for pg in a.pages) if r]
    if len(a.pages) > 1:
        was = sum(r['uncapped_mb'] for r in done); now = sum(r['mb'] for r in done)
        print(f'{len(done)} of {len(a.pages)} pages shrunk' + (f': {was:.0f} MB -> {now:.0f} MB, {100 - 100 * now / was:.0f}% smaller' if done else ''))


if __name__ == '__main__':
    main()
