"""recorder.py's tests that need no GPU, browser or ffmpeg: python3 -m unittest discover tests"""
import os, subprocess, sys, tempfile, unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import recorder  # noqa: E402

with open(os.path.join(ROOT, 'tests', 'protocol.txt')) as f: EXAMPLES = f.read().splitlines()
COMMANDS = [l[2:] for l in EXAMPLES if l.startswith('> ')]
LINES = [l for l in EXAMPLES if l and not l.startswith(('# ', '> '))]


class Protocol(unittest.TestCase):
    """tests/protocol.txt: what fr-compositor prints (its own tests check it prints exactly these) and what it reads."""

    def test_every_example_line_is_read(self):
        expected = [
            ('READY', 'fr-comp-4242'),
            ('READY', 'frame-recorder-77'),
            ('RANGE', (0, 180)),
            ('PROGRESS', (60, 61)),
            ('IMPORT FAILED', 'commit 7: unsupported format'),
            ('UNKNOWN COMMAND', 'rnage 0 180'),
            ('STATS', 'written 180 in 1.02 s (176.5 fps), commits converted 181'),
            ('SCAN', (180, [3, 4, 5, 9])),
            ('SCAN', (180, [])),
            ('MISSING', [100, 140, 141, 142]),
            ('DONE', 180),
            ('INCOMPLETE', ('END', 120)),
            ('FAILED', 'picture 1281x721: width must be a multiple of 4 and >= 320, height even'),
            (None, LINES[13]),
            (None, LINES[14]),
        ]
        self.assertEqual(len(LINES), len(expected), 'one expectation per example line')
        for line, want in zip(LINES, expected):
            self.assertEqual(recorder.compositor_says(line), want, line)

    def test_logs_are_not_protocol_lines(self):
        for line in ('', '2026-12-08T12:00:00.000Z  WARN smithay::backend: something', 'fr-compositor: --video 7x7: bad size'):
            self.assertEqual(recorder.compositor_says(line), (None, line))

    def test_a_protocol_line_that_does_not_parse_is_an_error(self):
        for line in ('PROGRESS x 1', 'DONE', 'SCAN 180', 'MISSING 3-', 'RANGE 1'):
            with self.assertRaises(ValueError, msg=line):
                recorder.compositor_says(line)

    def test_the_commands_sent_are_the_ones_the_compositor_reads(self):
        S, sent = session((1920, 1080, 60))
        S.handle('/__rec/start', start_cfg(first=0, last=180))
        self.assertEqual(sent, ['range 0 180'])
        self.assertIn(sent[0], COMMANDS)
        self.assertIn('end', COMMANDS)
        self.assertIn('quit', COMMANDS)

    def test_frame_lists(self):
        self.assertEqual(recorder.frame_list('7'), [7])
        self.assertEqual(recorder.frame_list('3-5,9'), [3, 4, 5, 9])
        self.assertEqual(recorder.frame_list('0,2,4-5'), [0, 2, 4, 5])


def session(expect):
    S = recorder.Session(expect)
    sent = []
    S.native = mock.Mock(send=sent.append)
    return S, sent


def start_cfg(width=1920, height=1080, fps=60, first=0, last=180):
    return recorder.json.dumps({'width': width, 'height': height, 'fps': fps, 'first': first, 'last': last, 'frames': last - first,
                                'total': last, 't0': 0, 'gentle': 1}).encode()


@mock.patch.object(recorder, 'say', lambda *a: None)
class Page(unittest.TestCase):
    """What rec.js posts, and the replies."""

    def test_a_page_at_the_size_set_up_starts_recording(self):
        S, sent = session((1920, 1080, 60))
        self.assertEqual(S.handle('/__rec/start', start_cfg()), b'')
        self.assertTrue(S.started.is_set())
        self.assertEqual((S.total, S.cfg['fps']), (180, 60))
        self.assertEqual(sent, ['range 0 180'])

    def test_a_page_at_another_size_or_rate_is_asked_to_stop_and_then_ignored(self):
        for other in (start_cfg(width=1280, height=720), start_cfg(fps=30)):
            S, sent = session((1920, 1080, 60))
            self.assertEqual(S.handle('/__rec/start', other), b'restart')
            self.assertFalse(S.started.is_set())
            self.assertEqual(sent, [])
            self.assertEqual(S.handle('/__rec/fail', b'it broke'), b'')
            self.assertIsNone(S.error, 'the stopped page is being replaced: its posts are ignored')
            S.reset(S.wants)
            S.handle('/__rec/start', other)
            self.assertTrue(S.started.is_set())

    def test_the_page_failing_fails_the_recording(self):
        S, _ = session((1920, 1080, 60))
        S.handle('/__rec/fail', b'update() threw')
        self.assertEqual(S.error, 'page: update() threw')
        self.assertTrue(S.done.is_set())

    def test_the_pages_statistics(self):
        S, _ = session((1920, 1080, 60))
        S.handle('/__rec/done', b'{"frames": 180, "wallMs": 900}')
        self.assertEqual(S.stats['frames'], 180)
        self.assertTrue(S.page_done.is_set())
        self.assertFalse(S.done.is_set(), 'the video is done when the compositor says so')

    def test_an_unknown_endpoint_is_an_error(self):
        S, _ = session((1920, 1080, 60))
        with self.assertRaises(RuntimeError):
            S.handle('/__rec/nope', b'')


@mock.patch.object(recorder, 'say', lambda *a: None)
class CompositorLines(unittest.TestCase):
    """How the recording follows the compositor."""

    def test_a_recording_that_completes(self):
        S, _ = session((1920, 1080, 60))
        for line in ('PROGRESS 60 61', 'STATS written 180', 'SCAN 180 3-5', 'MISSING 9', 'DONE 180 frames'):
            S.compositor_line(line)
        self.assertEqual(S.frames, 180)
        self.assertEqual(S.native_result, {'stats': 'written 180', 'scan': (180, [3, 4, 5]), 'missing': [9], 'written': 180})
        self.assertTrue(S.done.is_set())
        self.assertIsNone(S.error)

    def test_failed_or_incomplete_ends_the_recording_with_the_first_reason(self):
        for line in ('FAILED writing to the encoder: Broken pipe', 'INCOMPLETE END: 120 frames written'):
            S, _ = session((1920, 1080, 60))
            S.compositor_line(line)
            S.compositor_line('FAILED something later')
            self.assertEqual(S.error, 'compositor: ' + line)
            self.assertTrue(S.done.is_set())

    def test_diagnostics_change_nothing(self):
        S, _ = session((1920, 1080, 60))
        for line in LINES[13:] + ['RANGE 0 180', 'READY fr-comp-1 (node /dev/dri/renderD128, 31 dmabuf formats, syncobj on)']:
            S.compositor_line(line)
        self.assertEqual((S.frames, S.native_result, S.error, S.done.is_set()), (0, {}, None, False))


class Repair(unittest.TestCase):
    """The arithmetic of re-recording stretches of a video and splicing them in."""

    KEYS = list(range(0, 300, 60))                    # a keyframe every second at 60 fps, 300 frames

    def test_stretches_run_from_keyframe_to_keyframe(self):
        self.assertEqual(recorder.stretches([0], self.KEYS, 300), [(0, 60)])
        self.assertEqual(recorder.stretches([59], self.KEYS, 300), [(0, 60)])
        self.assertEqual(recorder.stretches([60], self.KEYS, 300), [(60, 120)])
        self.assertEqual(recorder.stretches([5, 30, 61], self.KEYS, 300), [(0, 60), (60, 120)])
        self.assertEqual(recorder.stretches([299], self.KEYS, 300), [(240, 300)], 'the last runs to the end of the video')
        self.assertEqual(recorder.stretches([], self.KEYS, 300), [])

    def test_the_rescan_covers_each_changed_frame_and_its_neighbours(self):
        import random
        rnd = random.Random(1)
        for _ in range(2000):
            total = rnd.randint(2, 400)
            keys = sorted({0} | set(rnd.sample(range(total), rnd.randint(0, min(total, 12)))))
            for s, e in recorder.stretches(rnd.sample(range(total), rnd.randint(1, min(total, 4))), keys, total):
                k0, count, lo, hi = recorder.rescan_window(s, e, keys, total)
                self.assertIn(k0, keys, 'decoding starts at a keyframe')
                self.assertEqual((lo, hi), (max(0, s - 1), min(total - 1, e)), 'the stretch and the frame either side')
                self.assertLessEqual(k0, max(0, lo - 1))
                self.assertGreaterEqual(k0 + count - 1, min(total - 1, hi + 1), 'every frame looked at has its neighbours')
                self.assertLessEqual(k0 + count, total)

    def test_frame_times_must_be_even(self):
        self.assertIsNone(recorder.first_uneven([f'{i / 60:.6f}' for i in range(120)], 60))
        times = [f'{i / 60:.6f}' for i in range(120)]
        times[50] = f'{51 / 60:.6f}'
        self.assertEqual(recorder.first_uneven(times, 60), 50)
        times[50] = f'{50 / 60 + 0.05 / 60:.6f}'
        self.assertIsNone(recorder.first_uneven(times, 60), 'within a tenth of a frame')

    def test_a_repair_records_without_the_dropped_frame_hook(self):
        with mock.patch.dict(os.environ, FRAME_RECORDER_COMPOSITOR_ARGS='--no-scan --debug-drop 100 --node /dev/dri/renderD129'):
            self.assertEqual(recorder.repair_env()['FRAME_RECORDER_COMPOSITOR_ARGS'], '--no-scan --node /dev/dri/renderD129')

    def test_a_repair_records_with_the_same_options(self):
        p = recorder.build_parser()
        for argv in (['record', 'page.html', '-o', 'a.mp4', '--fps', '30', '--size', '1280x720', '--cq', '22', '--t0', '1.5',
                      '--chrome-flag=--enable-features=X', '--page-console', '--query', 'seed=3'],
                     ['record', 'page.html', '--fast', '--secs', '4', '--codec', 'hevc', '--no-cdn-cache'],
                     ['record', 'page.html', '--gentle', '0.5', '--scale', 'nearest', '--root', '.', '--node', '/dev/dri/renderD129']):
            a = p.parse_args(argv)
            child = p.parse_args(recorder.child_args(a, 'page.html', 'fix.mp4', 'repair 0-59', ['--frames', '0:60'])[2:])
            own = {'output': 'fix.mp4', 'name': 'repair 0-59', 'frames': '0:60', 'milestone': 0, 'progress_every': 0, 'check': 'none'}
            for k, v in vars(a).items():
                self.assertEqual(getattr(child, k), own.get(k, v), f'{k} in {argv}')


class PageQuery(unittest.TestCase):
    """Only the options given on the command line reach the page; for the rest its own (or rec.js's defaults) count."""

    def query(self, *argv):
        return recorder.page_query(recorder.build_parser().parse_args(['record', 'page.html', *argv]))

    def test_nothing_given(self):
        self.assertEqual(self.query(), ({'record': '1'}, (1920, 1080, 60)))

    def test_size_and_rate(self):
        self.assertEqual(self.query('--size', '1280X720', '--fps', '30'),
                         ({'record': '1', 'fps': '30', 'w': '1280', 'h': '720'}, (1280, 720, 30)))

    def test_pacing(self):
        self.assertEqual(self.query('--fast')[0]['gentle'], '0')
        self.assertEqual(self.query('--gentle', '0.5')[0]['gentle'], '0.5')

    def test_a_stretch_of_the_timeline(self):
        q, _ = self.query('--frames', '60:120', '--secs', '4', '--t0', '0', '--scale', 'nearest')
        self.assertEqual(q, {'record': '1', 'scale': 'nearest', 'from': '60', 'to': '120', 'secs': '4', 't0': '0'})


class StatusFiles(unittest.TestCase):
    def test_only_the_newest_and_the_running_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            dead = subprocess.Popen(['true']); dead.wait()
            runs = {f'20261208-12000{i}-1-x': 'done' for i in range(6)}
            runs['20261208-110000-1-alive'] = ('recording', os.getpid())
            runs['20261208-110000-2-dead'] = ('recording', dead.pid)
            for i, st in runs.items():
                state, pid = st if isinstance(st, tuple) else (st, 1)
                with open(os.path.join(d, i + '.json'), 'w') as f: f.write(recorder.json.dumps({'state': state, 'pid': pid}))
                open(os.path.join(d, i + '.chrome.log'), 'w').close()
            open(os.path.join(d, '20261208-100000-1-cut.json.tmp'), 'w').close()
            recorder.prune_status(d, keep=3)
            left = sorted(os.listdir(d))
            self.assertEqual(sorted({f.split('.')[0] for f in left}),
                             ['20261208-110000-1-alive', '20261208-120003-1-x', '20261208-120004-1-x', '20261208-120005-1-x'])
            self.assertEqual(len(left), 8, 'with their Chrome logs')


if __name__ == '__main__':
    unittest.main()
