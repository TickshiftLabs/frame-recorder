# frame-recorder

A frame-exact video recorder for procedural web animations: canvas, WebGL and three.js pages whose every frame is a
function of time. It records nothing in real time. It asks the page for frame 0, 1, 2 … at exact times, so the video
never drops or doubles a frame, however heavy a frame is, and a light page records faster than real time.

![Ink & Mist: an ink landscape paints itself, from mountains and a cliff to a pine, a boat, the sun, birds and a blossoming branch](examples/ink.webp)

*`examples/ink.html`: 50 seconds at 1080p and 60 fps, recorded in 6.5 s with `--fast`. Shown here at 5× speed, as an
800-pixel animated WebP.*

* **Every frame exactly once, in order.** Each frame carries its number to the recorder, so a missing or repeated frame
  is caught, not guessed at.
* **Faster than real time** on light pages: about 400 frames a second at 1080p, limited by the video encoder.
* **Nothing on screen.** Chrome runs on the recorder's own headless display, with a real GPU, so WebGL behaves exactly
  as in a visible window, and several recordings can run at once.
* **Checked afterwards.** One-frame flickers (a dropped draw call) are found and re-recorded automatically.
* **Encoded on the GPU** with NVIDIA's NVENC: AV1 by default, HEVC or H.264 on request.

It is a Linux tool for NVIDIA GPUs. See [Requirements](#requirements).

```
recorder.py ── starts ──▶ ffmpeg (NVENC) ◀── NV12, in frame order ──┐
     │                                                              │
     ├── starts ──▶ fr-compositor (compositor/, Rust + Smithay) ────┘   headless: no screen, EGL on the GPU
     │                 ▲  each frame as a GPU buffer (dmabuf) + explicit-sync fence
     └── starts ──▶ Chrome (Wayland app window, 1920x1088)
                       page.html?record=1: rec.js moves the page to t = t0 + i / fps, draws frame i,
                       and writes i into a frame-number strip in the 8 rows below the picture
```

## Requirements

* **Linux** and an **NVIDIA GPU** with NVENC. AV1 encoding needs an RTX 40-series card or newer; on older cards use
  `--codec hevc` or `--codec h264`. Chrome draws on the NVIDIA GPU too, also on a machine with another; `--node
  /dev/dri/renderDN` picks a different one (NVENC still encodes on the NVIDIA GPU).
* **Google Chrome** (`google-chrome-stable`; another Chromium build with `--browser`).
* **ffmpeg** built with NVENC (`av1_nvenc`, `hevc_nvenc`, `h264_nvenc`), and ffprobe.
* **Rust** (cargo) to build the compositor, plus `pkg-config` and libxkbcommon with its development files. The GPU's
  EGL/GLES driver is loaded at run time.
* **Python 3** (and **numpy** for `selftest`).
* Optional: `nvidia-smi` (GPU memory watchdog and GPU figures in progress lines), and ffmpeg with libvmaf for
  `tools/shrink.py`.

## Install

```sh
git clone https://github.com/TickshiftLabs/frame-recorder
cd frame-recorder/compositor && cargo build --release && cd ..
./recorder.py selftest        # records a test pattern and proves every frame arrived, once, in order
```

## Quick start

```sh
./recorder.py record examples/ink.html -o ink.mp4          # gentle: leaves the GPU room for other work
./recorder.py record examples/ink.html -o ink.mp4 --fast   # full speed, when you're away
./recorder.py status --watch                               # live view of every running recording
./recorder.py scan video.mp4 other.mp4                     # one-frame flicker check on finished videos
./recorder.py record -h                                    # every option
```

`examples/ink.html` is a 50-second Canvas 2D animation with no network access. Open it in a browser to watch it in
real time.

## Making a page recordable

The page needs a canvas, and code that moves the scene to any moment `t` and draws it. The recorder opens the page with
`?record=1`; load rec.js only then:

```js
if (new URLSearchParams(location.search).has('record'))
  import('/__rec/rec.js').then(rec => rec.record({
    canvas: renderer.domElement, duration: 50,
    update: t => update(t),            // move the scene to time t: called ONCE per frame (may step simulations)
    draw: () => composer.render(),     // paint the current state (must not change state)
  }));
```

* **`update` + `draw`** is the form for scenes with state: particles, birds stepped by `dt`, fixed-step simulations.
  `update` is called once per frame, in order. A recording that starts after frame 0 (a re-recorded stretch) first
  replays `update` for every earlier frame without drawing, so the scene arrives in the same state. Pass `pure: true` to skip that replay when the state depends on `t` alone.
* **`render(t, i)`** is the short form for scenes that are pure functions of `t`.
* Either way, the last draw must happen synchronously right before the call returns or resolves. WebGL canvases are
  cleared once the browser composites.
* **Only the canvas is recorded**, pinned to the top-left 1920×1080; the rest of the page is hidden. The page should size
  its scene to the output size in record mode (the usual pattern) and assume a devicePixelRatio of 1. A canvas that is
  not in the page (one the page composites into) is attached for the recording.
* **Size.** Render at 2× (e.g. three.js `pixelRatio` 2) and Chrome box-filters it down to the output size. For pixel
  art, pass the small canvas with `scale: 'nearest'`, and it is enlarged with hard pixel edges.
* **Options** in `record({...})`: `duration`, `t0`, `width` and `height` (default 1920×1080), `fps` (default 60),
  `gentle` (default 1, see [Gentle vs fast](#gentle-vs-fast)), `scale`. Any of them given on the command line wins for
  that run: `--secs --t0 --size --fps --gentle/--fast --scale`.
* The display and encoder are started before the page says what it records, at the command line's size and frame
  rate, else 1920×1080 and 60 fps. A page that records another size or frame rate makes the recorder start them again
  with its values: about 0.6 s more, and nothing to pass.
* **Errors.** Any uncaught page error fails the recording, with the message. `rec.log('text')` prints a line in the
  recorder's terminal.

## How it works

1. **Serving.** The page's folder is served on a free localhost port, and rec.js at `/__rec/rec.js` whatever the folder.
   Files the page loads from public CDNs are cached on disk (below).
2. **Display.** `fr-compositor` is a headless Wayland compositor on the GPU's render node. Chrome runs on it as an app
   window, so it has a real GPU-backed window (headless Chrome drops draw calls), yet nothing appears on your desktop.
3. **Pacing.** The compositor reports itself as a 1000 Hz display and answers every frame at once. Chrome then runs as
   fast as the page can draw, and holds the page back while a frame is still on its way, so each frame is shown exactly
   once. (Unthrottled with `--disable-frame-rate-limit`, Chrome drops most frames: 12 of 600 arrived.)
4. **Frame-exact.** Each frame's number is read from its strip (index + complement, so a stray frame can't pass).
   Frames are written strictly in order, repeats are dropped, and a frame that never arrives is filled with its
   predecessor, reported, and re-recorded afterwards. If frames arrive without a readable number, the compositor stops
   after 300 of them and says so.
5. **On the GPU.** Each frame is converted to NV12 (BT.709, limited range) in three passes into one texture, and read
   back through a ring of pixel buffer objects; Chrome's buffer is released when that GPU work is done.
6. **Encoding.** NVENC at constant frame rate, tagged BT.709: `--codec av1|hevc|h264` (default av1), `--cq` for quality
   (default 19), `--maxrate` for a bitrate ceiling in Mbit/s (default none), `--preset p1`…`p7` (default p4). A keyframe
   every second, so stretches can be cut and spliced without re-encoding.
7. **Safety.** A watchdog samples the browser's GPU memory every 2 s and stops it above `--gpu-mem-limit` (3000 MiB).
   The recording also stops if no frame arrives for `--stall` seconds (120) or the browser dies. Failures say why;
   incomplete videos are reported as INCOMPLETE.

### Gentle vs fast

* `--gentle k` (the default, k = 1, unless the page passes `gentle` to `record()`): after each frame, the page waits for the GPU to finish it and then idles k× as long
  as the frame took. The GPU stays around half-loaded, so the desktop stays smooth while you work. On a heavy three.js
  page: fast 102 fps with the GPU 73% busy (100% at p95); gentle 47 fps, 43%.
* `--fast`: no idling. Use it when you're away from the PC.
* The wait never reads the page's canvas back (`gpuSync` in rec.js). `getImageData` on a GPU-drawn 2D canvas makes
  Chrome move that canvas to the CPU for good (measured: 1 ms → 60 ms a frame), and `readPixels` on the page's own
  WebGL context can wait on Chrome's display rhythm. So a WebGL2 canvas gets a fence in its own command stream, and a 2D
  canvas is copied on the GPU into rec.js's own context, where one pixel is read.
* Light pages are limited by the encoder, so gentle barely changes their GPU load.

## Checking frames

Each frame is rendered once while recording. Then, by default (`--check after`):

1. The compositor has already made a 160×90 thumbnail of every frame it handed to the encoder, and flags **one-frame
   flickers**: a frame unlike both neighbours while the neighbours agree, the signature of a dropped draw call. It
   checks what was drawn, before encoding, without decoding the file (0.35–0.47 ms per frame, alongside the encoder).
2. For each flagged or missing frame, only the keyframe-aligned stretch around it (about a second) is recorded again,
   the same way, and spliced in with stream copies: the join reads the original file between exact keyframe
   timestamps, and every frame's time is checked afterwards. Then the re-recorded stretch and the frame on either side
   of it are scanned again; nothing else in the file is decoded.
3. A frame still flagged after that is part of the animation, not a glitch (the re-recording drew the same picture),
   and is reported as such.

* `--check file` scans the finished file instead, decoding it frame by frame (on the GPU with NVDEC where ffmpeg can,
  else on the CPU): 2.4–3.3 s for 30 s of 1080p. `recorder.py scan` does the same for any video.
* `--check none` skips the check; add `--scan` to only report flickers.
* There is one definition of a flicker, in `compositor/src/flicker.rs`: the compositor applies it to the frames it
  records, and file scans stream a video's decoded luma through the same code (`fr-compositor --scan-luma`).
* `selftest --glitch 150` blanks frame 150 to test this: the check finds exactly that frame, re-records frames 120–179,
  and the result passes the frame-order test.
* **Measured** on seven pages (WebGL2, Canvas 2D and five three.js scenes, two of them stateful), each with frame 1530
  of 1,800 dropped to force a repair: the re-recorded second matched a clean recording at 45–62 dB PSNR on average
  (the same as the earlier repair method, which drew every frame twice, to within 0.2 dB), every frame kept its time,
  and a repair took 1.9–3.7 s.

## Progress and status

Every recording reports progress three ways:

* **Milestones.** A `MILESTONE 30% · frame 900/3000 · 14.2 fps · ETA 2m35s · GPU 25% 880 MiB` line each time another
  `--milestone` percent is done (default 10). These are easy to watch for from another program.
* **Progress line.** Every `--progress-every` seconds (default 5):
  `██████░░░░░░░░░░░░░░  31.4%  frame 942/3000  14.1 fps  ETA 2m26s  GPU 25% 880 MiB`.
* **Status file.** `~/.cache/frame-recorder/runs/<id>.json` is rewritten atomically about twice a second. It holds the
  state (`starting` → `recording` → `finishing` → `done`/`failed`), frames/total, percent, current and average fps, ETA,
  GPU load and memory, any error, and a result summary at the end. The newest 200 are kept (and any of a recording still
  running); older ones are deleted at the end of each recording.

`recorder.py status` reads those files: it shows running recordings plus the most recent finished ones, with progress
bars, and notices recordings whose process died. Use `--watch` for a live view, `--json` for programs, and `--clean` to
delete finished entries. Several recordings can run at once; each gets its own display, port and status file.

## Start-up, diagnostics and the CDN cache

The recorder drives Chrome over the DevTools protocol, through a private pipe rather than a network port. It opens a
blank page, attaches, and only then navigates to the page, so it sees everything from the first request on.

* **Console.** The page's console errors and uncaught exceptions are printed as `page console …` lines.
  `--page-console` prints all of its output.
* **CDN cache.** Files the page loads from jsdelivr, unpkg, cdnjs, esm.sh or skypack (three.js and its add-ons) are
  served from `~/.cache/frame-recorder/cdn`. Each file is downloaded once, with a 20 s timeout and retries; after that
  recordings need no network. `--no-cdn-cache` turns this off. Cached files never expire, so a recording and any later
  repair of it use the same library; delete the folder to fetch fresh copies.
* **Start-up timeout.** If the page has not started recording within `--start-timeout` seconds (default 60), the
  recorder prints a diagnosis and relaunches a fresh browser, up to `--start-retries` times (default 1). The diagnosis
  covers the requests the page made to the recorder, network requests still pending or failed, CDN errors, the last
  console messages, and errors from Chrome's own log. Chrome's log is kept next to the status file when a run fails.

**Troubleshooting**

* **No frames arrive.** Usually a browser switch stopped Chrome sending GPU buffers; see the Chrome log. `Vulkan` in
  `--enable-features` does this.
* **Wrong GPU.** The compositor uses `/dev/dri/renderD128`. On a machine with two GPUs, pick the NVIDIA one with
  `FRAME_RECORDER_COMPOSITOR_ARGS="--node /dev/dri/renderD129"`.

## Speed

Measured with an RTX 5070 Ti, 3,000 frames at 1080p60, `--fast`, AV1 with no ceiling (the default):

| Page | Frames/s while recording | What sets the pace |
|---|---|---|
| WebGL2 watercolour, light | 411–421 | the encoder |
| three.js folding paper map, light | 437–439 | the encoder |
| three.js underwater scene, light | 426–435 | the encoder |
| three.js claymation scene, heavy | 158–160 | the page's own drawing |
| three.js origami, heavy | 98–99 | the page's own drawing |

* **The encoder alone** (frames from memory, 1080p / 4K, frames a second): AV1 p4 520 / 138; HEVC p4 502 / 135; H.264
  p4 573 / 145, p7 282 / 73, p1 799 / 185. H.264 with a 20 Mbit/s ceiling records about a tenth faster than uncapped AV1
  on light pages, and the same on heavy ones.
* **Presets.** p4 (the default) encodes about 1.7× faster than p7 for 0.03–0.10 dB less PSNR at the same file size.
* **Fixed cost per recording:** about 1.1 s (Chrome start-up 0.3 s, the page until its first frame about 0.5 s).

## Smaller files

The recorder's default is the best recording it makes: AV1 with no bitrate ceiling. `tools/shrink.py` then suggests,
for one page, the smallest ceiling at which the recording still looks like that uncapped one, and saves it beside it:

```sh
./recorder.py record page.html -o page.mp4      # uncapped
tools/shrink.py page.html                       # optional: writes page-small.mp4
tools/shrink.py page.html --ceiling 8           # no search: the ceiling you chose by eye
tools/shrink.py page.html -- --fast --query night=1    # after --: options for recorder.py, as the uncapped recording had
```

To keep the plain name for the small video (a site that plays `page.mp4`), record the uncapped one as
`page-uncapped.mp4`: the tool finds it and writes `page.mp4`.

* It records the page again at ceilings from a ladder (3, 5, 8, 12, 16, 20 Mbit/s). It does not convert the uncapped
  file: converting loses quality a second time, and a trial of that came out visibly soft.
* Each candidate is scored against the uncapped recording with VMAF (every 4th frame, on the CPU). The ladder is
  searched by halving, so it takes about three recordings and three scorings: about 2 minutes for a 50-second page
  that records at full speed.
* A candidate passes with an average of at least 95 and at least 85 on its worst 1% of frames (`--target`, `--floor`).
  If no ceiling passes, nothing is written.
* The page must draw the same frames every time, or every candidate scores low.

**The score is a suggestion, not a verdict.** 37 animations (1080p60, 50 to 80 s) were judged by eye, side by side with
their uncapped recordings, and the score was wrong both ways:

| Animation | Ceiling accepted by eye | Its score (average / worst 1%) | What the pass mark alone would do |
|---|---|---|---|
| a flock of thousands of birds | 8 Mbit/s | 84.7 / 58.1 | 30 Mbit/s |
| an ordered dither over the frame | 8 | 91.5 / 57.9 | 30 |
| a print grain over the frame | 8 | 93.8 / 89.5 | 30 |
| a watercolour landscape | 3 | 91.9 / 75.0 | 5 |
| dark water with smooth gradients | 5 | 95.9 / 89.5 | 5; but 3 Mbit/s scores 94.8 / 84.6 and bands visibly |

So look at the result: the tool prints a link that opens both videos in `tools/sidebyside.html` (`H` shows where they
differ), and `--ceiling` records what you decided. Busy detail in a small part of the picture lowers the score far more
than it shows; banding in dark gradients shows far more than it lowers the score.

Across those 37 animations the accepted files were 76% smaller than uncapped (1.85 GB against 7.7 GB). Most needed 5
or 8 Mbit/s. A fine grain over the whole frame that changes many times a second is most of the data (26 MB without
the grain, 359 MB with it) and is softened at any ceiling up to 20 Mbit/s. 10-bit encoding removes the banding in dark
gradients at the same size, but showed a black picture in Brave on Linux with an NVIDIA card, so recordings stay 8-bit.

## Comparing two videos

`tools/sidebyside.html` plays two videos side by side, locked together frame for frame. Open it straight from disk and
drop a video on each side, or name them in the address: `sidebyside.html?a=/path/one.mp4&b=/path/two.mp4`.

* **Controls:** play/pause, speed (0.1× to 4×), step one frame back or forward, a scrubber, and loop.
* **Heatmap** (the checkbox, or `H`): side B shows where the two videos differ on the frame in view, from black (the
  same) through blue and red to white. The difference is blurred slightly and multiplied by the gain (4× to 64×; at 16×
  a difference of 16 levels out of 255 is white). It is a plain pixel difference, not a model of what the eye notices,
  so it shows where to look, not how bad it looks. Small differences in dark areas, such as banding, need a high gain.
* **Keys:** <kbd>Space</kbd>, <kbd>←</kbd>/<kbd>→</kbd> (<kbd>Shift</kbd> for 10 frames), <kbd>[</kbd>/<kbd>]</kbd> for
  speed, <kbd>Home</kbd>/<kbd>End</kbd>.
* **Zoom:** scroll over either video to zoom both into the same spot (up to 16×), drag to pan, <kbd>Z</kbd> steps
  1×/2×/4×/8×, <kbd>0</kbd> fits. From 2× the pixels are shown as hard squares.
* **Sync:** each video's badge shows the frame it is actually displaying, from `requestVideoFrameCallback`. Video A is
  the clock; B's speed is nudged to remove drift.
* **URL parameters:** `?a=…&b=…&la=label&lb=label&fps=60&frame=1500&heat&gain=16`.

## Profiling a slow page

* `recorder.py record PAGE --js-profile out.cpuprofile` saves the page's JavaScript CPU profile (V8's sampling profiler
  over DevTools, 0.2 ms interval). `tools/jsprofile.py out.cpuprofile --frames N` lists self and total time per
  function, per frame; the file also opens in Chrome DevTools' Performance panel.
* `--profile` prints a timeline of start-up and shutdown and Chrome's CPU per frame by process. A busy GPU process with
  an idle renderer and an idle GPU means Chrome is doing work on the page's behalf, typically a texture upload.
* `tools/measure.py PAGE.html [recorder options]` records a page and samples the machine every 0.2 s, split by phase
  (idle, start-up, recording, check): CPU, GPU, NVENC load, GPU memory, power and temperature, CPU seconds per process,
  compared with the previous run of the same page. Results go to `~/.cache/frame-recorder/measurements/`.
  `tools/measure.py -- command …` measures any other command.

**A three.js pitfall found this way: a 2D canvas uploaded to an sRGB texture every frame is very slow.** three.js r160
gives a `CanvasTexture` with `colorSpace = SRGBColorSpace` the format SRGB8_ALPHA8, and Chrome has no fast copy from a
canvas into that format: a 2048×2048 canvas ran at 20.6 fps (47 ms per frame in Chrome's GPU process), and 148 fps with
the same upload into a plain RGBA8 texture. `NoColorSpace` alone changes the colours (the texture is then read as
linear), so a fix has to decode sRGB itself or copy on the GPU into the sRGB texture.

## For developers

* Tests without a GPU: `cargo test --release` in `compositor/` (the flicker rule, frame ordering and the protocol) and
  `python3 -m unittest discover tests` (how recorder.py follows the compositor and the page, and the repair arithmetic).
* recorder.py and the compositor talk through `compositor/src/protocol.rs`: the commands, every line it prints, and the
  frame-number strip rec.js draws. `tests/protocol.txt` has an example of each, which both test suites check.
* `recorder.py selftest` is the end-to-end test: `--fast`, `--glitch F` (a flicker to repair), `--api ud` (the
  update + draw form).
* `FRAME_RECORDER_COMPOSITOR_ARGS="--debug-drop 100"` makes the compositor throw away frame 100, to test the
  missing-frame path; `--no-scan` turns its flicker scan off. `fr-compositor --help` lists its options.
* `FRAME_RECORDER_ENCODER_ARGS` appends arguments to the ffmpeg command line.
* `--debug-sink null` records with nothing written, which shows the speed of everything but the encoder.
* **History.** The recorder's first design copied each frame out of the page (WebGL2 readback, NV12 on the GPU, a Web
  Worker sending it over HTTP) from Chrome on a private `kwin_wayland --virtual` display, and could draw every frame
  twice and compare. The compositor replaced it: about twice as fast, at a quarter of Chrome's CPU per frame, and the
  render-twice check never found a dropped draw call on a real GPU-backed window in over 50,000 frames.

## Ruled out

* **Encoding inside Chrome (WebCodecs).** With NVIDIA on Linux it is CPU-only: NVIDIA's VA-API driver has no encode
  entry points, and no Chrome flag changes that.
* **Running pages without a browser.** It would mean rebuilding V8, ANGLE, Skia and the DOM, for the same GPU cost and
  a less faithful picture.
* **Handing frames to NVENC on the GPU** instead of through memory: measured with the encoder alone, 285 fps against
  281 at preset p7. The preset is the limit, not the copy.
* **Several browsers at once,** each recording a slice of the timeline, joined without re-encoding. One recording
  already keeps the GPU busy (82–84%), so more browsers only made it slower: 20.0, 20.4 and 20.7 s for a 30-second
  three.js scene with 1, 2 and 3 browsers; 12.1, 12.9 and 13.7 s for another.

## License

MIT. See [LICENSE](LICENSE).
