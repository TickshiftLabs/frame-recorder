// frame-recorder · rec.js — the in-page half of the recorder (see README.md).
//
// A page opts in only in record mode:
//   if (new URLSearchParams(location.search).has('record'))
//     import('/__rec/rec.js').then(rec => rec.record({ canvas, update, draw, duration: 50 }));
//
// record() drives the page's clock. For every frame i it moves the scene to t = t0 + i / fps, draws it in its own
// animation frame, and writes i into a strip under the picture. Nothing is copied out of the page: Chrome hands every
// window update to frame-recorder's compositor as a GPU buffer, which reads the frame number from the strip, converts
// the frame to NV12 and feeds the encoder. The compositor reports the window as a very fast display and Chrome holds the
// page back while a frame is still on its way, so every frame is shown exactly once.

const Q = new URLSearchParams(location.search);
const qnum = (key, fallback) => (Q.has(key) && Q.get(key) !== '' ? Number(Q.get(key)) : fallback);

async function post(path, body) {
  const r = await fetch('/__rec/' + path, { method: 'POST', body });
  if (!r.ok) throw new Error(`recorder rejected /__rec/${path.split('?')[0]} (HTTP ${r.status})`);
  return r.text();
}
/** Print a line in the recorder's terminal. */
export function log(msg) { return post('log', String(msg)).catch(() => {}); }

addEventListener('error', e => { post('fail', `page error: ${e.message} (${e.filename}:${e.lineno})`).catch(() => {}); });
addEventListener('unhandledrejection', e => { post('fail', `unhandled promise rejection: ${e.reason?.stack || e.reason}`).catch(() => {}); });

/**
 * Record the page. Options (each can be overridden from the URL, which recorder.py does for every option given on its
 * command line):
 *   canvas    the canvas to record (WebGL, WebGPU or 2D, any size), or a function returning it   (required)
 *   update + draw   the pair for scenes with state: update(t, i) moves the scene to time t and is called ONCE per frame,
 *             in order (it may step simulations, birds, particles); draw(t, i) paints the current state onto the canvas.
 *             A recording that starts after frame 0 (a re-recorded stretch) first replays update() for
 *             every earlier frame, without drawing, so the scene arrives in the same state.
 *   render    (t, i): the short form for scenes that are pure functions of t. With either form the last draw must happen
 *             synchronously before the call returns/resolves (WebGL canvases are cleared once the browser composites).
 *   duration  seconds to record (&secs=)        t0       start time, default 0 (&t0=)
 *   width/height  output size, default 1920x1080 (&w= &h=)      fps   frames per second, default 60 (&fps=)
 *   gentle    rest k x each frame's drawing time, so the desktop stays smooth; default 1, 0 = full speed (&gentle=)
 *   scale     'box' (default: averages, for supersampled canvases) or 'nearest' (hard pixels, for pixel art) (&scale=)
 *   pure      true: update() needs no replay before a later start (its state depends on t alone)
 * The page must size its scene to the output size (as the record-mode pattern does), not to the window, which is 8 px
 * taller.
 */
export async function record(o) {
  try { return await run(o); }
  catch (e) { await post('fail', String(e?.stack || e)).catch(() => {}); throw e; }
}

async function run(o) {
  const fps = qnum('fps', o.fps ?? 60), secs = qnum('secs', o.duration), t0 = qnum('t0', o.t0 ?? 0);
  if (!(secs > 0)) throw new Error('rec.js: no duration (pass duration to record() or &secs= in the URL)');
  const W = qnum('w', o.width ?? 1920), H = qnum('h', o.height ?? Math.round(W * 9 / 16)), total = Math.round(secs * fps);
  // a range (&from=&to=) records only frames [first, last), with their global indices: how the recorder re-records a
  // single second to repair it
  const first = Math.max(0, qnum('from', 0)), last = Math.min(total, qnum('to', total)), frames = last - first;
  if (frames <= 0) throw new Error(`rec.js: empty frame range ${first}-${last}`);
  const warmup = Q.get('warmup') || (o.pure ? 'none' : 'replay');   // stateful scenes replay update() up to `first`
  const gentle = qnum('gentle', o.gentle ?? 1);
  const scale = Q.get('scale') || o.scale || 'box';
  if (scale !== 'box' && scale !== 'nearest') throw new Error(`rec.js: scale must be 'box' or 'nearest', not '${scale}'`);
  if (o.update ? typeof o.draw !== 'function' : typeof o.render !== 'function') throw new Error('rec.js: pass render(t, i), or update(t, i) together with draw(t, i)');
  const source = typeof o.canvas === 'function' ? o.canvas : () => o.canvas;
  return present(o, { fps, secs, t0, W, H, total, first, last, frames, warmup, gentle, scale, source });
}

// The window is W x (H + STRIP_ROWS): the canvas is pinned to the top-left W x H, and a strip of STRIP_BITS blocks below
// it (white = 1) carries the frame number (20 bits) and its complement, so the compositor knows which frame each update
// holds. The layout is fr-compositor's (compositor/src/protocol.rs), whose tests check this line matches it.
const STRIP_ROWS = 8, STRIP_BITS = 40, STRIP_BLOCK = 8;
/** yield to the event loop without timer clamping (setTimeout(0) is held to 4 ms after a few nested calls) */
const nextTask = (() => {
  const ch = new MessageChannel(), waiting = [];
  ch.port1.onmessage = () => waiting.shift()?.();
  return () => new Promise(res => { waiting.push(res); ch.port2.postMessage(0); });
})();

/** An async function that resolves once the GPU has finished drawing `cv`, for gentle pacing. It never reads `cv` back:
 *  - getImageData on an accelerated 2D canvas makes Chrome move that canvas to the CPU for good (measured on a 2D page:
 *    1 -> 60 ms a frame);
 *  - readPixels on the page's WebGL context can wait on Chrome's display rhythm instead (a WebGL page: 16.7 ms a frame);
 *  - copying a WebGL canvas into another context can be slower still (the same page: 48 ms a frame).
 * So: a WebGL2 canvas gets a fence in its own command stream (nothing is read); a 2D canvas is copied on the GPU into a
 * texture of our own WebGL2 context, and one pixel of that copy is read; a WebGL1 canvas
 * falls back to a 1-pixel read of its own. Call it after the first frame, when the page has surely made its context
 * (getContext with another type then returns null instead of making one). */
function gpuSync(cv) {
  let g2 = null, g1 = null;
  try { g2 = cv.getContext('webgl2'); } catch {}
  if (g2) return async () => {
    const f = g2.fenceSync(g2.SYNC_GPU_COMMANDS_COMPLETE, 0); g2.flush();
    if (!f) return;
    const until = performance.now() + 2000;          // its status only changes between tasks, so poll across tasks
    while (g2.clientWaitSync(f, 0, 0) === g2.TIMEOUT_EXPIRED && performance.now() < until) await nextTask();
    g2.deleteSync(f);
  };
  try { g1 = cv.getContext('webgl') || cv.getContext('experimental-webgl'); } catch {}
  if (g1) { const px = new Uint8Array(4); return async () => { try { g1.readPixels(0, 0, 1, 1, g1.RGBA, g1.UNSIGNED_BYTE, px); } catch {} }; }
  let gl = null;
  try { gl = new OffscreenCanvas(1, 1).getContext('webgl2', { antialias: false, depth: false, stencil: false }); } catch {}
  if (!gl) return async () => {};
  const tex = gl.createTexture(), fb = gl.createFramebuffer(), px = new Uint8Array(4);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  return async () => {
    try {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, cv);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    } catch {}
  };
}

async function present(o, c) {
  const { fps, t0, W, H, first, last, frames, warmup, gentle } = c;
  // Tell the recorder what is about to be recorded, first. Its display and encoder were set up before the page said
  // anything: if they have another size or frame rate, it starts again with these values and this copy of the page stops.
  const reply = await post('start', JSON.stringify({ width: W, height: H, fps, frames, first, last, total: c.total, t0,
                                                     gentle, scale: c.scale,
                                                     warmup: first > 0 && o.update ? warmup : 'none', api: o.update ? 'update+draw' : 'render' }));
  if (reply === 'restart') return new Promise(() => {});
  if (devicePixelRatio !== 1) throw new Error(`rec.js needs devicePixelRatio 1, not ${devicePixelRatio}`);
  if (innerWidth < W || innerHeight < H + STRIP_ROWS) throw new Error(`rec.js: the window is ${innerWidth}x${innerHeight}, it must be at least ${W}x${H + STRIP_ROWS}`);
  const canvas = c.source();
  const pin = (el, css) => { for (const [k, v] of Object.entries(css)) el.style.setProperty(k, v, 'important'); };
  // only the canvas is recorded, at the top-left W x H; everything else is hidden.
  // The page's own CSS must not move or alter it (e.g. a page that styles every canvas with translate(-50%,-50%)), nor
  // the frame-number strip, so both get a full reset, and so do their ancestors for what would change their pixels.
  const plain = { margin: '0', padding: '0', border: '0', 'max-width': 'none', 'max-height': 'none', 'min-width': '0', 'min-height': '0',
                  transform: 'none', translate: 'none', rotate: 'none', scale: 'none', filter: 'none', opacity: '1', 'mix-blend-mode': 'normal',
                  'clip-path': 'none', mask: 'none', outline: '0', 'box-shadow': 'none', visibility: 'visible' };
  const untouched = { transform: 'none', translate: 'none', rotate: 'none', scale: 'none', filter: 'none', 'backdrop-filter': 'none',
                      opacity: '1', 'mix-blend-mode': 'normal', 'clip-path': 'none', mask: 'none', perspective: 'none', contain: 'none',
                      'will-change': 'auto' };
  document.documentElement.style.visibility = 'hidden';
  if (!canvas.isConnected) document.body.appendChild(canvas);   // e.g. a page that composites into a canvas it never shows
  pin(canvas, { ...plain, position: 'fixed', left: '0px', top: '0px', width: W + 'px', height: H + 'px',
                'z-index': '2147483646', background: '#000', 'image-rendering': c.scale === 'nearest' ? 'pixelated' : 'auto' });
  const strip = document.createElement('canvas'); strip.width = STRIP_BITS * STRIP_BLOCK; strip.height = STRIP_ROWS;
  pin(strip, { ...plain, position: 'fixed', left: '0px', top: H + 'px', width: STRIP_BITS * STRIP_BLOCK + 'px', height: STRIP_ROWS + 'px',
               'z-index': '2147483647', 'image-rendering': 'pixelated' });
  document.body.appendChild(strip);
  for (const el of new Set([canvas, strip])) for (let a = el.parentElement; a; a = a.parentElement) pin(a, untouched);
  for (const [el, x, y, w, h, what] of [[canvas, 0, 0, W, H, 'the canvas'], [strip, 0, H, STRIP_BITS * STRIP_BLOCK, STRIP_ROWS, 'the frame-number strip']]) {
    const r = el.getBoundingClientRect();
    if (r.left !== x || r.top !== y || r.width !== w || r.height !== h)
      throw new Error(`rec.js: could not place ${what} at ${x},${y} ${w}x${h} (it is at ${r.left},${r.top} ${r.width}x${r.height})`);
  }
  const sx = strip.getContext('2d', { alpha: false });
  const mark = i => {                                  // all black (no valid number) until the first frame
    const lo = (~i) & 0xFFFFF;
    for (let b = 0; b < STRIP_BITS; b++) {
      const bit = b < 20 ? (i >> (19 - b)) & 1 : (lo >> (39 - b)) & 1;
      sx.fillStyle = bit ? '#fff' : '#000'; sx.fillRect(b * STRIP_BLOCK, 0, STRIP_BLOCK, STRIP_ROWS);
    }
  };
  const ms = { warmup: 0, update: 0, render: 0, gentle: 0 };
  const call = async (key, f, t, i) => { const a = performance.now(); const res = f(t, i); if (res && typeof res.then === 'function') await res; ms[key] += performance.now() - a; };
  const nextFrame = () => new Promise(res => requestAnimationFrame(res));
  if (first > 0 && o.update && warmup === 'replay') {
    const a = performance.now();
    for (let j = 0; j < first; j++) { const res = o.update(t0 + j / fps, j); if (res && typeof res.then === 'function') await res; }
    ms.warmup = performance.now() - a;
  }
  const wall0 = performance.now();
  let sync = null;
  for (let i = first; i < last; i++) {
    await nextFrame();                                 // one frame per animation frame: draw, mark, and let Chrome show it
    const t = t0 + i / fps, f0 = performance.now();
    if (o.update) { await call('update', o.update, t, i); await call('render', o.draw, t, i); }
    else await call('render', o.render, t, i);
    mark(i);                                           // after the drawing, so a frame carrying number i shows frame i
    // gentle: Chrome lets the page run a frame ahead of the GPU, so resting after the drawing calls alone leaves the GPU
    // busy with earlier work (measured: no change in load). Wait for the GPU to finish this frame first (gpuSync: a
    // copy on the GPU, never a read of the page's canvas), then rest k x the whole frame, so the GPU really idles.
    if (gentle > 0) {
      sync ??= gpuSync(canvas);
      await sync();
      const rest = (performance.now() - f0) * gentle;
      ms.gentle += rest; await new Promise(res => setTimeout(res, rest));
    }
  }
  await nextFrame(); await nextFrame();                // the last frame is on its way to the compositor
  const st = { frames, first, last, total: c.total, width: W, height: H,
               wallMs: performance.now() - wall0, warmupMs: Math.round(ms.warmup), ms };
  for (const k in ms) ms[k] = +(ms[k] / Math.max(1, frames)).toFixed(3);
  await post('done', JSON.stringify(st));
  return st;
}
