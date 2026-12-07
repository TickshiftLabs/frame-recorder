// frame-recorder · rec.js — the in-page half of the recorder (see README.md).
//
// A page opts in only in record mode:
//   if (new URLSearchParams(location.search).has('record'))
//     import('/__rec/rec.js').then(rec => rec.record({ canvas, update, draw, duration: 50 }));
//
// record() drives the page's clock. For every frame i it moves the scene to t = t0 + i / fps and draws it.
//
// With the native backend (the default) the canvas is shown to frame-recorder's compositor with the frame number in a
// strip under it, one frame per animation frame (present(), below).
//
// With the page backend (--backend page) it copies the canvas into its own WebGL2 context, and:
//   - checks the frame by drawing it twice and comparing thumbnails ON THE GPU; only a 32 KB result is read back,
//     asynchronously, while the CPU already queues the next draw
//   - box-filters to the output size and converts to NV12 (YUV 4:2:0, BT.709, limited range) on the GPU, so each
//     frame is 3.1 MB instead of 8.3 MB of RGBA and ffmpeg hands it straight to NVENC
//   - reads frames back through pixel buffer objects + fences, and gives them to a Web Worker by transfer (no copy),
//     which does the HTTP sends, so the page's main thread never waits on the network.

const Q = new URLSearchParams(location.search);
const qnum = (key, fallback) => (Q.has(key) && Q.get(key) !== '' ? Number(Q.get(key)) : fallback);

async function post(path, body) {
  const r = await fetch('/__rec/' + path, { method: 'POST', body });
  if (!r.ok) throw new Error(`recorder rejected /__rec/${path.split('?')[0]} (HTTP ${r.status})`);
}
/** Print a line in the recorder's terminal. */
export function log(msg) { return post('log', String(msg)).catch(() => {}); }

addEventListener('error', e => { post('fail', `page error: ${e.message} (${e.filename}:${e.lineno})`).catch(() => {}); });
addEventListener('unhandledrejection', e => { post('fail', `unhandled promise rejection: ${e.reason?.stack || e.reason}`).catch(() => {}); });

const VS = `#version 300 es
void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2. - 1., 0., 1.); }`;
// Scaling. Box (mode 0): every output pixel is the average of its footprint in the source. A bilinear tap on the corner
// shared by four texels averages exactly those four, so taps x taps samples cover a (2 taps)^2 footprint; for the usual
// 2x supersample a single tap is exact. Nearest (mode 1): each output pixel takes the one source pixel under its
// centre (pixel art). Row 0 is the top of the image everywhere, which is also what readPixels returns first.
const FS_SCALE = `#version 300 es
precision highp float;
uniform sampler2D src; uniform vec2 srcSize, dstSize; uniform ivec2 taps; uniform int mode;
out vec4 o;
void main() {
  vec2 s = srcSize / dstSize;
  if (mode == 1) { o = texelFetch(src, ivec2(min(floor(gl_FragCoord.xy * s), srcSize - 1.)), 0); return; }
  vec2 base = (gl_FragCoord.xy - .5) * s, step = s / vec2(taps);
  vec4 acc = vec4(0.);
  for (int j = 0; j < 8; j++) { if (j >= taps.y) break;
    for (int i = 0; i < 8; i++) { if (i >= taps.x) break;
      acc += texture(src, (base + (vec2(i, j) + .5) * step) / srcSize); } }
  o = acc / float(taps.x * taps.y);
}`;
// The render-twice check on the GPU: each output texel covers 4 neighbouring thumbnail pixels; a channel is 1 when that
// pixel's |dR|+|dG|+|dB| (0-255 scale) is above the tolerance.
const FS_DIFF = `#version 300 es
precision highp float;
uniform sampler2D a, b; uniform float tol; uniform int tw; out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy); vec4 r = vec4(0.);
  for (int k = 0; k < 4; k++) {
    ivec2 q = ivec2(p.x * 4 + k, p.y);
    if (q.x < tw) { vec3 e = abs(texelFetch(a, q, 0).rgb - texelFetch(b, q, 0).rgb) * 255.; r[k] = step(tol + .5, e.r + e.g + e.b); }
  }
  o = r;
}`;
// RGBA -> NV12 (BT.709, limited range, like ffmpeg's out_color_matrix=bt709:out_range=tv). Plane 0 packs 4 luma bytes
// per texel (a W/4 x H target); plane 1 packs U0 V0 U1 V1 (two chroma samples, each the mean of a 2x2 block) per texel
// (a W/4 x H/2 target). Read back as RGBA bytes, the two targets are exactly the NV12 layout ffmpeg expects.
const FS_NV12 = `#version 300 es
precision highp float;
uniform sampler2D img; uniform int plane; out vec4 o;
const vec3 KY = vec3(.2126, .7152, .0722), KU = vec3(-.114572, -.385428, .5), KV = vec3(.5, -.454153, -.045847);
float luma(ivec2 q) { return (16. + 219. * dot(texelFetch(img, q, 0).rgb, KY)) / 255.; }
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  if (plane == 0) { int x = p.x * 4; o = vec4(luma(ivec2(x, p.y)), luma(ivec2(x + 1, p.y)), luma(ivec2(x + 2, p.y)), luma(ivec2(x + 3, p.y))); return; }
  vec4 r;
  for (int k = 0; k < 2; k++) {
    ivec2 q = ivec2((p.x * 2 + k) * 2, p.y * 2);
    vec3 c = .25 * (texelFetch(img, q, 0).rgb + texelFetch(img, q + ivec2(1, 0), 0).rgb + texelFetch(img, q + ivec2(0, 1), 0).rgb + texelFetch(img, q + ivec2(1, 1), 0).rgb);
    r[k * 2] = (128. + 224. * dot(c, KU)) / 255.; r[k * 2 + 1] = (128. + 224. * dot(c, KV)) / 255.;
  }
  o = r;
}`;

// The sender: frames arrive by transfer, are POSTed, and the buffer is transferred back for reuse.
const WORKER = `
let base = '';
onmessage = async e => {
  const m = e.data;
  if (m.base) { base = m.base; return; }
  const t0 = performance.now();
  try {
    const r = await fetch(base + '/__rec/frame?i=' + m.i, { method: 'POST', body: m.buf });
    if (!r.ok) throw new Error('recorder rejected frame ' + m.i + ' (HTTP ' + r.status + ')');
    postMessage({ i: m.i, buf: m.buf, ms: performance.now() - t0 }, [m.buf]);
  } catch (err) { postMessage({ i: m.i, buf: m.buf, error: String(err) }, [m.buf]); }
};`;

function makeGL() {
  const gl = new OffscreenCanvas(16, 16).getContext('webgl2', { alpha: true, premultipliedAlpha: false, antialias: false, depth: false, stencil: false });
  if (!gl) throw new Error('rec.js needs WebGL2');
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  const prog = fs => {
    const p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = new Proxy({}, { get: (c, n) => c[n] ??= gl.getUniformLocation(p, n) });
    return { p, u };
  };
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  return { gl, vao: gl.createVertexArray(), scale: prog(FS_SCALE), diff: prog(FS_DIFF), nv12: prog(FS_NV12) };
}

/**
 * Record the page. Options (most can be overridden from the URL by recorder.py):
 *   canvas    the canvas to capture (WebGL or 2D, any size), or a function returning it   (required)
 *   update + draw   the preferred pair: update(t, i) moves the scene to time t and is called ONCE per frame (it may
 *             advance simulations, birds, particles); draw(t, i) paints the current state onto the canvas and is called
 *             once per render pass, so it must not change any state.
 *   render    (t, i): the simple alternative when advancing to t twice is harmless (pure functions of t): it is called
 *             on every pass. With either form the last draw must happen synchronously before the call returns/resolves
 *             (WebGL canvases are cleared once the browser composites).
 *   duration  seconds to record (&secs=)        fps      frames per second, default 60 (&fps=)
 *   t0        start time, default 0 (&t0=)      width/height  output size, default 1920x1080 (&w= &h=)
 *   scale     'box' (default: averages, for supersampled canvases) or 'nearest' (hard pixels, for pixel art) (&scale=)
 *   verify    'every' (default), 'off' or N: render twice and compare a thumbnail, re-render until two agree (&verify=)
 *   tolerance per-pixel RGB difference (sum of |dR|+|dG|+|dB|) still counted as "the same", default 24 (&tol=)
 *   tolerancePixels  how many thumbnail pixels may exceed that and the renders still agree, default 0 (&tolpx=)
 *   gentle    k >= 0: after each frame, idle k x as long as the frame took, to leave the GPU to others (&gentle=)
 * With &present=1 (recorder.py --backend native) frames are shown instead of copied out: see present() below. The page
 * must then size its scene to the output size (as the record-mode pattern does), not to the window, which is 8 px taller.
 */
export async function record(o) {
  try { return await run(o); }
  catch (e) { await post('fail', String(e?.stack || e)).catch(() => {}); throw e; }
}

async function run(o) {
  const fps = qnum('fps', o.fps ?? 60), secs = qnum('secs', o.duration), t0 = qnum('t0', o.t0 ?? 0);
  if (!(secs > 0)) throw new Error('rec.js: no duration (pass duration to record() or &secs= in the URL)');
  const W = qnum('w', o.width ?? 1920), H = qnum('h', o.height ?? Math.round(W * 9 / 16)), total = Math.round(secs * fps);
  // parallel recording: browser `chunk` of `chunks` records only its slice [first, last) of the frames, with global indices
  const chunks = Math.max(1, qnum('chunks', 1)), chunk = qnum('chunk', 0);
  // an explicit range (&from=&to=) wins: that is how the recorder re-records a single second to repair it
  const first = Q.has('from') ? Math.max(0, qnum('from', 0)) : Math.floor(chunk * total / chunks);
  const last = Q.has('from') ? Math.min(total, qnum('to', total)) : Math.floor((chunk + 1) * total / chunks), frames = last - first;
  if (frames <= 0) throw new Error(`rec.js: empty frame range ${first}-${last}`);
  const warmup = Q.get('warmup') || (o.pure ? 'none' : 'replay');   // stateful scenes replay update() up to the slice start
  const vq = Q.get('verify') || String(o.verify ?? 'every'), every = vq === 'off' ? 0 : vq === 'every' ? 1 : Math.max(1, Math.floor(+vq) || 1);
  const tol = qnum('tol', o.tolerance ?? 24), tolpx = qnum('tolpx', o.tolerancePixels ?? 0), gentle = qnum('gentle', o.gentle ?? 0), retries = o.retries ?? 5;
  const scale = Q.get('scale') || o.scale || 'box';
  if (scale !== 'box' && scale !== 'nearest') throw new Error(`rec.js: scale must be 'box' or 'nearest', not '${scale}'`);
  if (o.update ? typeof o.draw !== 'function' : typeof o.render !== 'function') throw new Error('rec.js: pass render(t, i), or update(t, i) together with draw(t, i)');
  const source = typeof o.canvas === 'function' ? o.canvas : () => o.canvas;
  if (Q.get('present') === '1') return present(o, { fps, secs, t0, W, H, total, chunks, chunk, first, last, frames, warmup, gentle, scale, source });
  const format = Q.get('format') || (W % 4 === 0 && H % 2 === 0 ? 'nv12' : 'rgba');   // NV12 needs width % 4 and even height
  const frameBytes = format === 'nv12' ? W * H * 3 / 2 : W * H * 4;
  const K = 3, NBUF = 6, TW = 240, TH = Math.max(1, Math.round(240 * H / W)), DW = Math.ceil(TW / 4);

  const { gl, vao, scale: S, diff: D, nv12: N } = makeGL();
  const tex = (w, h, filter) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); if (w) gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h); for (const [p, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, p, v); return t; };
  const target = (w, h) => { const t = tex(w, h, gl.NEAREST), fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, fb, w, h }; };
  const pbo = bytes => { const b = gl.createBuffer(); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, b); gl.bufferData(gl.PIXEL_PACK_BUFFER, bytes, gl.STREAM_READ); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null); return b; };
  gl.activeTexture(gl.TEXTURE0);
  const src = [{ t: tex(0, 0, gl.LINEAR), w: 0, h: 0 }, { t: tex(0, 0, gl.LINEAR), w: 0, h: 0 }];   // the last two render passes
  const out = target(W, H), thumbs = [target(TW, TH), target(TW, TH)], diffT = target(DW, TH);
  const yT = format === 'nv12' ? target(W / 4, H) : null, uvT = format === 'nv12' ? target(W / 4, H / 2) : null;
  const slots = Array.from({ length: K }, () => ({ pbo: pbo(frameBytes), fence: null, frame: -1 }));
  const diffPbo = pbo(DW * TH * 4), diffBytes = new Uint8Array(DW * TH * 4);

  const ms = { warmup: 0, update: 0, render: 0, upload: 0, verify: 0, capture: 0, gpuWait: 0, readback: 0, sendWait: 0, gentle: 0 };
  const st = { frames, first, last, total, chunk, chunks, width: W, height: H, format, rerenders: 0, unstable: 0, ms, fetchMs: 0, maxInFlight: 0 };
  const nosend = Q.get('nosend') === '1';             // profiling: read frames back but don't send them
  const clock = (key, f) => { const a = performance.now(); const r = f(); ms[key] += performance.now() - a; return r; };
  const draw3 = () => { gl.bindVertexArray(vao); gl.drawArrays(gl.TRIANGLES, 0, 3); };
  const bindTarget = T => { gl.bindFramebuffer(gl.FRAMEBUFFER, T.fb); gl.viewport(0, 0, T.w, T.h); };
  const bindTex = (unit, t) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); };

  const upload = (s, c) => {
    bindTex(0, s.t);
    if (c.width !== s.w || c.height !== s.h) { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, c); s.w = c.width; s.h = c.height; }
    else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, c);
  };
  const taps = r => Math.max(1, Math.min(8, Math.ceil(r / 2 - 1e-6)));
  const scaleTo = (s, T, mode) => {
    bindTarget(T); gl.useProgram(S.p); bindTex(0, s.t);
    gl.uniform1i(S.u.src, 0); gl.uniform2f(S.u.srcSize, s.w, s.h); gl.uniform2f(S.u.dstSize, T.w, T.h);
    gl.uniform2i(S.u.taps, taps(s.w / T.w), taps(s.h / T.h)); gl.uniform1i(S.u.mode, mode); draw3();
  };
  // Waiting for the GPU. Each check is a synchronous call into Chrome's GPU process, so check rarely: fences only signal
  // once the page has returned to the event loop, so hop through a message-channel task first; then sleep through most
  // of the time this kind of wait usually takes, and after that poll every 1 ms. Timers are always set from a
  // message-channel task, so the browser never clamps them to 4 ms.
  const mc = new MessageChannel(), wake = []; mc.port1.onmessage = () => wake.shift()?.();
  const hop = () => new Promise(r => { wake.push(r); mc.port2.postMessage(0); });
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const typical = {};                                 // smoothed duration of each kind of wait, ms
  async function waitFence(f, kind = 'fence') {
    const a = performance.now(), est = typical[kind] ?? 0;
    await hop();
    for (let n = 0; ; n++) {
      const s = gl.clientWaitSync(f, 0, 0);
      if (s === gl.ALREADY_SIGNALED || s === gl.CONDITION_SATISFIED) break;
      if (s === gl.WAIT_FAILED) throw new Error('rec.js: GPU fence wait failed');
      const left = est * 0.85 - (performance.now() - a);
      await sleep(n === 0 && left > 1.5 ? left : 1); await hop();
    }
    gl.deleteSync(f);
    typical[kind] = est ? est * 0.8 + (performance.now() - a) * 0.2 : performance.now() - a;
  }

  // the sender worker and its buffer pool
  const worker = new Worker(URL.createObjectURL(new Blob([WORKER], { type: 'text/javascript' })));
  worker.postMessage({ base: location.origin });
  const pool = Array.from({ length: NBUF }, () => new ArrayBuffer(frameBytes)), waiters = [];
  let sendError = null, inFlight = 0;
  worker.onmessage = e => {
    const m = e.data; pool.push(m.buf); inFlight--;
    if (m.error) sendError ??= new Error(m.error); else st.fetchMs += m.ms;
    waiters.shift()?.();
  };
  worker.onerror = e => { sendError ??= new Error('sender worker: ' + e.message); waiters.shift()?.(); };

  async function drain(slot) {                       // finish a slot: wait for its readback, then hand it to the worker
    if (!slot.fence) return;
    let a = performance.now(); await waitFence(slot.fence, 'capture'); slot.fence = null; ms.gpuWait += performance.now() - a;
    if (nosend) { clock('readback', () => { gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo); gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, new Uint8Array(pool[0])); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null); }); return; }
    a = performance.now();
    while (!pool.length && !sendError) await new Promise(r => waiters.push(r));
    if (sendError) throw sendError;
    ms.sendWait += performance.now() - a;
    const buf = pool.pop();
    clock('readback', () => { gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo); gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, new Uint8Array(buf)); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null); });
    worker.postMessage({ i: slot.frame, buf }, [buf]);
    inFlight++; st.maxInFlight = Math.max(st.maxInFlight, inFlight);
  }

  function capture(s, slot) {                         // queue: scale -> (NV12) -> readback into the slot's PBO, fenced
    scaleTo(s, out, scale === 'nearest' ? 1 : 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, slot.pbo);
    if (format === 'nv12') {
      gl.useProgram(N.p); bindTex(0, out.t); gl.uniform1i(N.u.img, 0);
      bindTarget(yT); gl.uniform1i(N.u.plane, 0); draw3(); gl.readPixels(0, 0, yT.w, yT.h, gl.RGBA, gl.UNSIGNED_BYTE, 0);
      bindTarget(uvT); gl.uniform1i(N.u.plane, 1); draw3(); gl.readPixels(0, 0, uvT.w, uvT.h, gl.RGBA, gl.UNSIGNED_BYTE, W * H);
    } else {
      bindTarget(out); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, 0);
    }
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    slot.fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); gl.flush();
  }

  async function differs(a, b) {                     // GPU: thumbnails of both passes, per-pixel flags; read 32 KB back
    scaleTo(a, thumbs[0], 0); scaleTo(b, thumbs[1], 0);
    bindTarget(diffT); gl.useProgram(D.p); bindTex(0, thumbs[0].t); bindTex(1, thumbs[1].t);
    gl.uniform1i(D.u.a, 0); gl.uniform1i(D.u.b, 1); gl.uniform1f(D.u.tol, tol); gl.uniform1i(D.u.tw, TW); draw3();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, diffPbo); gl.readPixels(0, 0, DW, TH, gl.RGBA, gl.UNSIGNED_BYTE, 0); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    const f = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); gl.flush();
    await waitFence(f, 'verify');
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, diffPbo); gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, diffBytes); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    let bad = 0; for (let i = 0; i < diffBytes.length; i++) if (diffBytes[i] > 127) bad++;
    return bad > tolpx;
  }

  const call = async (key, f, t, i) => { const a = performance.now(); const r = f(t, i); if (r && typeof r.then === 'function') await r; ms[key] += performance.now() - a; };
  let cur = 0;
  const pass = async (t, i, first) => {                // one render pass into the next source slot
    if (o.update) { if (first) await call('update', o.update, t, i); await call('render', o.draw, t, i); }
    else await call('render', o.render, t, i);
    cur ^= 1; clock('upload', () => upload(src[cur], source()));
  };

  // nobody watches the page while it records: hide it, so Chrome stops compositing frames that no one sees
  // (rendering into canvases and copying them is unaffected); &recvisible=1 keeps it visible for debugging
  if (Q.get('recvisible') !== '1') document.documentElement.style.visibility = 'hidden';
  await post('start', JSON.stringify({ width: W, height: H, fps, frames, first, last, total, chunk, chunks, t0, verify: vq, gentle, scale, tol, tolpx, format,
                                       warmup: first > 0 && o.update ? warmup : 'none', api: o.update ? 'update+draw' : 'render' }));
  if (first > 0 && o.update && warmup === 'replay') {  // a later slice: step the scene through every earlier frame, without drawing
    const a = performance.now();
    for (let j = 0; j < first; j++) { const r = o.update(t0 + j / fps, j); if (r && typeof r.then === 'function') await r; }
    ms.warmup = performance.now() - a;
  }
  const wall0 = performance.now();
  for (let i = first; i < last; i++) {
    const t = t0 + i / fps, f0 = performance.now();
    await pass(t, i, true);
    if (every && i % every === 0) {                   // a frame only counts once two passes in a row agree
      let k = 0;
      for (;;) {
        await pass(t, i, false);
        const a = performance.now(), bad = await differs(src[cur ^ 1], src[cur]); ms.verify += performance.now() - a;
        if (!bad) break;
        st.rerenders++;
        if (++k >= retries) { st.unstable++; break; }
      }
    }
    const slot = slots[i % K];
    await drain(slot);                                // frees the slot (it holds frame i - K)
    clock('capture', () => capture(src[cur], slot));
    slot.frame = i;
    if (gentle > 0) {                                  // gentle: no overlap, then rest in proportion to the work
      await drain(slot);
      const rest = (performance.now() - f0) * gentle; ms.gentle += rest; await new Promise(r => setTimeout(r, rest));
    }
    if (sendError) throw sendError;
  }
  for (let j = last; j < last + K; j++) await drain(slots[j % K]);       // the last K frames, still in order
  while (inFlight > 0 && !sendError) await new Promise(r => waiters.push(r));
  worker.terminate();
  if (sendError) throw sendError;
  st.wallMs = performance.now() - wall0;
  st.warmupMs = Math.round(ms.warmup);
  for (const k in ms) ms[k] = +(ms[k] / Math.max(1, frames)).toFixed(3);   // per frame
  st.fetchMs = +(st.fetchMs / Math.max(1, frames)).toFixed(3);             // mean time from fetch() to its response, in the worker
  await post('done', JSON.stringify(st));
  return st;
}

// Present mode (&present=1, recorder.py --backend native). Nothing is copied out of the page: each frame is drawn in
// its own animation frame and simply shown. Chrome hands every window update to frame-recorder's compositor as a GPU
// buffer, which converts it to NV12 and feeds the encoder. The compositor reports the window as a very fast display and
// Chrome holds the page back while a frame is still on its way, so every frame is shown exactly once.
// The window is W x (H + 8): the canvas is pinned to the top-left W x H, and a strip of 40 blocks (8 x 8 px, white = 1)
// below it carries the frame index (20 bits) and its complement, so the compositor knows which frame each update holds.
const STRIP_ROWS = 8, STRIP_BITS = 40;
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
 * texture of our own WebGL2 context, and one pixel of that copy is read (what the page backend does); a WebGL1 canvas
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
  if (devicePixelRatio !== 1) throw new Error(`rec.js present mode needs devicePixelRatio 1, not ${devicePixelRatio}`);
  if (innerWidth < W || innerHeight < H + STRIP_ROWS) throw new Error(`rec.js present mode: the window is ${innerWidth}x${innerHeight}, it must be at least ${W}x${H + STRIP_ROWS}`);
  const canvas = c.source();
  const pin = (el, css) => { for (const [k, v] of Object.entries(css)) el.style.setProperty(k, v, 'important'); };
  // only the canvas is recorded (as with the copy-out recorder), at the top-left W x H; everything else is hidden.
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
  const strip = document.createElement('canvas'); strip.width = STRIP_BITS * 8; strip.height = STRIP_ROWS;
  pin(strip, { ...plain, position: 'fixed', left: '0px', top: H + 'px', width: STRIP_BITS * 8 + 'px', height: STRIP_ROWS + 'px',
               'z-index': '2147483647', 'image-rendering': 'pixelated' });
  document.body.appendChild(strip);
  for (const el of new Set([canvas, strip])) for (let a = el.parentElement; a; a = a.parentElement) pin(a, untouched);
  for (const [el, x, y, w, h, what] of [[canvas, 0, 0, W, H, 'the canvas'], [strip, 0, H, STRIP_BITS * 8, STRIP_ROWS, 'the frame-number strip']]) {
    const r = el.getBoundingClientRect();
    if (r.left !== x || r.top !== y || r.width !== w || r.height !== h)
      throw new Error(`rec.js present mode: could not place ${what} at ${x},${y} ${w}x${h} (it is at ${r.left},${r.top} ${r.width}x${r.height})`);
  }
  const sx = strip.getContext('2d', { alpha: false });
  const mark = i => {                                  // all black (no valid number) until the first frame
    const lo = (~i) & 0xFFFFF;
    for (let b = 0; b < STRIP_BITS; b++) {
      const bit = b < 20 ? (i >> (19 - b)) & 1 : (lo >> (39 - b)) & 1;
      sx.fillStyle = bit ? '#fff' : '#000'; sx.fillRect(b * 8, 0, 8, STRIP_ROWS);
    }
  };
  const ms = { warmup: 0, update: 0, render: 0, gentle: 0 };
  const call = async (key, f, t, i) => { const a = performance.now(); const res = f(t, i); if (res && typeof res.then === 'function') await res; ms[key] += performance.now() - a; };
  const nextFrame = () => new Promise(res => requestAnimationFrame(res));
  await post('start', JSON.stringify({ width: W, height: H, fps, frames, first, last, total: c.total, chunk: c.chunk, chunks: c.chunks, t0,
                                       verify: 'off', gentle, scale: c.scale, format: 'native', present: true,
                                       warmup: first > 0 && o.update ? warmup : 'none', api: o.update ? 'update+draw' : 'render' }));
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
  const st = { frames, first, last, total: c.total, chunk: c.chunk, chunks: c.chunks, width: W, height: H, format: 'native', rerenders: 0, unstable: 0,
               wallMs: performance.now() - wall0, warmupMs: Math.round(ms.warmup), ms };
  for (const k in ms) ms[k] = +(ms[k] / Math.max(1, frames)).toFixed(3);
  await post('done', JSON.stringify(st));
  return st;
}
