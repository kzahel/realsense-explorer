'use strict';
const $ = (s, el = document) => el.querySelector(s);
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'class') el.className = v;
    else if (v !== undefined && v !== null && v !== false) el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined) el.append(kid);
  return el;
};
const api = async (path, body) => {
  const r = await fetch(path, body ? { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) } : {});
  return r.json();
};
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '–' : Number(v).toFixed(d);
const pretty = s => s.replace(/_/g, ' ').replace(/^./, c => c.toUpperCase());

const STREAMS = [
  { key: 'depth', title: 'Depth (colourized)', about: 'Distance per pixel. Black means no depth could be computed. Hover to measure.' },
  { key: 'color', title: 'Colour (RGB)', about: 'The ordinary colour camera, a separate lens slightly offset from the depth cameras.' },
  { key: 'ir1', title: 'Infrared left', about: 'Left IR imager; depth is expressed in this camera\'s frame. The dots are the IR projector pattern.' },
  { key: 'ir2', title: 'Infrared right', about: 'Right IR imager, 50 mm from the left. Depth comes from how far features shift between the two.' },
];

const HINTS = {
  emitter_enabled: 'Turns the IR dot projector on or off. Off: IR images look like a normal B/W camera, but depth on blank walls gets much worse.',
  laser_power: 'Projector brightness. More helps far or textureless surfaces; too much saturates close objects.',
  visual_preset: 'Bundles of depth-algorithm settings. High Accuracy drops uncertain pixels; High Density fills more but is noisier.',
  enable_auto_exposure: 'Let the sensor choose exposure and gain itself. Turn off to use the manual sliders.',
  exposure: 'Exposure time in µs. Longer = brighter but more motion blur and lower max frame rate.',
  gain: 'Sensor amplification. Brighter image but more noise.',
  depth_units: 'Metres per depth count (0.001 = 1 mm). Smaller gives finer steps but caps max range (16-bit values).',
  emitter_on_off: 'Alternates the projector on and off every frame (for getting clean IR and depth from the same stream).',
  emitter_always_on: 'Keeps the projector on even between exposures.',
  asic_temperature: 'Temperature of the vision processor chip.',
  projector_temperature: 'Temperature of the IR projector.',
  hdr_enabled: 'Alternates two exposures and merges them, for scenes with very bright and very dark areas.',
  error_polling_enabled: 'Lets the SDK poll the device for hardware errors.',
  output_trigger_enabled: 'Emits a sync pulse on the external connector each frame (for multi-camera sync).',
  inter_cam_sync_mode: 'Multi-camera hardware sync role (default, master, slave…).',
  global_time_enabled: 'Translates device timestamps into the host clock.',
  enable_auto_white_balance: 'Colour camera picks white balance automatically.',
  white_balance: 'Colour temperature in Kelvin when auto white balance is off.',
  backlight_compensation: 'Brightens subjects in front of a bright background.',
  power_line_frequency: 'Matches mains frequency to stop fluorescent-light flicker.',
  auto_exposure_priority: 'Allow auto exposure to drop the frame rate in low light.',
  thermal_compensation: 'Adjusts calibration as the camera warms up.',
  filter_magnitude: 'Strength: decimation factor, or number of spatial passes.',
  filter_smooth_alpha: 'How much each new value counts. 1 = no smoothing, lower = smoother but laggy.',
  filter_smooth_delta: 'Depth jumps bigger than this are treated as edges and not smoothed across.',
  holes_fill: 'How aggressively to fill unknown pixels.',
  min_distance: 'Closest distance in metres.',
  max_distance: 'Farthest distance in metres.',
  color_scheme: 'Colour map used to draw depth.',
  histogram_equalization_enabled: 'Spread colours by how common each distance is, instead of linearly.',
};

let state = null;
let telemetry = null;
const tiles = {};
let ws = null;

// ---------- stream tiles ----------
function buildTiles() {
  const grid = $('#tiles');
  for (const s of STREAMS) {
    const canvas = h('canvas', { class: 'view' });
    const on = h('input', { type: 'checkbox', checked: true, onchange: subscribe });
    const readout = h('div', { class: 'readout', style: 'display:none' });
    const overlay = h('canvas', { class: 'overlay' });
    const off = h('div', { class: 'off' }, 'waiting for frames…');
    const stat = h('span', { class: 's' });
    const ft = h('div', { class: 'ft' });
    const tile = h('div', { class: 'tile' },
      h('div', { class: 'hd' }, h('span', { class: 't', title: s.about }, s.title), stat, h('label', { class: 'chk s' }, on, 'show')),
      h('div', { class: 'body' }, canvas, overlay, readout, off),
      h('div', { class: 'note', style: 'padding:0 8px;margin:4px 0 0' }, s.about),
      ft);
    grid.append(tile);
    tiles[s.key] = { canvas, ctx: canvas.getContext('2d'), on, readout, overlay, off, stat, ft, busy: false };
    if (s.key === 'depth' || s.key === 'ir1') attachHover(s.key);
  }
}

function attachHover(key) {
  const t = tiles[key];
  const body = t.canvas.parentElement;
  let pending = false, last = null;
  body.addEventListener('mousemove', async e => {
    const r = imageRect(t.canvas);
    const nx = (e.clientX - r.left) / r.width, ny = (e.clientY - r.top) / r.height;
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;
    last = [nx, ny, e];
    drawCross(t, e);
    if (pending) return;
    pending = true;
    try {
      const p = await api(`/api/point?x=${last[0]}&y=${last[1]}`);
      t.readout.style.display = 'block';
      t.readout.textContent = !p || p.z === null ? `(${p?.px},${p?.py}) no depth here`
        : `${fmt(p.z, 3)} m away · x ${fmt(p.x, 3)} y ${fmt(p.y, 3)} · px (${p.px},${p.py})`;
    } finally { pending = false; }
  });
  body.addEventListener('mouseleave', () => {
    t.readout.style.display = 'none';
    t.overlay.getContext('2d').clearRect(0, 0, t.overlay.width, t.overlay.height);
  });
}

function imageRect(canvas) {
  const r = canvas.getBoundingClientRect();
  if (!canvas.width) return r;
  const scale = Math.min(r.width / canvas.width, r.height / canvas.height);
  const w = canvas.width * scale, hh = canvas.height * scale;
  return { left: r.left + (r.width - w) / 2, top: r.top + (r.height - hh) / 2, width: w, height: hh };
}

function drawCross(t, e) {
  const o = t.overlay, r = o.getBoundingClientRect();
  o.width = r.width; o.height = r.height;
  const c = o.getContext('2d');
  const x = e.clientX - r.left, y = e.clientY - r.top;
  c.strokeStyle = 'rgba(255,255,255,.85)'; c.lineWidth = 1;
  c.beginPath(); c.moveTo(x - 10, y); c.lineTo(x + 10, y); c.moveTo(x, y - 10); c.lineTo(x, y + 10); c.stroke();
}

function onFrame(buf) {
  const id = new Uint8Array(buf, 0, 1)[0];
  const t = tiles[STREAMS[id]?.key];
  if (!t || t.busy) return;
  t.busy = true;
  createImageBitmap(new Blob([new Uint8Array(buf, 1)], { type: 'image/jpeg' })).then(bmp => {
    if (t.canvas.width !== bmp.width || t.canvas.height !== bmp.height) { t.canvas.width = bmp.width; t.canvas.height = bmp.height; }
    t.ctx.drawImage(bmp, 0, 0);
    bmp.close();
    t.off.style.display = 'none';
  }).finally(() => { t.busy = false; });
}

function subscribe() {
  if (ws?.readyState !== 1) return;
  const subs = STREAMS.filter(s => tiles[s.key].on.checked).map(s => s.key);
  for (const s of STREAMS) if (!tiles[s.key].on.checked) { tiles[s.key].off.style.display = 'flex'; tiles[s.key].off.textContent = 'hidden'; }
  ws.send(JSON.stringify({ subscribe: subs }));
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = subscribe;
  ws.onmessage = m => typeof m.data === 'string' ? onTelemetry(JSON.parse(m.data)) : onFrame(m.data);
  ws.onclose = () => { $('#status').textContent = 'server offline'; $('#status').className = 'error'; setTimeout(connect, 1000); };
}

// ---------- telemetry ----------
let lastStatus = null;
const imuHist = { accel: [], gyro: [] };

function onTelemetry(t) {
  telemetry = t;
  const st = $('#status');
  st.textContent = t.status; st.className = t.status;
  const banner = $('#banner');
  if (t.error || t.warning) {
    banner.style.display = 'block'; banner.className = t.error ? '' : 'warn'; banner.textContent = t.error || t.warning;
  } else banner.style.display = 'none';
  if (t.status !== lastStatus) {
    if (t.status === 'streaming') loadState();
    lastStatus = t.status;
  }
  $('#perf').textContent = `server processing ${fmt(t.process_ms, 1)} ms/frame`;

  for (const s of STREAMS) {
    const info = t.streams?.[s.key], tile = tiles[s.key];
    if (!info) { tile.stat.textContent = 'not streaming'; continue; }
    tile.stat.textContent = `${info.res ?? ''}${info.processed_res && info.processed_res !== info.res ? ' → ' + info.processed_res : ''} ${info.format ?? ''} · ${fmt(info.fps, 1)} fps (nominal ${info.nominal_fps ?? '?'})`;
    const meta = Object.entries(info.meta || {}).filter(([k]) => !['frame_timestamp', 'sensor_timestamp', 'time_of_arrival'].includes(k))
      .map(([k, v]) => `${k.replace(/_/g, ' ')} ${k === 'actual_fps' ? +(v / 1000).toFixed(2) : v}`).join(' · ');
    tile.ft.textContent = `frame #${info.frame ?? '–'} · clock ${info.domain ?? '–'}${meta ? ' · ' + meta : ''}`;
  }
  renderDepthStats(t.depth || {});
  renderImu(t.imu || {});
  for (const [idx, vals] of Object.entries(t.live_options || {}))
    for (const [name, v] of Object.entries(vals)) {
      const el = document.getElementById(`opt-sensor:${idx}-${name}`);
      if (el) el.textContent = fmt(v, 1);
    }
}

function renderDepthStats(d) {
  $('#centerDist').textContent = d.center_m ? `${fmt(d.center_m, 3)} m` : '–';
  $('#depthKv').replaceChildren(...[
    ['valid pixels', d.fill !== undefined ? `${fmt(d.fill * 100, 1)} %` : '–'],
    ['nearest', `${fmt(d.min_m)} m`], ['farthest', `${fmt(d.max_m)} m`],
    ['5th–95th pct', `${fmt(d.p5_m)} – ${fmt(d.p95_m)} m`], ['mean', `${fmt(d.mean_m)} m`],
    ['depth unit', d.units_m ? `${+(d.units_m * 1000).toFixed(3)} mm` : '–'],
  ].flatMap(([k, v]) => [h('span', { class: 'k' }, k), h('span', {}, v)]));
  const c = $('#hist');
  if (!d.hist) return;
  const ctx = sizeCanvas(c), W = c.width, H = c.height;
  const max = Math.max(...d.hist, 1), bw = W / d.hist.length;
  ctx.clearRect(0, 0, W, H);
  d.hist.forEach((v, i) => {
    const z = (i + .5) / d.hist.length;
    ctx.fillStyle = `hsl(${240 - 240 * z},80%,55%)`;
    const bh = (v / max) * (H - 14);
    ctx.fillRect(i * bw, H - 14 - bh, bw - 1, bh);
  });
  ctx.fillStyle = '#8a96a6'; ctx.font = `${10 * devicePixelRatio}px sans-serif`;
  for (let m = 0; m <= d.hist_max; m++) ctx.fillText(`${m}m`, (m / d.hist_max) * W - (m === d.hist_max ? 18 * devicePixelRatio : 0), H - 2);
}

function sizeCanvas(c) {
  const r = c.getBoundingClientRect();
  const w = Math.round(r.width * devicePixelRatio), hh = Math.round(r.height * devicePixelRatio);
  if (c.width !== w || c.height !== hh) { c.width = w; c.height = hh; }
  return c.getContext('2d');
}

function renderImu(imu) {
  const box = $('#imuKv');
  if (imu.error) { box.replaceChildren(h('span', { class: 'err' }, 'IMU error: ' + imu.error)); return; }
  const a = imu.accel?.value, g = imu.gyro?.value;
  if (!a && !g) { box.replaceChildren(h('span', { class: 'k' }, 'No IMU data (disabled or not supported).')); return; }
  const rows = [];
  if (a) {
    const pitch = Math.atan2(-a[2], Math.hypot(a[0], a[1])) * 180 / Math.PI;
    const roll = Math.atan2(a[0], -a[1]) * 180 / Math.PI;
    rows.push(['accel m/s²', a.map(v => fmt(v)).join('  ')], ['|g|', fmt(Math.hypot(...a))],
      ['tilt', `pitch ${fmt(pitch, 1)}°  roll ${fmt(roll, 1)}°`], ['accel rate', `${fmt(imu.accel.fps, 0)} Hz`]);
    pushHist('accel', a);
  }
  if (g) { rows.push(['gyro rad/s', g.map(v => fmt(v, 3)).join('  ')], ['gyro rate', `${fmt(imu.gyro.fps, 0)} Hz`]); pushHist('gyro', g); }
  box.replaceChildren(...rows.flatMap(([k, v]) => [h('span', { class: 'k' }, k), h('span', {}, v)]));
  drawLines($('#accelChart'), imuHist.accel, 'accel');
  drawLines($('#gyroChart'), imuHist.gyro, 'gyro');
}

function pushHist(key, v) { const a = imuHist[key]; a.push(v); if (a.length > 150) a.shift(); }

function drawLines(c, data, label) {
  const ctx = sizeCanvas(c), W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!data.length) return;
  let lim = Math.max(0.05, ...data.flat().map(Math.abs));
  ctx.strokeStyle = '#2a313b'; ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();
  ['#ff6b6b', '#5ad17a', '#4fa3ff'].forEach((col, axis) => {
    ctx.strokeStyle = col; ctx.lineWidth = 1.5 * devicePixelRatio; ctx.beginPath();
    data.forEach((v, i) => { const x = (i / 149) * W, y = H / 2 - (v[axis] / lim) * (H / 2 - 4); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
  });
  ctx.fillStyle = '#8a96a6'; ctx.font = `${10 * devicePixelRatio}px sans-serif`;
  ctx.fillText(`${label}  x red · y green · z blue · ±${fmt(lim, 2)}`, 4, 12 * devicePixelRatio);
}

// ---------- sidebar ----------
function panel(title, content, closed = false) {
  const sec = h('section', { class: 'panel' + (closed ? ' closed' : '') }, h('h2', {}, title), h('div', { class: 'c' }, content));
  sec.firstChild.addEventListener('click', () => sec.classList.toggle('closed'));
  return sec;
}

function buildSidebar() {
  const right = $('#right');
  right.replaceChildren(
    panel('Live depth', [
      h('div', { class: 'note' }, 'Distance at the image centre'),
      h('div', { class: 'big', id: 'centerDist' }, '–'),
      h('div', { class: 'kv', id: 'depthKv', style: 'margin:6px 0' }),
      h('div', { class: 'note' }, 'Histogram of distances in view'),
      h('canvas', { class: 'chart', id: 'hist' }),
    ]),
    panel('Motion sensor (IMU)', [
      h('div', { class: 'note' }, 'Accelerometer and gyroscope. At rest the accelerometer reads gravity (~9.8). Tilt or shake the camera.'),
      h('div', { class: 'kv', id: 'imuKv' }),
      h('canvas', { class: 'chart', id: 'accelChart', style: 'margin-top:6px' }),
      h('canvas', { class: 'chart', id: 'gyroChart', style: 'margin-top:6px' }),
    ]),
    h('div', { id: 'dyn' }),
  );
}

async function loadState() {
  state = await api('/api/state');
  const i = state.info || {};
  $('#devinfo').replaceChildren(...[['', i.name], ['S/N ', i.serial_number], ['FW ', i.firmware_version], ['USB ', i.usb_type_descriptor]]
    .filter(([, v]) => v).flatMap(([k, v]) => [k, h('b', {}, v), '   ']));
  renderDynamic();
}

function renderDynamic() {
  const s = state;
  const dyn = $('#dyn');
  const open = new Set([...dyn.querySelectorAll('section.panel:not(.closed) > h2')].map(e => e.textContent));
  const keep = (title, defClosed) => dyn.childElementCount ? !open.has(title) : defClosed;
  const sections = [];

  const cfg = { ...s.config, ...(s.active_config || {}) };
  const sel = (key, list, allowOff) => h('select', { id: 'cfg-' + key }, allowOff ? h('option', { value: '' }, 'off') : null,
    ...list.map(p => h('option', { value: p, selected: p === cfg[key] }, p.replace('@', ' @ ') + ' fps')));
  const ir = h('input', { type: 'checkbox', id: 'cfg-ir', checked: cfg.ir });
  const imu = h('input', { type: 'checkbox', id: 'cfg-imu', checked: cfg.imu });
  sections.push(panel('Streams', [
    h('div', { class: 'note' }, 'Resolution and frame rate per camera. Applying restarts streaming. On USB 2 only small modes work.'),
    h('div', { class: 'cfg' },
      'Depth', sel('depth', s.profiles.depth || []),
      'Colour', sel('color', s.profiles.color || [], true),
      'IR', h('label', { class: 'chk' }, ir, 'left + right infrared (same size as depth)'),
      'IMU', h('label', { class: 'chk' }, imu, 'accelerometer + gyro'),
      '', h('button', {
        onclick: async () => {
          await api('/api/config', { depth: $('#cfg-depth').value, color: $('#cfg-color').value || null, ir: ir.checked, imu: imu.checked });
          for (const t of Object.values(tiles)) { t.off.style.display = 'flex'; t.off.textContent = 'restarting…'; }
        }
      }, 'Apply')),
    s.active_config && JSON.stringify(s.active_config) !== JSON.stringify(s.config)
      ? h('div', { class: 'note', style: 'color:var(--warn)' }, 'Running: ' + JSON.stringify(s.active_config)) : null,
  ], keep('Streams', false)));

  for (const sensor of s.sensors)
    sections.push(panel(`Sensor: ${sensor.name}`, optionList(sensor.target, sensor.options), keep(`Sensor: ${sensor.name}`, !sensor.name.startsWith('Stereo'))));

  sections.push(panel('Depth post-processing', [
    h('div', { class: 'note' }, 'Software filters run on this computer, in this order, on the depth stream. They affect the depth view, stats, hover and point cloud.'),
    h('label', { class: 'chk', title: 'Spatial and temporal filters work better on disparity (1/depth), where noise is uniform' },
      h('input', { type: 'checkbox', checked: s.disparity_domain, onchange: e => api('/api/filter', { key: 'disparity_domain', enabled: e.target.checked }) }),
      'Run spatial/temporal in disparity domain'),
    ...s.filters.map(f => {
      const box = h('div', { class: 'filter' + (f.enabled ? '' : ' disabled') },
        h('div', { class: 'fh' }, h('input', {
          type: 'checkbox', checked: f.enabled, onchange: e => {
            box.classList.toggle('disabled', !e.target.checked);
            f.enabled = e.target.checked;
            api('/api/filter', { key: f.key, enabled: e.target.checked });
          }
        }), f.label),
        h('div', { class: 'note' }, f.about),
        h('div', { class: 'opts' }, optionList(f.target, f.options)));
      return box;
    }),
  ], keep('Depth post-processing', false)));

  sections.push(panel('Depth colouring', [
    h('div', { class: 'note' }, 'Only changes how the depth image is drawn, not the data.'),
    optionList(s.colorizer.target, s.colorizer.options),
  ], keep('Depth colouring', true)));

  const info = s.info || {};
  sections.push(panel('Device', [
    h('div', { class: 'kv' }, ...Object.entries(info).flatMap(([k, v]) => [h('span', { class: 'k' }, pretty(k)), h('span', {}, v)])),
    h('div', { style: 'margin-top:8px' },
      h('button', { onclick: () => api('/api/reset', {}) }, 'Hardware reset'), ' ',
      h('button', { onclick: loadState }, 'Re-read all settings')),
  ], keep('Device', true)));

  dyn.replaceChildren(...sections);
}

function optionList(target, options) {
  const wrap = h('div', {});
  const render = opts => wrap.replaceChildren(...opts.map(o => optionControl(target, o, render)));
  render(options);
  return wrap;
}

function optionControl(target, o, rerender) {
  const hint = HINTS[o.name];
  const title = [o.description, o.min !== undefined ? `range ${o.min} … ${o.max}, step ${o.step}, default ${o.default}` : ''].filter(Boolean).join('\n');
  const valEl = h('span', { class: 'val', id: `opt-${target}-${o.name}` });
  const send = async v => {
    const r = await api('/api/option', { target, name: o.name, value: Number(v) });
    if (!r.ok) alert(`${o.name}: ${r.error}`);
    if (r.options) rerender(r.options);
  };
  const isEnum = o.labels && Object.keys(o.labels).length > 1;
  const isBool = !isEnum && o.min === 0 && o.max === 1 && o.step === 1;
  let control = null;
  const showVal = v => { valEl.textContent = v === null || v === undefined ? (o.error ? 'n/a' : '–') : (isEnum ? (o.labels[String(Math.round(v))] ?? v) : +Number(v).toFixed(4)); };
  showVal(o.value);
  if (o.readonly || o.value === null) {
    // value only
  } else if (isEnum) {
    control = h('select', { onchange: e => send(e.target.value) },
      ...Object.entries(o.labels).map(([v, l]) => h('option', { value: v, selected: Math.round(o.value) === Number(v) }, l)));
    valEl.textContent = '';
  } else if (isBool) {
    control = h('input', { type: 'checkbox', checked: o.value >= 0.5, onchange: e => send(e.target.checked ? 1 : 0) });
    valEl.textContent = '';
  } else if (o.min !== undefined) {
    control = h('input', {
      type: 'range', min: o.min, max: o.max, step: o.step || 'any', value: o.value,
      oninput: e => showVal(e.target.value), onchange: e => send(e.target.value),
    });
  }
  const reset = (!o.readonly && o.default !== undefined && o.value !== null && Math.abs(o.value - o.default) > 1e-6)
    ? h('button', { class: 'reset', title: `reset to default (${o.default})`, onclick: () => send(o.default) }, '↺') : null;
  return h('div', { class: 'opt' + (o.readonly ? ' ro' : ''), title },
    h('div', { class: 'row' }, h('span', { class: 'name' }, pretty(o.name)), reset, (isEnum || isBool) ? control : null, valEl),
    (!isEnum && !isBool && control) ? control : null,
    hint ? h('div', { class: 'hint' }, hint) : (o.description ? h('div', { class: 'desc' }, o.description) : null),
    o.error ? h('div', { class: 'desc err' }, o.error) : null);
}

// ---------- point cloud (WebGL) ----------
const pc = { yaw: 0, pitch: 0, dist: 2, target: [0, 0, 1.5], pan: [0, 0], n: 0, home: true };

function initPointCloud() {
  const canvas = $('#pc');
  const gl = canvas.getContext('webgl', { antialias: false });
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, `attribute vec3 p; attribute vec3 c; uniform mat4 m; uniform float ps; varying vec3 vc;
    void main(){ gl_Position = m * vec4(p, 1.0); gl_PointSize = ps; vc = c; }`));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, `precision mediump float; varying vec3 vc; void main(){ gl_FragColor = vec4(vc, 1.0); }`));
  gl.linkProgram(prog); gl.useProgram(prog);
  const pBuf = gl.createBuffer(), cBuf = gl.createBuffer();
  const lp = gl.getAttribLocation(prog, 'p'), lc = gl.getAttribLocation(prog, 'c');
  const um = gl.getUniformLocation(prog, 'm'), ups = gl.getUniformLocation(prog, 'ps');
  gl.enable(gl.DEPTH_TEST);

  const draw = () => {
    const r = canvas.getBoundingClientRect();
    canvas.width = r.width * devicePixelRatio; canvas.height = r.height * devicePixelRatio;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.02, 0.03, 0.04, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!pc.n) return;
    const proj = perspective(55 * Math.PI / 180, canvas.width / canvas.height, 0.01, 50);
    const t = pc.target;
    let m = translate(-t[0], -t[1], -t[2]);
    m = mul(scaleM(1, -1, -1), m);
    m = mul(rotY(pc.yaw), m); m = mul(rotX(pc.pitch), m);
    m = mul(translate(pc.pan[0], pc.pan[1], -pc.dist), m);
    gl.uniformMatrix4fv(um, false, mul(proj, m));
    gl.uniform1f(ups, Number($('#pcSize').value) * devicePixelRatio);
    gl.bindBuffer(gl.ARRAY_BUFFER, pBuf); gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, cBuf); gl.enableVertexAttribArray(lc); gl.vertexAttribPointer(lc, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.drawArrays(gl.POINTS, 0, pc.n);
  };
  pc.draw = draw;

  let drag = null;
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('mousedown', e => { drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 }; });
  window.addEventListener('mouseup', () => { drag = null; });
  window.addEventListener('mousemove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) { pc.pan[0] += dx * pc.dist / 600; pc.pan[1] -= dy * pc.dist / 600; }
    else { pc.yaw += dx * 0.008; pc.pitch = Math.max(-1.5, Math.min(1.5, pc.pitch + dy * 0.008)); }
    pc.home = false; draw();
  });
  canvas.addEventListener('wheel', e => { e.preventDefault(); pc.dist = Math.max(0.1, pc.dist * Math.exp(e.deltaY * 0.001)); pc.home = false; draw(); }, { passive: false });
  $('#pcHome').onclick = () => { pc.yaw = pc.pitch = 0; pc.pan = [0, 0]; pc.home = true; draw(); };
  $('#pcSize').oninput = draw;

  const loop = async () => {
    if ($('#pcOn').checked) {
      try {
        const t0 = performance.now();
        const buf = await (await fetch(`/api/pointcloud?step=${$('#pcStep').value}`)).arrayBuffer();
        const n = new DataView(buf).getUint32(0, true);
        const pts = new Float32Array(buf, 4, n * 3), cols = new Uint8Array(buf, 4 + n * 12, n * 3);
        gl.bindBuffer(gl.ARRAY_BUFFER, pBuf); gl.bufferData(gl.ARRAY_BUFFER, pts, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, cBuf); gl.bufferData(gl.ARRAY_BUFFER, cols, gl.DYNAMIC_DRAW);
        pc.n = n;
        if (pc.home && n) {
          const zs = []; for (let i = 2; i < pts.length; i += 3 * 50) zs.push(pts[i]);
          zs.sort((a, b) => a - b);
          const med = zs[zs.length >> 1] || 1.5;
          pc.target = [0, 0, med]; pc.dist = med;
        }
        draw();
        $('#pcInfo').textContent = `${n.toLocaleString()} points · ${(buf.byteLength / 1e6).toFixed(1)} MB · ${Math.round(performance.now() - t0)} ms. Drag to orbit, shift/right-drag to pan, scroll to zoom. Colours come from the RGB camera projected onto depth points.`;
      } catch (e) { console.warn(e); }
    }
    setTimeout(loop, $('#pcOn').checked ? 60 : 300);
  };
  loop();
  window.addEventListener('resize', draw);
}

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
function mul(a, b) {
  const o = new Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s;
  }
  return o;
}
const translate = (x, y, z) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];
const scaleM = (x, y, z) => [x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1];
const rotX = a => { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]; };
const rotY = a => { const c = Math.cos(a), s = Math.sin(a); return [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]; };

buildTiles();
buildSidebar();
initPointCloud();
connect();
