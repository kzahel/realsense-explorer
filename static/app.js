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
const wsUrl = path => `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${path}`;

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
    // Tracking draws on its own canvas so the hover crosshair and tracking never erase each other.
    const track = h('canvas', { class: 'overlay track' });
    const off = h('div', { class: 'off' }, 'waiting for frames…');
    const stat = h('span', { class: 's' });
    const ft = h('div', { class: 'ft' });
    const tile = h('div', { class: 'tile' },
      h('div', { class: 'hd' }, h('span', { class: 't', title: s.about }, s.title), stat, h('label', { class: 'chk s' }, on, 'show')),
      h('div', { class: 'body' }, canvas, track, overlay, readout, off),
      h('div', { class: 'note', style: 'padding:0 8px;margin:4px 0 0' }, s.about),
      ft);
    grid.append(tile);
    tiles[s.key] = { canvas, ctx: canvas.getContext('2d'), on, readout, overlay, track, off, stat, ft, busy: false };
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
  ws = new WebSocket(wsUrl('/ws'));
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
    buildTrackingPanel(),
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
  if (trk.state) renderTrackingMode(trk.state);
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

// ---------- hand tracking ----------
const OPENXR_JOINTS = [
  'palm', 'wrist',
  'thumb_metacarpal', 'thumb_proximal', 'thumb_distal', 'thumb_tip',
  'index_metacarpal', 'index_proximal', 'index_intermediate', 'index_distal', 'index_tip',
  'middle_metacarpal', 'middle_proximal', 'middle_intermediate', 'middle_distal', 'middle_tip',
  'ring_metacarpal', 'ring_proximal', 'ring_intermediate', 'ring_distal', 'ring_tip',
  'little_metacarpal', 'little_proximal', 'little_intermediate', 'little_distal', 'little_tip',
];
// Wrist→palm, wrist→thumb chain, then wrist→metacarpal→…→tip for index, middle, ring and little.
const HAND_BONES = (() => {
  const bones = [[1, 0], [1, 2], [2, 3], [3, 4], [4, 5]];
  for (const base of [6, 11, 16, 21]) {
    bones.push([1, base]);
    for (let i = 0; i < 4; i++) bones.push([base + i, base + i + 1]);
  }
  return bones;
})();
const FINGER_RGB = { palm: [235, 240, 245], thumb: [255, 138, 61], index: [61, 255, 154], middle: [61, 200, 255], ring: [176, 123, 255], little: [255, 95, 162] };
const jointFinger = i => i < 2 ? 'palm' : i < 6 ? 'thumb' : i < 11 ? 'index' : i < 16 ? 'middle' : i < 21 ? 'ring' : 'little';
const rgbCss = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const TIP_RGB = [61, 255, 176], PINCH_RGB = [255, 176, 32], RAY_RGB = [255, 80, 255], BOX_RGB = [70, 120, 170];
const ENUM_PARAMS = {
  tip_mode: ['farthest_from_centroid', 'closest_z'],
  blob_select: ['closest', 'largest'],
  channel: ['ir', 'color'],
  image_source: ['color', 'ir1'],
};
const INT_PARAMS = new Set(['num_hands', 'ir_threshold', 'downsample']);
const MOUNT_PRESETS = { front_mirrored: 'Front, mirrored (facing the user)', desk_angled: 'Desk, tilted down', raw_camera: 'Raw camera (optical frame)' };

// MountConfig.transform_point (tracking/filters.py) maps optical (x right, y down, z forward) to the
// mount frame: desk_angled first rotates about +X by tilt (y' = c*y - s*z, z' = s*y + c*z), then both
// mounted presets roll 180° about +Z, (x, y', z') → (-x, -y', z'). These invert it exactly.
function mountPoint(p, mount) {
  const preset = mount?.preset ?? 'front_mirrored';
  if (preset === 'raw_camera') return [p[0], p[1], p[2]];
  let [x, y, z] = p;
  if (preset === 'desk_angled') {
    const a = (mount.tilt_deg ?? 30) * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
    [y, z] = [c * y - s * z, s * y + c * z];
  }
  return [-x, -y, z];
}

function inverseMountPoint(p, mount) {
  if (!Array.isArray(p) || p.length !== 3 || !p.every(Number.isFinite)) return null;
  const preset = mount?.preset ?? 'front_mirrored';
  if (preset === 'raw_camera') return [p[0], p[1], p[2]];
  // Undo the 180° roll about +Z.
  let x = -p[0], y = -p[1], z = p[2];
  if (preset === 'desk_angled') {
    // Rotations are orthonormal: apply the transpose of the tilt.
    const a = (mount.tilt_deg ?? 30) * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
    [y, z] = [c * y + s * z, -s * y + c * z];
  }
  return [x, y, z];
}

// The mount transform has no translation, so directions invert exactly like points.
function inverseMountDir(d, mount) {
  return inverseMountPoint(d, mount);
}

// /api/state `extrinsics` maps depth optical coordinates to colour optical coordinates:
// p_color = R p_depth + t. R is orthonormal, so the exact inverse is p_depth = Rᵀ (p_color − t).
function validExtrinsics(ex) {
  const R = ex?.d2c_rot, t = ex?.d2c_trans;
  return Array.isArray(R) && R.length === 3 && R.every(r => Array.isArray(r) && r.length === 3 && r.every(Number.isFinite))
    && Array.isArray(t) && t.length === 3 && t.every(Number.isFinite);
}

function colorToDepthDir(d, ex) {
  if (!Array.isArray(d) || d.length !== 3 || !d.every(Number.isFinite) || !validExtrinsics(ex)) return null;
  const R = ex.d2c_rot;
  return [0, 1, 2].map(j => R[0][j] * d[0] + R[1][j] * d[1] + R[2][j] * d[2]);
}

function colorToDepthPoint(p, ex) {
  if (!Array.isArray(p) || p.length !== 3 || !validExtrinsics(ex)) return null;
  const t = ex.d2c_trans;
  return colorToDepthDir([p[0] - t[0], p[1] - t[1], p[2] - t[2]], ex);
}

// Map a reported (mounted) position back to the point cloud's depth optical frame. Positions
// measured in the colour camera's frame also need the inverse depth-to-colour extrinsics.
function handToCloudPoint(p, sourceStream, mount, ex) {
  const optical = inverseMountPoint(p, mount);
  return optical && sourceStream === 'color' && validExtrinsics(ex) ? colorToDepthPoint(optical, ex) : optical;
}

function handToCloudDir(d, sourceStream, mount, ex) {
  const optical = inverseMountDir(d, mount);
  return optical && sourceStream === 'color' && validExtrinsics(ex) ? colorToDepthDir(optical, ex) : optical;
}

const trk = { state: null, frame: null, lastFrameAt: 0, sig: '', modeSig: '', diagAt: 0, overlayQueued: false, recording: false };
let handWs = null;
// Highest tracking_state revision applied. HTTP responses and WebSocket pushes can arrive out
// of order, so older revisions are ignored. Reset on reconnect: a restarted server counts from 0.
let lastTrackingRev = -1;

function trackingActive() {
  return !!trk.state && trk.state.mode !== 'off';
}

function connectHand() {
  const sock = handWs = new WebSocket(wsUrl('/ws/hand'));
  sock.onopen = () => { if (handWs === sock) lastTrackingRev = -1; };
  sock.onmessage = m => {
    let msg;
    try { msg = JSON.parse(m.data); } catch { return; }
    if (msg.type === 'tracking_state') onTrackingState(msg);
    else if (msg.type === 'hand_frame') onHandFrame(msg);
    else if (msg.type === 'error') setTrackNote(msg.error, 'err');
  };
  sock.onclose = () => {
    if (handWs !== sock) return;
    trk.frame = null;
    requestOverlay();
    updateDiagnostics(true);
    setTimeout(connectHand, 1000);
  };
}

function onHandFrame(f) {
  if (!trackingActive()) return;
  trk.frame = f;
  trk.lastFrameAt = performance.now();
  requestOverlay();
  updateDiagnostics();
}

function checkHandStale() {
  if (trk.frame && performance.now() - trk.lastFrameAt > 600) {
    trk.frame = null;
    requestOverlay();
    updateDiagnostics(true);
  }
}

function onTrackingState(s) {
  if (Number.isInteger(s.revision)) {
    if (s.revision < lastTrackingRev) return;  // superseded by a newer state already applied
    lastTrackingRev = s.revision;
  }
  trk.state = s;
  if (s.mode === 'off') trk.frame = null;
  const sig = JSON.stringify([s.mode, s.modes, s.filter, s.workspace, s.mount, s.params]);
  if (sig !== trk.sig) {
    trk.sig = sig;
    renderTrackingMode(s);
    renderTrackingConfig(s);
  }
  requestOverlay();
  updateDiagnostics(true);
}

// Coalesce 60–90 Hz hand frames into one 2D + 3D overlay repaint per animation frame.
function requestOverlay() {
  if (trk.overlayQueued || typeof requestAnimationFrame === 'undefined') return;
  trk.overlayQueued = true;
  requestAnimationFrame(() => {
    trk.overlayQueued = false;
    drawTracking2D();
    if (pc.draw) pc.draw();
  });
}

// ----- 2D overlays on the video tiles -----
function streamSize(key, t) {
  const m = /^(\d+)x(\d+)$/.exec(telemetry?.streams?.[key]?.res || '');
  // Tracker pixels use the raw stream's resolution even when decimation shrinks the depth image.
  return m ? [Number(m[1]), Number(m[2])] : [t.canvas.width, t.canvas.height];
}

function pixelMapper(key, t) {
  const r = imageRect(t.canvas), b = t.track.getBoundingClientRect();
  const [sw, sh] = streamSize(key, t);
  return p => (Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]) && sw && sh)
    ? [r.left - b.left + (p[0] + 0.5) / sw * r.width, r.top - b.top + (p[1] + 0.5) / sh * r.height] : null;
}

function trackContext(t) {
  const o = t.track, r = o.getBoundingClientRect(), dpr = devicePixelRatio;
  const w = Math.round(r.width * dpr), hh = Math.round(r.height * dpr);
  if (o.width !== w || o.height !== hh) { o.width = w; o.height = hh; }
  const c = o.getContext('2d');
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.clearRect(0, 0, o.width, o.height);
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return c;
}

function drawTracking2D() {
  const contexts = {};
  for (const [key, t] of Object.entries(tiles)) contexts[key] = trackContext(t);
  const f = trk.frame;
  if (!f || f.mode === 'off' || !f.hands?.length) return;
  f.hands.forEach((hand, i) => {
    const key = hand.tip?.source_stream || 'depth', t = tiles[key];
    if (!t || !t.canvas.width || !t.on.checked) return;
    drawHand2D(contexts[key], pixelMapper(key, t), hand, i === 0 ? f.debug : null, f.mount);
  });
}

function drawHand2D(c, map, hand, debug, mount) {
  const tip = hand.tip || {};
  const lm = hand.landmarks_2d;
  if (Array.isArray(lm) && lm.length === OPENXR_JOINTS.length) {
    const pts = lm.map(map);
    c.lineWidth = 2;
    for (const [a, b] of HAND_BONES) {
      if (!pts[a] || !pts[b]) continue;
      c.strokeStyle = rgbCss(FINGER_RGB[jointFinger(b)], 0.85);
      c.beginPath(); c.moveTo(...pts[a]); c.lineTo(...pts[b]); c.stroke();
    }
    pts.forEach((p, i) => {
      if (!p) return;
      const key = i === 5 || i === 10;
      c.fillStyle = rgbCss(FINGER_RGB[jointFinger(i)]);
      c.beginPath(); c.arc(p[0], p[1], key ? 4.5 : 2.5, 0, 2 * Math.PI); c.fill();
      if (key) { c.strokeStyle = '#fff'; c.lineWidth = 1.5; c.stroke(); }
    });
  }
  const head = map(tip.pixel);
  if (!head) return;
  const col = hand.pinching ? PINCH_RGB : TIP_RGB;
  const tail = map(debug?.tail_pixel);
  if (tail) {
    // Two-marker stylus: shaft from the tail marker to the tip, with an arrowhead at the tip.
    const ang = Math.atan2(head[1] - tail[1], head[0] - tail[0]);
    c.strokeStyle = rgbCss(RAY_RGB, 0.9); c.fillStyle = rgbCss(RAY_RGB, 0.9); c.lineWidth = 2.5;
    c.beginPath(); c.moveTo(...tail); c.lineTo(...head); c.stroke();
    c.beginPath(); c.moveTo(...head);
    c.lineTo(head[0] - 12 * Math.cos(ang - 0.4), head[1] - 12 * Math.sin(ang - 0.4));
    c.lineTo(head[0] - 12 * Math.cos(ang + 0.4), head[1] - 12 * Math.sin(ang + 0.4));
    c.closePath(); c.fill();
    c.beginPath(); c.arc(tail[0], tail[1], 4, 0, 2 * Math.PI); c.stroke();
  }
  const [x, y] = head;
  c.strokeStyle = 'rgba(0,0,0,.6)'; c.lineWidth = 4;
  const cross = () => {
    c.beginPath();
    c.moveTo(x - 16, y); c.lineTo(x - 5, y); c.moveTo(x + 5, y); c.lineTo(x + 16, y);
    c.moveTo(x, y - 16); c.lineTo(x, y - 5); c.moveTo(x, y + 5); c.lineTo(x, y + 16);
    c.moveTo(x + 10, y); c.arc(x, y, 10, 0, 2 * Math.PI);
    c.stroke();
  };
  cross();
  c.strokeStyle = rgbCss(col); c.lineWidth = 2;
  cross();

  const optical = inverseMountPoint(tip.position, mount);
  const conf = hand.confidence ?? tip.confidence;
  const parts = [hand.side && hand.side !== 'unknown' ? hand.side : null,
    optical ? `${optical[2].toFixed(3)} m` : 'no depth', Number.isFinite(conf) ? `${Math.round(conf * 100)}%` : null].filter(Boolean);
  const text = parts.join(' · ');
  c.font = '600 12px system-ui, sans-serif';
  const tw = c.measureText(text).width, badgeW = hand.pinching ? c.measureText('PINCH').width + 10 : 0;
  const cw = c.canvas.width / devicePixelRatio;
  let lx = x + 14, ly = y - 26;
  if (lx + tw + badgeW + 14 > cw) lx = x - 14 - tw - badgeW - 10;
  if (ly < 2) ly = y + 14;
  c.fillStyle = 'rgba(0,0,0,.72)';
  c.fillRect(lx - 4, ly, tw + badgeW + 10, 18);
  c.fillStyle = rgbCss(col); c.fillText(text, lx + 1, ly + 13);
  if (hand.pinching) {
    c.fillStyle = rgbCss(PINCH_RGB); c.fillRect(lx + tw + 6, ly + 2, badgeW - 2, 14);
    c.fillStyle = '#111'; c.fillText('PINCH', lx + tw + 10, ly + 13);
  }
}

// ----- 3D overlay geometry (optical frame, same space as the point cloud) -----
function buildOverlay3D() {
  if (!trackingActive() || !$('#pcHand')?.checked) return null;
  const f = trk.frame, ws = f?.workspace || trk.state.workspace, mount = f?.mount || trk.state.mount;
  const box = [], lines = [], dots = [], big = [];
  const seg = (out, a, b, col) => { if (a && b) out.push([a, col], [b, col]); };
  if (ws) {
    const xs = [ws.min_x, ws.max_x], ys = [ws.min_y, ws.max_y], zs = [ws.min_z, ws.max_z];
    const corner = i => [xs[i & 1], ys[(i >> 1) & 1], zs[(i >> 2) & 1]];
    for (let i = 0; i < 8; i++) for (const bit of [1, 2, 4]) if (!(i & bit)) seg(box, corner(i), corner(i | bit), BOX_RGB);
  }
  const ex = state?.extrinsics;
  for (const hand of f?.hands || []) {
    // The cloud is in depth optical coordinates; colour-camera positions need the extrinsics.
    const source = hand.tip?.source_stream || 'depth';
    const toCloud = p => handToCloudPoint(p, source, mount, ex);
    const tipPos = toCloud(hand.tip?.position);
    const col = hand.pinching ? PINCH_RGB : TIP_RGB;
    if (hand.joints) {
      const joints = OPENXR_JOINTS.map(name => toCloud(hand.joints[name]));
      for (const [a, b] of HAND_BONES) seg(lines, joints[a], joints[b], FINGER_RGB[jointFinger(b)]);
      joints.forEach((p, i) => { if (p) (i === 5 || i === 10 ? big : dots).push([p, FINGER_RGB[jointFinger(i)]]); });
    }
    if (!tipPos) continue;
    const r = 0.02;
    for (let axis = 0; axis < 3; axis++) {
      const a = [...tipPos], b = [...tipPos];
      a[axis] -= r; b[axis] += r;
      seg(lines, a, b, col);
    }
    big.push([tipPos, col]);
    const dir = handToCloudDir(hand.tip.direction, source, mount, ex), n = dir && Math.hypot(...dir);
    if (n > 1e-9) seg(lines, tipPos, tipPos.map((v, i) => v + 0.06 * dir[i] / n), RAY_RGB);
  }
  return { box, lines, dots, big };
}

// ----- tracking sidebar -----
function buildTrackingPanel() {
  const recBtn = h('button', { id: 'trkRecBtn', onclick: () => recordClip() }, 'Record 3s clip');
  return panel('Hand tracking', [
    h('div', { id: 'trkMode' }, h('div', { class: 'note' }, 'Connecting to /ws/hand…')),
    h('div', { id: 'trkNote', class: 'notice' }),
    h('div', { id: 'trkDbg', class: 'notice' }),
    h('div', { class: 'kv diag', id: 'trkDiag' }),
    h('div', { class: 'trow' }, recBtn, h('span', { class: 'note', style: 'margin:0' }, 'saves synchronized streams to /tmp')),
    h('div', { id: 'trkRec', class: 'mono' }),
    h('div', { id: 'trkCfg' }),
  ]);
}

function setTrackNote(text, kind = 'warnc') {
  const el = $('#trkNote');
  if (!el) return;
  el.className = 'notice ' + (text ? kind : '');
  el.textContent = text || '';
}

async function postTracking(body) {
  try {
    const r = await fetch('/api/tracking', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok || j.error) {
      setTrackNote(j.error || `HTTP ${r.status}`, 'err');
      if (trk.state) { trk.sig = ''; onTrackingState(trk.state); }  // revert inputs to the server's values
      return null;
    }
    setTrackNote('');
    onTrackingState(j);
    return j;
  } catch (e) {
    setTrackNote(String(e), 'err');
    return null;
  }
}

const describeConfig = c => `depth ${c.depth ?? '?'} · ${c.color ? 'colour ' + c.color : 'no colour'} · IR ${c.ir ? 'on' : 'off'}`;
const sameConfig = (want, have) => !!have && Object.keys(want).every(k => (want[k] || null) === (have[k] || null));

function renderTrackingMode(s) {
  const box = $('#trkMode');
  if (!box) return;
  const info = s.modes?.[s.mode] || {};
  const pref = info.preferred_config;
  const active = state?.active_config;
  const modeSel = h('select', { 'data-tk': 'mode', onchange: e => postTracking({ mode: e.target.value }) },
    ...Object.entries(s.modes || {}).map(([k, m]) => h('option', { value: k, selected: k === s.mode }, m.label || k)));
  const apply = h('button', {
    disabled: !pref, title: pref ? JSON.stringify(pref) : 'This mode has no recommended stream configuration',
    onclick: async () => {
      await api('/api/config', pref);
      for (const t of Object.values(tiles)) { t.off.style.display = 'flex'; t.off.textContent = 'restarting…'; }
    },
  }, 'Apply recommended stream');
  const match = pref && active ? (sameConfig(pref, active)
    ? h('span', { class: 'note', style: 'margin:0;color:#5ad17a' }, '✓ running')
    : h('span', { class: 'note warnc', style: 'margin:0' }, `now: ${describeConfig(active)}`)) : null;
  keepFocus(box, () => box.replaceChildren(...[
    h('div', { class: 'trow' }, h('span', { class: 'name' }, 'Mode'), modeSel),
    info.description ? h('div', { class: 'note' }, info.description) : null,
    h('div', { class: 'trow' }, apply, pref ? h('span', { class: 'note', style: 'margin:0' }, describeConfig(pref)) : null),
    match ? h('div', { class: 'trow' }, match) : null,
  ].filter(Boolean)));
}

function keepFocus(container, render) {
  const key = document.activeElement?.dataset?.tk;
  render();
  if (key) container.querySelector(`[data-tk="${CSS.escape(key)}"]`)?.focus();
}

function numSlider(tk, label, value, min, max, step, commit, hint) {
  const num = h('input', { type: 'number', class: 'num', step: 'any', value, 'data-tk': tk });
  const rng = h('input', { type: 'range', min, max, step, value });
  rng.addEventListener('input', () => { num.value = rng.value; });
  rng.addEventListener('change', () => commit(Number(rng.value)));
  num.addEventListener('change', () => {
    const v = Number(num.value);
    if (num.value !== '' && Number.isFinite(v)) { rng.value = v; commit(v); }
  });
  return h('div', { class: 'opt' },
    h('div', { class: 'row' }, h('span', { class: 'name' }, label), num), rng,
    hint ? h('div', { class: 'desc' }, hint) : null);
}

function paramControl(key, value) {
  const send = v => postTracking({ params: { [key]: v } });
  const tk = 'param.' + key;
  let control;
  if (typeof value === 'boolean') {
    control = h('input', { type: 'checkbox', checked: value, 'data-tk': tk, onchange: e => send(e.target.checked) });
  } else if (ENUM_PARAMS[key] || (typeof value === 'string')) {
    const choices = [...new Set([...(ENUM_PARAMS[key] || []), value])];
    control = h('select', { 'data-tk': tk, onchange: e => send(e.target.value) },
      ...choices.map(v => h('option', { value: v, selected: v === value }, v)));
  } else if (typeof value === 'number') {
    const isInt = INT_PARAMS.has(key) || /_px$/.test(key);
    control = h('input', {
      type: 'number', class: 'num', step: isInt ? 1 : 'any', value, 'data-tk': tk,
      onchange: e => { const v = Number(e.target.value); if (e.target.value !== '' && Number.isFinite(v)) send(isInt ? Math.round(v) : v); },
    });
  } else if (Array.isArray(value) && value.length === 3 && value.every(Number.isFinite)) {
    const inputs = value.map((v, i) => h('input', { type: 'number', class: 'num3', step: 1, value: v, 'data-tk': `${tk}.${i}` }));
    const commit = () => {
      // An input cleared mid-edit reads as '' (Number('') === 0): wait for a real value.
      if (inputs.some(el => el.value.trim() === '')) return;
      const vals = inputs.map(el => Math.round(Number(el.value)));
      if (vals.every(Number.isFinite)) send(vals);
    };
    for (const el of inputs) el.addEventListener('change', commit);
    control = h('span', {}, ...inputs);
  } else {
    control = h('span', { class: 'val' }, JSON.stringify(value));
  }
  return h('div', { class: 'opt' }, h('div', { class: 'row' }, h('span', { class: 'name' }, pretty(key)), control));
}

function renderTrackingConfig(s) {
  const box = $('#trkCfg');
  if (!box) return;
  const f = s.filter || {}, m = s.mount || {}, ws = s.workspace || {};
  const sendFilter = (k, v) => postTracking({ filter: { [k]: v } });
  const filter = h('div', { class: 'tsub' },
    h('label', { class: 'fh chk' }, h('input', { type: 'checkbox', checked: f.enabled, 'data-tk': 'filter.enabled', onchange: e => sendFilter('enabled', e.target.checked) }), 'One-Euro smoothing'),
    numSlider('filter.min_cutoff', 'min cutoff (Hz)', f.min_cutoff, 0.05, 10, 0.05, v => sendFilter('min_cutoff', v), 'Lower = steadier when still, more lag.'),
    numSlider('filter.beta', 'beta', f.beta, 0, 5, 0.01, v => sendFilter('beta', v), 'Higher = less lag on fast motion.'),
    numSlider('filter.d_cutoff', 'd cutoff (Hz)', f.d_cutoff, 0.1, 10, 0.1, v => sendFilter('d_cutoff', v), 'Smoothing of the speed estimate.'));

  const mount = h('div', { class: 'tsub' },
    h('div', { class: 'fh' }, 'Mount'),
    h('div', { class: 'trow' }, h('span', { class: 'name' }, 'Preset'),
      h('select', { 'data-tk': 'mount.preset', onchange: e => postTracking({ mount: { preset: e.target.value } }) },
        ...Object.entries(MOUNT_PRESETS).map(([k, label]) => h('option', { value: k, selected: k === m.preset }, label)))),
    m.preset === 'desk_angled'
      ? numSlider('mount.tilt_deg', 'tilt (°)', m.tilt_deg, -90, 90, 1, v => postTracking({ mount: { tilt_deg: v } }), 'Positive tilt points the camera down toward the desk.')
      : null,
    h('div', { class: 'desc' }, 'Positions are reported in this frame; the 3D overlay converts back to the camera frame.'));

  const wsInputs = {};
  const axisRow = axis => [h('span', { class: 'k' }, axis), ...['min', 'max'].map(side => {
    const key = `${side}_${axis}`;
    return (wsInputs[key] = h('input', { type: 'number', step: 0.01, value: ws[key], 'data-tk': 'ws.' + key, title: key }));
  })];
  const workspace = h('div', { class: 'tsub' },
    h('div', { class: 'fh' }, 'Workspace (m, camera frame)'),
    h('div', { class: 'wsgrid' }, h('span', {}), h('span', { class: 'k' }, 'min'), h('span', { class: 'k' }, 'max'),
      ...axisRow('x'), ...axisRow('y'), ...axisRow('z')),
    h('div', { class: 'trow' }, h('button', {
      onclick: () => {
        const body = {};
        for (const [k, el] of Object.entries(wsInputs)) {
          const v = Number(el.value);
          if (el.value === '' || !Number.isFinite(v)) { setTrackNote(`${k} must be a number`, 'err'); return; }
          body[k] = v;
        }
        postTracking({ workspace: body });
      },
    }, 'Apply workspace'), h('span', { class: 'desc' }, 'x right, y down, z forward from the camera')));

  const params = Object.entries(s.params || {});
  const tracker = h('div', { class: 'tsub' },
    h('div', { class: 'fh' }, `${s.modes?.[s.mode]?.label || s.mode} parameters`),
    params.length ? params.map(([k, v]) => paramControl(k, v)) : h('div', { class: 'note' }, 'No parameters for this mode.'));

  keepFocus(box, () => box.replaceChildren(filter, mount, workspace, tracker));
}

function updateDiagnostics(force = false) {
  const box = $('#trkDiag');
  if (!box) return;
  const now = performance.now();
  if (!force && now - trk.diagAt < 66) return;  // ~15 Hz is plenty for text
  trk.diagAt = now;
  const s = trk.state, f = trk.frame;
  const m = f?.metrics || s?.metrics || {};
  const hands = f?.hands || [];
  const hand = hands[0], tip = hand?.tip?.position;
  let status;
  if (!s) status = 'connecting…';
  else if (s.mode === 'off') status = 'off';
  else if (!f) status = 'waiting for frames';
  else status = hands.length ? `${hands.length} hand${hands.length > 1 ? 's' : ''} (${hands.map(x => x.side).join(', ')})` : 'no hand';
  const strength = Math.max(0, Math.min(1, hand?.pinch_strength ?? 0));
  const pinch = hand ? h('span', {},
    h('span', { class: 'pinch' + (hand.pinching ? ' on' : '') }, h('i', { style: `width:${(strength * 100).toFixed(0)}%` })),
    fmt(strength, 2), ' ', hand.pinching ? h('span', { class: 'badge' }, 'PINCH') : null) : '–';
  const wk = telemetry?.tracking_worker;
  const rows = [
    ['status', status],
    [`tip (${f?.mount?.preset ?? s?.mount?.preset ?? 'mount'})`, tip ? `${tip.map(v => fmt(v, 3)).join('  ')} m` : '–'],
    ['pinch', pinch],
    ['tracker rate', `${fmt(m.tracker_fps, 1)} Hz`],
    ['compute', `${fmt(m.compute_ms, 2)} ms/frame`],
    ['active', m.frames_total ? `${fmt(m.active_ratio * 100, 1)} % of ${m.frames_total}` : '–'],
    ['dropouts / reacq.', `${m.dropout_count ?? '–'} / ${m.reacquire_count ?? '–'}`],
    ['jitter (rms)', `${fmt(m.jitter_rms_mm, 2)} mm`],
    ['busy drops', wk ? `${wk.dropped} of ${wk.submitted} frames` : '–'],
  ];
  box.replaceChildren(...rows.flatMap(([k, v]) => [h('span', { class: 'k' }, k), h('span', { class: 'v' }, v)]));
  const dbg = f?.debug || {}, note = $('#trkDbg');
  const [text, kind] = dbg.error ? [`tracker error: ${dbg.error}`, 'err']
    : dbg.status && dbg.status !== 'ok' ? [`tracker status: ${String(dbg.status).replace(/_/g, ' ')}`, 'warnc'] : ['', ''];
  if (note.textContent !== text) { note.className = 'notice ' + kind; note.textContent = text; }
}

async function recordClip() {
  if (trk.recording) return;
  const btn = $('#trkRecBtn'), out = $('#trkRec');
  trk.recording = true;
  btn.disabled = true;
  const show = st => {
    out.className = 'mono' + (st.state === 'error' ? ' err' : '');
    out.textContent = st.state === 'recording' ? `recording… ${st.frames} frames (${fmt(st.elapsed_s, 1)} s)`
      : st.state === 'saving' ? `saving ${st.frames} frames…`
      : st.state === 'done' ? `saved ${st.frames} frames (${st.streams.join(', ')}) → ${st.path}`
      : st.state === 'error' ? `recording failed: ${st.error}` : (st.error || st.state);
  };
  try {
    const r = await fetch('/api/tracking/record', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ duration_s: 3, max_frames: 300 }) });
    let st = await r.json();
    if (!r.ok && r.status !== 409) { show({ state: 'error', error: st.error }); return; }
    show(st);
    while (st.state === 'recording' || st.state === 'saving') {
      await new Promise(res => setTimeout(res, 250));
      st = await api('/api/tracking/record');
      show(st);
    }
  } catch (e) {
    show({ state: 'error', error: String(e) });
  } finally {
    trk.recording = false;
    btn.disabled = false;
  }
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
  const oPos = gl.createBuffer(), oCol = gl.createBuffer();

  // Overlay vertices are [xyz, rgb] pairs in the optical frame, drawn with the cloud's own matrix.
  const drawVerts = (verts, mode, size) => {
    if (!verts.length) return;
    const pos = new Float32Array(verts.length * 3), col = new Uint8Array(verts.length * 3);
    verts.forEach(([p, c], i) => { pos.set(p, i * 3); col.set(c, i * 3); });
    gl.bindBuffer(gl.ARRAY_BUFFER, oPos); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STREAM_DRAW);
    gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, oCol); gl.bufferData(gl.ARRAY_BUFFER, col, gl.STREAM_DRAW);
    gl.vertexAttribPointer(lc, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.uniform1f(ups, size * devicePixelRatio);
    gl.drawArrays(mode, 0, verts.length);
  };

  const draw = () => {
    const r = canvas.getBoundingClientRect();
    const w = Math.round(r.width * devicePixelRatio), hh = Math.round(r.height * devicePixelRatio);
    if (canvas.width !== w || canvas.height !== hh) { canvas.width = w; canvas.height = hh; }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.02, 0.03, 0.04, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const overlay = buildOverlay3D();
    if (!pc.n && !overlay) return;
    if (!pc.n && pc.home && overlay && trk.state?.workspace) {
      // No cloud yet: frame the workspace so the hand overlay is visible on its own.
      const ws = trk.state.workspace, mid = (ws.min_z + ws.max_z) / 2;
      pc.target = [(ws.min_x + ws.max_x) / 2, (ws.min_y + ws.max_y) / 2, mid]; pc.dist = mid + 0.5;
    }
    const proj = perspective(55 * Math.PI / 180, canvas.width / canvas.height, 0.01, 50);
    const t = pc.target;
    let m = translate(-t[0], -t[1], -t[2]);
    m = mul(scaleM(1, -1, -1), m);
    m = mul(rotY(pc.yaw), m); m = mul(rotX(pc.pitch), m);
    m = mul(translate(pc.pan[0], pc.pan[1], -pc.dist), m);
    gl.uniformMatrix4fv(um, false, mul(proj, m));
    gl.enableVertexAttribArray(lp); gl.enableVertexAttribArray(lc);
    if (pc.n) {
      gl.uniform1f(ups, Number($('#pcSize').value) * devicePixelRatio);
      gl.bindBuffer(gl.ARRAY_BUFFER, pBuf); gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, cBuf); gl.vertexAttribPointer(lc, 3, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.drawArrays(gl.POINTS, 0, pc.n);
    }
    if (!overlay) return;
    drawVerts(overlay.box, gl.LINES, 1);
    // The hand sits on its own surface points, so draw it without depth testing to keep it visible.
    gl.disable(gl.DEPTH_TEST);
    drawVerts(overlay.lines, gl.LINES, 1);
    drawVerts(overlay.dots, gl.POINTS, 5);
    drawVerts(overlay.big, gl.POINTS, 9);
    gl.enable(gl.DEPTH_TEST);
  };
  pc.draw = draw;
  $('#pcHand').onchange = draw;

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

if (typeof document !== 'undefined') {
  buildTiles();
  buildSidebar();
  initPointCloud();
  connect();
  connectHand();
  setInterval(checkHandStale, 250);
}
// Lets tests load the pure helpers in Node (`require('./static/app.js')`); browsers have no `module`.
if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    inverseMountPoint, inverseMountDir, mountPoint, colorToDepthPoint, colorToDepthDir,
    handToCloudPoint, handToCloudDir, HAND_BONES, OPENXR_JOINTS, jointFinger,
  };
}
