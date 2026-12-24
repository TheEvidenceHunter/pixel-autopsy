'use strict';
// Evidence-derived strings are inserted with textContent only (never innerHTML).
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
const store = { get(k) { try { return localStorage.getItem(k) || ''; } catch { return ''; } }, set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } } };
let lang = store.get('pa-lang-v2') || 'en';
const t = (k) => TEXT[lang][k];
const stage = $('stage'), view = $('view'), ctx = view.getContext('2d');
const FLAT = ['FFT spectrum', 'Residual spectrum peaks', 'Key-frame sheet'];
const state = { res: null, id: null, busy: false, orig: null, shown: null, pixels: null, map: null, mapName: '', mode: 'lens',
  zoom: 1, ox: 0, oy: 0, split: .5, lens: 110, mouse: null, drag: null, sel: null, focus: [], focusAt: 0, blink: false, probes: [], done: {} };

async function api(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) { const b = await res.json().catch(() => ({})); throw new Error(typeof b.detail === 'string' ? b.detail : `Request failed (${res.status})`); }
  return res.json();
}
const loadImage = (src) => new Promise((ok, fail) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => fail(new Error('Image failed to load')); i.src = src; });
function fail(message) { $('error').textContent = message; $('error').hidden = !message; }

/* ---------- language ---------- */
function applyLang() {
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';
  document.querySelectorAll('[data-t]').forEach((n) => { n.textContent = t(n.dataset.t); });
  $('langBtn').textContent = lang === 'ar' ? 'English' : 'العربية';
  document.querySelectorAll('[data-title]').forEach((n) => { n.title = t(n.dataset.title); n.setAttribute('aria-label', n.title); });
  setMode(state.mode); loadRecent();
  $('status').textContent = t(state.res ? 'done' : 'ready');
  if (state.res) { renderVerdict(); renderFindings(); renderCustody(); }
  renderProbes();
}
$('langBtn').onclick = () => { lang = lang === 'ar' ? 'en' : 'ar'; store.set('pa-lang-v2', lang); applyLang(); };
$('investigator').value = store.get('pa-name');
$('investigator').onchange = (e) => store.set('pa-name', e.target.value.trim());

/* ---------- intake and live analysis ---------- */
const drop = $('drop'), input = $('file');
drop.onclick = () => input.click();
drop.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } };
input.onchange = () => { if (input.files[0]) intake(input.files[0]); input.value = ''; };
window.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
window.addEventListener('dragleave', () => drop.classList.remove('over'));
window.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) intake(e.dataTransfer.files[0]); });
$('newBtn').onclick = () => { if (!state.busy) { reset(); document.body.classList.add('empty'); loadRecent(); $('status').textContent = t('ready'); } };

function reset() {
  Object.assign(state, { res: null, id: null, orig: null, shown: null, pixels: null, map: null, sel: null, focus: [], probes: [], done: {} });
  ['verdict', 'findings', 'custody', 'strip', 'meta', 'hex', 'refOut'].forEach((i) => $(i).replaceChildren());
  $('pdf').hidden = true; $('pipeline').hidden = true; stage.className = ''; fail(''); renderProbes(); draw();
}

function node(id) {
  let n = $('node-' + id);
  if (!n) { n = el('div', t('names')[id] || id, 'node run'); n.id = 'node-' + id; $('pipeline').append(n); }
  return n;
}

async function intake(file) {
  if (state.busy) return;
  const name = $('investigator').value.trim();
  if (!name) { fail(t('needName')); $('investigator').focus(); return; }
  store.set('pa-name', name);
  reset();
  state.busy = true;
  $('status').textContent = t('analysing');
  document.body.classList.remove('empty');
  const url = URL.createObjectURL(file);
  const media = document.createElement(file.type.startsWith('video') ? 'video' : 'img');
  Object.assign(media, { src: url, muted: true, loop: true, autoplay: true });
  $('preview').replaceChildren(media);
  $('preview').hidden = $('scan').hidden = false;
  FX.start();
  const began = performance.now();
  state.timer = setInterval(() => {
    const waiting = [...document.querySelectorAll('.node.run')].map((n) => n.textContent);
    $('status').textContent = `${t('analysing')}  ${Math.round(performance.now() - began)} ms  ${waiting.slice(0, 3).join(' | ')}`;
  }, 90);
  $('pipeline').replaceChildren(); $('pipeline').hidden = false;
  try {
    $('verdict').textContent = t('hashing');
    const form = new FormData();
    form.append('file', file); form.append('investigator', name);
    const record = await api('/api/evidence', { method: 'POST', body: form });
    $('verdict').textContent = `SHA-256 ${record.sha256.slice(0, 24)}…`;
    ['ela', 'prnu', 'fft', 'dl', 'cfa', 'cmfd', 'wavelet', 'lighting', 'metadata'].forEach(node);
    const res = await fetch(`/api/evidence/${record.evidence_id}/analyze-stream`, { method: 'POST' });
    if (!res.ok) throw new Error(`Request failed (${res.status})`);
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buffer = '', result = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n'); buffer = lines.pop();
      for (const line of lines) {
        const ev = JSON.parse(line);
        if (ev.error) throw new Error(ev.error);
        if (ev.result) result = ev.result;
        else { mark(ev.layer, ev.status, ev.level); FX.blip(ev.status, ev.level); await new Promise((r) => setTimeout(r, FX.calm ? 0 : 220)); }
      }
    }
    if (!result) throw new Error('The connection closed before the analysis finished.');
    await show(result);
  } catch (err) {
    fail(err.message); document.body.classList.add('empty'); $('pipeline').hidden = true; $('verdict').replaceChildren();
  } finally {
    state.busy = false;
    FX.stop(); clearInterval(state.timer);
    if (state.res) $('status').textContent = `${t('done')}  ${state.id}`;
    $('preview').hidden = $('scan').hidden = true; $('preview').replaceChildren(); URL.revokeObjectURL(url);
  }
}
function mark(id, status, level) { node(id).className = `node ${status !== 'ok' ? 'skip' : level === 'none' ? 'done' : `done ${level}`}`; }

/* ---------- results ---------- */
async function show(res) {
  state.res = res; state.id = res.evidence.evidence_id;
  $('status').textContent = `${t('done')}  ${state.id}`;
  state.orig = await loadImage(res.original);
  const c = el('canvas'); c.width = state.orig.width; c.height = state.orig.height;
  const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(state.orig, 0, 0);
  state.pixels = g.getImageData(0, 0, c.width, c.height);
  state.native = res.width / state.orig.width;
  $('channel').value = 'rgb'; state.shown = state.orig;
  $('pipeline').replaceChildren(); $('pipeline').hidden = false;
  res.layers.forEach((l) => mark(l.id, l.status, l.level));
  stage.className = res.verdict.key;

  $('strip').replaceChildren();
  res.layers.forEach((l) => Object.entries(l.maps).forEach(([title, uri]) => {
    const b = el('button'); const i = el('img'); i.src = uri; i.alt = '';
    b.append(i, title); b.dataset.map = title; b.onclick = () => selectMap(title, uri);
    $('strip').append(b);
  }));
  renderVerdict(); renderFindings(); renderCustody(); renderTech(); renderProbes();
  $('pdf').href = `/api/evidence/${state.id}/report.pdf`; $('pdf').hidden = false;
  const best = res.layers.filter((l) => l.level !== 'none' && Object.keys(l.maps).length).sort((a, b) => b.score - a.score)[0]
    || res.layers.find((l) => l.id === 'ela') || res.layers.find((l) => Object.keys(l.maps).length);
  fit();
  const [title, uri] = Object.entries(best.maps).pop();
  await selectMap(title, uri);
  if (best.regions.length) focusOn(best.regions);
}

async function selectMap(title, uri) {
  state.map = await loadImage(uri); state.mapName = title;
  document.querySelectorAll('#strip button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.map === title));
  draw();
}

function renderVerdict() {
  const v = state.res.verdict, p = Math.round(v.indicator_score * 100);
  const box = el('div', undefined, `result ${v.key}`), row = el('div', undefined, 'score'), segs = el('div', undefined, 'segs');
  for (let i = 0; i < 20; i++) segs.append(el('i', undefined, i < Math.ceil(p / 5) ? 'on' : ''));
  row.append(el('b', String(p)), segs);
  const words = el('div', undefined, 'words');
  words.append(el('h2', t('v')[v.key]), el('p', t('say')[v.key]));
  const meter = el('div', undefined, 'meterbox');
  meter.append(row, el('small', t('score')));
  box.append(words, meter);
  $('verdict').replaceChildren(box);
  const num = row.firstChild, t0 = performance.now();
  if (!FX.calm) (function step(now) {
    const k = Math.min(1, Math.max(0, (now - t0) / 1100));
    num.textContent = Math.round(p * (1 - (1 - k) ** 3));
    [...segs.children].forEach((s, i) => s.classList.toggle('on', i < Math.ceil(p * k / 5)));
    if (k < 1) requestAnimationFrame(step);
  })(t0);
}

function renderFindings() {
  const order = { flag: 0, review: 1, none: 2 };
  const layers = [...state.res.layers].sort((a, b) => (a.status !== 'ok') - (b.status !== 'ok') || order[a.level] - order[b.level]);
  $('findings').replaceChildren(...layers.map((l) => {
    const key = l.status !== 'ok' ? l.status : l.score === null ? 'info' : l.level === 'none' ? 'pass' : l.level;
    const card = el('button', undefined, `finding ${key === 'review' ? 'review-l' : key}`);
    const top = el('span', undefined, 'top');
    top.append(el('span', t('names')[l.id] || l.name), el('span', t('st')[key], 'state'));
    if (l.metrics.elapsed_ms !== undefined) card.title = `${l.metrics.elapsed_ms} ms`;
    card.append(top, el('p', t('about')[l.id] || ''), ...l.findings.map((f) => el('p', f, 'raw')));
    card.onclick = () => {
      const open = !card.classList.contains('open');
      document.querySelectorAll('.finding.open').forEach((n) => n.classList.remove('open'));
      card.classList.toggle('open', open);
      const entry = Object.entries(l.maps).pop();
      if (entry) selectMap(...entry);
      if (l.regions.length) focusOn(l.regions); else { state.focus = []; fit(); }
    };
    return card;
  }));
}

function renderCustody() {
  const r = state.res.evidence, list = el('dl');
  [['Evidence ID', r.evidence_id], [t('investigator'), r.investigator], ['File', r.file_name], ['Bytes', r.size_bytes], ['MIME', r.mime_type],
   ['UTC', r.received_utc], ['SHA-256', r.sha256], ['SHA-512', r.sha512]].forEach(([k, v]) => list.append(el('dt', k), el('dd', String(v))));
  const check = el('button', t('verify')), out = el('p');
  const say = (v) => { const ok = v.file_intact && v.log_chain_intact; out.textContent = ok ? t('intact') : t('broken'); out.style.color = ok ? 'var(--green)' : 'var(--red)'; };
  if (state.res.integrity) say(state.res.integrity);
  check.onclick = async () => { try { say(await api(`/api/evidence/${state.id}/verify`)); } catch (e) { fail(e.message); } };
  $('custody').replaceChildren(check, out, list);
}

function renderTech() {
  const meta = state.res.layers.find((l) => l.id === 'metadata'), m = meta.metrics;
  if (!m.hex_header) return;
  const c2 = m.c2pa || {}, j = m.jpeg || {};
  const rows = [['Format', `${m.image.format || '-'} ${state.res.width}x${state.res.height}`],
    ['C2PA', c2.present ? `present, ${c2.validation_state || 'not validated'}` : 'none'], ['Signer', c2.signer],
    ['Declares AI', c2.present ? (c2.declares_ai ? 'YES' : 'no') : null], ['JPEG quality', j.closest_ijg_quality], ['Encoder', j.heuristic_signature],
    ['AI markers', (m.generator_markers || []).join(', ') || 'none'], ['Editing software', (m.editor_markers || []).join(', ') || 'none'],
    ...Object.entries(m.exif || {}), ['SynthID', m.synthid]];
  $('meta').textContent = rows.filter(([, v]) => v !== null && v !== undefined).map(([k, v]) => `${k}: ${v}`).join('\n');
  $('hex').textContent = m.hex_header;
  api('/api/benchmark').then((b) => {
    const lines = b.layers.map((x) => `${x.layer}: FPR ${x.false_positive_rate}, detection ${x.detection_rate}, AUC ${x.auc}`);
    $('meta').textContent += `\n\n${t('bench')}\n${lines.length ? lines.join('\n') : t('noBench')}`;
  }).catch((e) => fail(e.message));
}

function renderProbes() {
  const list = $('probeList');
  if (!state.probes.length) { list.replaceChildren(el('p', t('emptyProbes'))); return; }
  list.replaceChildren(el('p', t('probeHint')), ...state.probes.map((p, i) => {
    const card = el('div', undefined, 'probe'); card.tabIndex = 0;
    card.append(el('strong', `#${state.probes.length - i}  ${p.note}`));
    for (const [k, m] of Object.entries(p.metrics)) {
      const odd = k !== 'brightness' && (m.percentile <= 5 || m.percentile >= 95);
      const row = el('div', undefined, `meter${odd ? ' odd' : ''}`), bar = el('i');
      bar.style.setProperty('--p', `${m.percentile}%`); bar.dir = 'ltr';
      row.append(el('span', t(k)), bar, el('span', String(m.percentile)));
      card.append(row);
    }
    card.onclick = () => focusOn([p.region]);
    return card;
  }));
}

/* ---------- tabs, cases ---------- */
function openTab(name) {
  document.querySelectorAll('#tabs button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.tab === name));
  document.querySelectorAll('.tab').forEach((n) => { n.hidden = n.id !== name; });
}
$('tabs').onclick = (e) => { if (e.target.dataset.tab) openTab(e.target.dataset.tab); };
async function openCase(id) {
  $('casesDlg').close();
  if (state.busy) return;
  try {
    const res = await api(`/api/evidence/${id}/result`), log = await api(`/api/evidence/${id}/custody`);
    reset(); document.body.classList.remove('empty');
    state.probes = log.log.filter((e) => e.action === 'REGION_PROBE').map((e) => e.details).reverse();
    await show(res);
  } catch (e) { fail(e.message); }
}
function caseTable(cases) {
  if (!cases.length) return el('p', t('noCases'), 'formats');
  const table = el('table'), head = el('tr'), body = el('tbody');
  ['file', 'received', 'result'].forEach((k) => head.append(el('th', t(k))));
  cases.forEach((c) => {
    const row = el('tr'); row.tabIndex = 0;
    const result = el('td'); result.append(el('span', `${Math.round(c.score * 100)}  ${t('v')[c.verdict]}`, `tag ${c.verdict}`));
    row.append(el('td', c.file_name), el('td', c.received_utc.slice(0, 16).replace('T', ' '), 'num'), result);
    row.onclick = () => openCase(c.evidence_id);
    row.onkeydown = (e) => { if (e.key === 'Enter') openCase(c.evidence_id); };
    body.append(row);
  });
  const thead = el('thead'); thead.append(head); table.append(thead, body);
  return table;
}
async function loadRecent() {
  try { $('recent').replaceChildren(caseTable(await api('/api/cases'))); } catch (e) { fail(e.message); }
}
$('casesBtn').onclick = async () => {
  try { $('caseList').replaceChildren(caseTable(await api('/api/cases'))); $('casesDlg').showModal(); } catch (e) { fail(e.message); }
};
$('closeCases').onclick = () => $('casesDlg').close();

/* ---------- viewer ---------- */
function setMode(mode) {
  state.mode = mode;
  $('opacity').hidden = mode !== 'fade';
  document.querySelectorAll('#modes button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.mode === mode));
  $('help').textContent = t('help' + mode[0].toUpperCase() + mode.slice(1));
  if (mode === 'probe') openTab('probes');
  draw();
}
$('modes').onclick = (e) => { const b = e.target.closest('[data-mode]'); if (b) setMode(b.dataset.mode); };
setInterval(() => { state.blink = !state.blink; if (state.mode === 'blink') draw(); }, 700);

const fitZoom = () => Math.min(view.clientWidth / state.orig.width, view.clientHeight / state.orig.height, 8);
function fit() {
  if (!state.orig) return;
  state.zoom = fitZoom();
  state.ox = (view.clientWidth - state.orig.width * state.zoom) / 2;
  state.oy = (view.clientHeight - state.orig.height * state.zoom) / 2;
  draw();
}
function setZoom(z, cx = view.clientWidth / 2, cy = view.clientHeight / 2) {
  if (!state.orig) return;
  z = Math.min(8 / state.native, Math.max(Math.min(fitZoom(), 1 / state.native), z));
  state.ox = cx - (cx - state.ox) * z / state.zoom; state.oy = cy - (cy - state.oy) * z / state.zoom; state.zoom = z;
  draw();
}
$('fitBtn').onclick = () => { state.focus = []; fit(); };
$('zoomInBtn').onclick = () => setZoom(state.zoom * 1.5);
$('zoomOutBtn').onclick = () => setZoom(state.zoom / 1.5);

// glide to the flagged regions and pulse their outlines
function focusOn(regions) {
  state.focus = regions; state.focusAt = performance.now();
  const n = state.native, x0 = Math.min(...regions.map((r) => r.x)) / n, y0 = Math.min(...regions.map((r) => r.y)) / n;
  const x1 = Math.max(...regions.map((r) => r.x + r.w)) / n, y1 = Math.max(...regions.map((r) => r.y + r.h)) / n;
  const z = Math.max(fitZoom(), Math.min(view.clientWidth / (x1 - x0), view.clientHeight / (y1 - y0), 4 / n) * .7);
  const from = [state.zoom, state.ox, state.oy];
  const to = [z, view.clientWidth / 2 - (x0 + x1) / 2 * z, view.clientHeight / 2 - (y0 + y1) / 2 * z];
  const start = state.focusAt;
  (function step(now) {
    if (state.focusAt !== start) return;
    const age = Math.max(0, now - start), k = Math.min(1, age / 600), e = 1 - (1 - k) ** 3;
    if (k < 1 || !state.moved) [state.zoom, state.ox, state.oy] = from.map((v, i) => v + (to[i] - v) * e);
    state.moved = k >= 1;
    draw();
    if (k < 1) requestAnimationFrame(step);
  })(start);
}

function drawMap(iw, ih) {
  if (FLAT.includes(state.mapName)) {
    ctx.fillStyle = '#05070d'; ctx.fillRect(state.ox, state.oy, iw, ih);
    const s = Math.min(iw / state.map.width, ih / state.map.height);
    ctx.drawImage(state.map, state.ox + (iw - state.map.width * s) / 2, state.oy + (ih - state.map.height * s) / 2, state.map.width * s, state.map.height * s);
  } else ctx.drawImage(state.map, state.ox, state.oy, iw, ih);
}

function draw() {
  const dpr = window.devicePixelRatio || 1, w = view.clientWidth, h = view.clientHeight;
  if (view.width !== Math.round(w * dpr) || view.height !== Math.round(h * dpr)) { view.width = Math.round(w * dpr); view.height = Math.round(h * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  $('zoomOut').textContent = state.orig ? `${Math.round(state.zoom / state.native * 100)}%` : '—';
  if (!state.shown) return;
  const iw = state.orig.width * state.zoom, ih = state.orig.height * state.zoom;
  ctx.imageSmoothingEnabled = state.zoom < 1;
  ctx.drawImage(state.shown, state.ox, state.oy, iw, ih);
  if (state.map) {
    if (state.mode === 'split') {
      const x = w * state.split;
      ctx.save(); ctx.beginPath(); ctx.rect(x, 0, w - x, h); ctx.clip(); drawMap(iw, ih); ctx.restore();
      ctx.fillStyle = '#EF4444'; ctx.fillRect(x - 1, 0, 2, h); ctx.beginPath(); ctx.arc(x, h / 2, 10, 0, 7); ctx.fill();
    } else if (state.mode === 'blink' && state.blink) drawMap(iw, ih);
    else if (state.mode === 'fade') { ctx.save(); ctx.globalAlpha = $('opacity').value / 100; drawMap(iw, ih); ctx.restore(); }
    else if (state.mode === 'lens' && state.mouse) {
      const [mx, my] = state.mouse;
      ctx.save(); ctx.beginPath(); ctx.arc(mx, my, state.lens, 0, 7); ctx.clip(); drawMap(iw, ih); ctx.restore();
      ctx.strokeStyle = '#F8FAFC'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(mx, my, state.lens, 0, 7); ctx.stroke();
    }
  }
  const now = performance.now(), lock = FX.calm ? 1 : Math.min(1, (now - state.focusAt) / 500);
  const gap = (1 - lock) * 60 + (FX.calm ? 4 : 4 + 2 * Math.sin(now / 220));
  ctx.strokeStyle = '#EF4444'; ctx.shadowColor = '#EF4444'; ctx.shadowBlur = 10;
  state.focus.forEach((r, i) => {
    const x = state.ox + r.x / state.native * state.zoom - gap, y = state.oy + r.y / state.native * state.zoom - gap;
    const rw = r.w / state.native * state.zoom + gap * 2, rh = r.h / state.native * state.zoom + gap * 2, c = Math.min(22, rw / 3, rh / 3);
    ctx.lineWidth = 3; ctx.beginPath();
    for (const [px, py, sx, sy] of [[x, y, 1, 1], [x + rw, y, -1, 1], [x, y + rh, 1, -1], [x + rw, y + rh, -1, -1]]) { ctx.moveTo(px + sx * c, py); ctx.lineTo(px, py); ctx.lineTo(px, py + sy * c); }
    ctx.stroke();
    ctx.fillStyle = '#EF4444'; ctx.font = '600 12px monospace'; ctx.textAlign = 'left'; ctx.fillText(`TARGET ${i + 1}`, x, y - 6);
  });
  ctx.shadowBlur = 0;
  if (state.sel) { const [a, b, c, d] = state.sel; ctx.setLineDash([6, 4]); ctx.strokeStyle = '#F8FAFC'; ctx.lineWidth = 2; ctx.strokeRect(a, b, c - a, d - b); ctx.setLineDash([]); }
  if (state.res) rulers(w, h);
  if (state.map) {
    ctx.font = '12px monospace'; ctx.textAlign = 'right'; ctx.lineWidth = 3; ctx.strokeStyle = '#05070d';
    ctx.strokeText(state.mapName, w - 8, 34); ctx.fillStyle = '#EF4444'; ctx.fillText(state.mapName, w - 8, 34);
  }
}
$('opacity').oninput = () => draw();
new ResizeObserver(() => draw()).observe(stage);

// pixel rulers in original image coordinates
function rulers(w, h) {
  const scale = state.zoom / state.native, step = [10, 20, 50, 100, 200, 500, 1000, 2000].find((s) => s * scale >= 60) || 5000;
  ctx.fillStyle = 'rgba(7,9,13,.88)'; ctx.fillRect(0, 0, w, 18); ctx.fillRect(0, 0, 30, h);
  ctx.strokeStyle = '#64748B'; ctx.fillStyle = '#94A3B8'; ctx.lineWidth = 1; ctx.font = '9px monospace'; ctx.textAlign = 'left';
  ctx.beginPath();
  for (let v = 0; v <= state.res.width; v += step / 5) {
    const x = state.ox + v * scale, major = v % step === 0;
    if (x < 30 || x > w) continue;
    ctx.moveTo(x, 18); ctx.lineTo(x, major ? 8 : 14); if (major) ctx.fillText(v, x + 3, 9);
  }
  for (let v = 0; v <= state.res.height; v += step / 5) {
    const y = state.oy + v * scale, major = v % step === 0;
    if (y < 18 || y > h) continue;
    ctx.moveTo(30, y); ctx.lineTo(major ? 20 : 26, y); if (major) ctx.fillText(v, 1, y - 2);
  }
  ctx.stroke();
}

view.addEventListener('wheel', (e) => {
  if (!state.orig) return;
  e.preventDefault();
  const d = e.deltaY || e.deltaX;
  if (e.shiftKey) { state.lens = Math.min(320, Math.max(40, state.lens - d * .2)); draw(); }
  else setZoom(state.zoom * Math.exp(-d * .0015), e.offsetX, e.offsetY);
}, { passive: false });

view.onpointerdown = (e) => {
  if (!state.orig) return;
  view.setPointerCapture(e.pointerId);
  state.mouse = [e.offsetX, e.offsetY];
  if (state.mode === 'probe') state.drag = { box: [e.offsetX, e.offsetY] };
  else if (state.mode === 'split' && Math.abs(e.offsetX - view.clientWidth * state.split) < 18) state.drag = { split: true };
  else state.drag = { x: e.offsetX - state.ox, y: e.offsetY - state.oy };
  draw();
};
view.onpointermove = (e) => {
  state.mouse = [e.offsetX, e.offsetY];
  const d = state.drag;
  if (d) {
    if (d.box) state.sel = [...d.box, e.offsetX, e.offsetY];
    else if (d.split) state.split = Math.min(1, Math.max(0, e.offsetX / view.clientWidth));
    else { state.ox = e.offsetX - d.x; state.oy = e.offsetY - d.y; state.moved = true; }
  }
  readout(e.offsetX, e.offsetY); draw();
};
view.onpointerup = async () => {
  const d = state.drag, s = state.sel; state.drag = null; state.sel = null;
  if (!d || !d.box || !s || !state.id) { draw(); return; }
  const n = state.native, px = (v) => Math.round((v - state.ox) / state.zoom * n), py = (v) => Math.round((v - state.oy) / state.zoom * n);
  const x0 = Math.max(0, px(Math.min(s[0], s[2]))), y0 = Math.max(0, py(Math.min(s[1], s[3])));
  const body = { x: x0, y: y0, w: px(Math.max(s[0], s[2])) - x0, h: py(Math.max(s[1], s[3])) - y0, note: $('note').value };
  draw();
  try {
    const out = await api(`/api/evidence/${state.id}/probe`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    state.probes.unshift(out); state.focus = [out.region]; state.focusAt = performance.now(); $('note').value = '';
    fail(''); renderProbes(); openTab('probes'); draw();
  } catch (err) { fail(err.message); }
};
view.onpointercancel = () => { state.drag = null; state.sel = null; draw(); };
view.onpointerleave = () => { state.mouse = null; $('tip').hidden = true; draw(); };

function readout(sx, sy) {
  const tip = $('tip');
  if (!state.pixels) { tip.hidden = true; return; }
  const x = Math.floor((sx - state.ox) / state.zoom), y = Math.floor((sy - state.oy) / state.zoom), { width, height, data } = state.pixels;
  if (x < 0 || y < 0 || x >= width || y >= height) { tip.hidden = true; return; }
  const i = (y * width + x) * 4, [r, g, b] = [data[i], data[i + 1], data[i + 2]], c = convert(r, g, b);
  tip.textContent = `X ${Math.floor(x * state.native)}  Y ${Math.floor(y * state.native)}   RGB ${r} ${g} ${b}   YCbCr ${Math.round(c.y)} ${Math.round(c.cb)} ${Math.round(c.cr)}   HSV ${Math.round(c.h)} ${Math.round(c.s * 100)} ${Math.round(c.v * 100)}`;
  tip.hidden = false;
}
function convert(r, g, b) {
  const max = Math.max(r, g, b), d = max - Math.min(r, g, b);
  let h = 0;
  if (d) h = max === r ? ((g - b) / d + 6) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return { y: .299 * r + .587 * g + .114 * b, cb: 128 - .168736 * r - .331264 * g + .5 * b, cr: 128 + .5 * r - .418688 * g - .081312 * b,
    h: h * 60, s: max ? d / max : 0, v: max / 255 };
}
$('channel').onchange = (e) => {
  const mode = e.target.value;
  if (!state.pixels) return;
  if (mode === 'rgb') { state.shown = state.orig; draw(); return; }
  const { data, width, height } = state.pixels, out = new ImageData(width, height);
  for (let i = 0; i < data.length; i += 4) {
    const [r, g, b] = [data[i], data[i + 1], data[i + 2]];
    let v = mode === 'r' ? r : mode === 'g' ? g : mode === 'b' ? b : null;
    if (v === null) { const c = convert(r, g, b); v = mode === 'h' ? c.h * 255 / 360 : mode === 's' || mode === 'v' ? c[mode] * 255 : c[mode]; }
    out.data[i] = out.data[i + 1] = out.data[i + 2] = v; out.data[i + 3] = 255;
  }
  const c = el('canvas'); c.width = width; c.height = height; c.getContext('2d').putImageData(out, 0, 0);
  state.shown = c; draw();
};
document.addEventListener('keydown', (e) => {
  if (e.target.matches('input,select') || e.ctrlKey || e.metaKey || $('casesDlg').open) return;
  const mode = { Digit1: 'lens', Digit2: 'split', Digit3: 'blink', Digit4: 'probe' }[e.code];
  if (mode) setMode(mode); else if (e.code === 'KeyF') fit();
});
applyLang();
$('expertBtn').onclick = () => {
  const on = document.body.classList.toggle('expert');
  $('expertBtn').setAttribute('aria-pressed', on);
  if (!on) { openTab('findings'); $('channel').value = 'rgb'; state.shown = state.orig; }
  draw();
};
(function live() { if (state.focus.length && !FX.calm && !document.hidden) draw(); requestAnimationFrame(live); })();

$('refBtn').onclick = () => $('refFiles').click();
$('refFiles').onchange = async (e) => {
  const files = [...e.target.files]; e.target.value = '';
  if (!files.length || !state.id) return;
  const id = state.id, form = new FormData();
  files.forEach((f) => form.append('files', f));
  $('refOut').replaceChildren(el('p', t('working')));
  try {
    const out = await api(`/api/evidence/${id}/reference`, { method: 'POST', body: form });
    if (state.id !== id) return;
    const list = el('dl');
    [['PCE', out.pce === null ? '-' : `${out.pce} / ${out.pce_threshold}`], ['PRNU', `${out.prnu_references_used}/${out.references.length}`],
     ['JPEG DQT', out.identical_jpeg_tables], ['EXIF', out.same_exif_camera]].forEach(([k, v]) => list.append(el('dt', k), el('dd', String(v))));
    $('refOut').replaceChildren(el('h2', t('refMatch')[out.prnu_result]), list, ...out.notes.map((n) => { const p = el('p', n); p.dir = 'auto'; return p; }));
  } catch (err) { $('refOut').replaceChildren(); fail(err.message); }
};
