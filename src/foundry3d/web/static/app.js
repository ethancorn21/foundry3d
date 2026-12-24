import { Viewer } from '/static/viewer.js';
import { Materializer } from '/static/materialize.js';

const $ = (id) => document.getElementById(id);
const memory = (() => {
  const spare = new Map();
  try {
    window.localStorage.setItem('foundry3d.probe', '1');
    window.localStorage.removeItem('foundry3d.probe');
    return window.localStorage;
  } catch {
    return { getItem: (key) => spare.get(key) ?? null, setItem: (key, value) => spare.set(key, value) };
  }
})();

const FINISHED = ['done', 'failed', 'cancelled'];
const LIVE = ['running', 'queued', 'awaiting_approval'];
const COMPLETE = ['done', 'cached', 'skipped'];
const WEIGHTS = { reference: 10, cutout: 2, camera: 1, vision: 2, shape: 38, decode: 6, texture: 24, finish: 17, build: 40, attach: 4 };
const BRUSH_KINDS = ['touchup', 'part'];
const MODES = [
  { name: 'auto', label: 'Auto', review: false },
  { name: 'review', label: 'Review image', review: true },
];
const QUALITIES = [
  { name: 'draft', label: 'Draft', options: { tris: 10000, texture_res: 1024, voxels: 1024 } },
  { name: 'standard', label: 'Standard', options: { tris: 20000, texture_res: 2048, voxels: 1536 } },
  { name: 'high', label: 'High', options: { tris: 50000, texture_res: 2048, voxels: 1536 } },
  { name: 'ultra', label: 'Ultra', options: { tris: 120000, texture_res: 4096, voxels: 1536 } },
];
const IMAGE_TYPES = /^image\/(png|jpeg|webp)$/;
const PROMPT_MAX = 168;
const ALERT_LINGER = 8000;
const AUTO_SWATCH = 'conic-gradient(#5d8ff5, #6cc6c2, #9b82f3, #d97aa6, #5d8ff5)';
const PRESETS = [
  { name: 'native', label: 'Auto', aliases: ['auto', 'native', 'native-pbr'], swatch: AUTO_SWATCH },
  { name: 'bronze', label: 'Bronze', aliases: [], swatch: '#70502f' },
  { name: 'marble', label: 'Marble', aliases: [], swatch: '#e6e0d6' },
  { name: 'terracotta', label: 'Terracotta', aliases: [], swatch: '#b86645' },
  { name: 'aged-wood', label: 'Wood', aliases: ['wood', 'aged-wood'], swatch: '#6b472b' },
  { name: 'iron', label: 'Iron', aliases: [], swatch: '#4d4d4f' },
  { name: 'limestone', label: 'Limestone', aliases: ['stone'], swatch: '#ccbd9e' },
  { name: 'gold', label: 'Gold', aliases: [], swatch: '#f2b852' },
  { name: 'glass', label: 'Glass', aliases: ['crystal'], swatch: 'radial-gradient(circle at 35% 30%, #ffffff 0%, #c8e0ff 55%, #7b9bc4 100%)' },
];
const BRUSHES = [
  { name: 's', radius: 8 },
  { name: 'm', radius: 18 },
  { name: 'l', radius: 36 },
];
const STROKE = 'rgba(107, 158, 255, 0.48)';
const WORDS = {
  create: { placeholder: 'Describe an object…', go: 'Create', going: 'Creating…' },
  brush: { placeholder: 'Describe the change (optional)…', go: 'Touch up', going: 'Touching up…' },
  part: { placeholder: 'Describe this part (optional)…', go: 'Rebuild part', going: 'Rebuilding…' },
  review: { create: ['Happy with this picture?', 'Continue'], touchup: ['Apply this change?', 'Apply'], part: ['Happy with this part?', 'Attach'] },
};
const SAY = {
  failed: "Couldn't generate that. Try again.",
  touchup: "Couldn't touch that up. Paint over the object and try again.",
  part: "Couldn't rebuild that part. Paint over the part and try again.",
  start: "Couldn't start that. Try again.",
  offline: "Couldn't reach foundry3d. Check that it's running.",
  file: 'Use a PNG, JPEG, or WebP image.',
  image: "That image couldn't be used. Try another.",
  open: "Couldn't open that creation.",
  webgl: "3D preview isn't available in this browser.",
  load: 'Something went wrong. Reload to try again.',
  connect: "Couldn't connect. Check the address and try again.",
  switch: "Couldn't switch. Try again.",
};
const GPU_SAY = { ready: 'Ready', local: 'Not ready', remote: 'Offline' };

const state = { upload: null, job: null, current: null, assets: [], asset: null, fed: 0, watching: false, building: false, progress: 0, timer: null, source: null, options: [], highlight: -1, mode: MODES[0], quality: QUALITIES[1], acting: false };
const status = { viewer: 'idle', asset: null, triangles: null, errors: [], warnings: [], build: 'idle', stage: null, stages: [], alert: null, gpu: null };
const gpu = { info: null, pane: 'local', busy: false, chosen: false, opener: null };
const brush = { on: false, painting: false, painted: false, active: false, size: BRUSHES[1], last: null, pointer: null, draft: '', kind: null, mode: 'touchup', waiting: null, scanning: false, mask: document.createElement('canvas') };
status.brush = { on: false, painted: false, mode: 'touchup' };
window.foundry3d = status;
window.addEventListener('error', (event) => status.errors.push(String(event.message)));
window.addEventListener('unhandledrejection', (event) => status.errors.push(String(event.reason?.message || event.reason)));

class Refused extends Error {
  constructor(code, detail = '') {
    super(`request refused (${code})`);
    this.code = code;
    this.detail = detail;
  }
}

let viewer = null;
try {
  viewer = new Viewer($('canvas'));
} catch (problem) {
  status.viewer = 'unavailable';
  status.warnings.push(String(problem?.message || problem));
}

const materializer = viewer ? new Materializer(viewer, staged) : null;

function staged(entry) {
  if (entry.problem) {
    status.warnings.push(`${entry.kind}: ${entry.problem}`);
    return;
  }
  status.stage = { kind: entry.kind, index: entry.index, settled: entry.settled };
  if (entry.settled) status.stages.push(entry.kind);
}

function note(problem) {
  status.errors.push(String(problem?.message || problem));
}

function element(tag, properties = {}, children = []) {
  const node = Object.assign(document.createElement(tag), properties);
  for (const child of [].concat(children)) node.append(child);
  return node;
}

async function api(path, body) {
  let response;
  try {
    response = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined);
  } catch {
    throw new Refused(0);
  }
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (payload.error) status.warnings.push(String(payload.error));
    throw new Refused(response.status, payload.error ? String(payload.error) : '');
  }
  return payload;
}

let alertTimer = null;

function say(text, sticky = false) {
  window.clearTimeout(alertTimer);
  status.alert = text || null;
  $('alert').hidden = !text;
  if (!text) return;
  $('alert-text').textContent = text;
  if (!sticky) alertTimer = window.setTimeout(() => say(null), ALERT_LINGER);
}

function humanize(name) {
  const words = String(name).replace(/-\d+$/, '').replace(/[-_]+/g, ' ').trim();
  return words ? words[0].toUpperCase() + words.slice(1) : 'Untitled';
}

function keyOf(text) {
  return text.trim().toLowerCase().replace(/[_\s]+/g, '-');
}

function presetFor(text) {
  const key = keyOf(text);
  if (!key) return PRESETS[0];
  return PRESETS.find((preset) => preset.name === key || keyOf(preset.label) === key || preset.aliases.includes(key)) || null;
}

function chosenMaterial() {
  const text = $('material-input').value.trim();
  const preset = presetFor(text);
  if (preset) return { material: preset.name };
  if (state.upload) return { material: 'native' };
  return { material: 'native', material_prompt: text };
}

function paintSwatch() {
  const preset = presetFor($('material-input').value);
  $('material-swatch').style.background = preset ? preset.swatch : '';
  $('material-swatch').classList.toggle('custom', !preset);
}

function remember() {
  memory.setItem('foundry3d.material', $('material-input').value.trim());
}

function setMaterial(text) {
  $('material-input').value = text;
  paintSwatch();
  remember();
}

function restoreMaterial() {
  const saved = memory.getItem('foundry3d.material') || '';
  const preset = presetFor(saved);
  setMaterial(!preset ? saved : preset.name === 'native' ? '' : preset.label);
}

function menuOpen() {
  return !$('material-menu').hidden;
}

function filtered() {
  const text = $('material-input').value.trim().toLowerCase();
  if (!text || state.upload || presetFor(text)) return PRESETS;
  return PRESETS.filter((preset) => preset.label.toLowerCase().includes(text) || preset.aliases.some((alias) => alias.includes(text)));
}

function renderMenu() {
  state.options = filtered();
  const current = presetFor($('material-input').value);
  if (state.highlight >= state.options.length) state.highlight = state.options.length - 1;
  $('material-menu').replaceChildren(...state.options.map((preset, index) => {
    const option = element('div', { className: 'option', id: `material-option-${preset.name}`, role: 'option' }, [
      element('i', { className: 'swatch', style: `background:${preset.swatch}` }),
      element('span', { textContent: preset.label }),
    ]);
    option.setAttribute('aria-selected', String(current === preset));
    option.classList.toggle('active', index === state.highlight);
    option.addEventListener('mousedown', (event) => event.preventDefault());
    option.addEventListener('click', () => pick(preset));
    option.addEventListener('mousemove', () => {
      if (state.highlight === index) return;
      state.highlight = index;
      renderMenu();
    });
    return option;
  }));
  const active = state.options[state.highlight];
  if (active) $('material-input').setAttribute('aria-activedescendant', `material-option-${active.name}`);
  else $('material-input').removeAttribute('aria-activedescendant');
  return state.options.length > 0;
}

function openMenu() {
  const any = renderMenu();
  $('material-menu').hidden = !any;
  $('material-box').classList.toggle('open', any);
  $('material-input').setAttribute('aria-expanded', String(any));
}

function closeMenu() {
  state.highlight = -1;
  $('material-menu').hidden = true;
  $('material-box').classList.remove('open');
  $('material-input').setAttribute('aria-expanded', 'false');
  $('material-input').removeAttribute('aria-activedescendant');
}

function pick(preset) {
  setMaterial(preset.name === 'native' ? '' : preset.label);
  closeMenu();
}

function moveHighlight(by) {
  if (!menuOpen()) {
    openMenu();
    if (!menuOpen()) return;
  }
  const count = state.options.length;
  state.highlight = state.highlight < 0 ? (by > 0 ? 0 : count - 1) : (state.highlight + by + count) % count;
  renderMenu();
  document.getElementById(`material-option-${state.options[state.highlight].name}`)?.scrollIntoView({ block: 'nearest' });
}

function materialKeys(event) {
  if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
    event.preventDefault();
    moveHighlight(event.key === 'ArrowDown' ? 1 : -1);
  } else if (event.key === 'Enter') {
    event.preventDefault();
    if (event.isComposing) return;
    if (menuOpen() && state.options[state.highlight]) pick(state.options[state.highlight]);
    else if (menuOpen()) closeMenu();
    else $('create').requestSubmit();
  } else if (event.key === 'Escape' && menuOpen()) {
    event.preventDefault();
    closeMenu();
  }
}

function growPrompt() {
  const box = $('prompt');
  box.style.height = 'auto';
  box.style.height = `${Math.min(box.scrollHeight, PROMPT_MAX)}px`;
}

function takeFile(file) {
  if (!file) return;
  if (!IMAGE_TYPES.test(file.type)) {
    say(SAY.file);
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    state.upload = { name: file.name, data: reader.result };
    $('image-thumb').src = reader.result;
    $('image-name').textContent = file.name;
    $('image-name').title = file.name;
    $('image-chip').hidden = false;
    $('prompt').hidden = true;
    $('material-input').readOnly = true;
    $('mode-toggle').hidden = true;
    $('create').classList.add('with-image');
    if (!presetFor($('material-input').value)) setMaterial('');
    say(null);
  };
  reader.onerror = () => say(SAY.image);
  reader.readAsDataURL(file);
}

function clearImage() {
  state.upload = null;
  $('file').value = '';
  $('image-thumb').removeAttribute('src');
  $('image-chip').hidden = true;
  $('prompt').hidden = false;
  $('material-input').readOnly = false;
  $('mode-toggle').hidden = false;
  $('create').classList.remove('with-image');
  growPrompt();
  $('prompt').focus();
}

function words() {
  if (!brush.on && !brush.active) return WORDS.create;
  return (brush.kind || brush.mode) === 'part' ? WORDS.part : WORDS.brush;
}

function busy(on) {
  $('go').disabled = on || (brush.on && !brush.painted);
  $('go').textContent = on ? words().going : words().go;
  $('create').classList.toggle('busy', on);
  $('brush-toggle').disabled = on;
  if (!on) review(null);
}

function weighted(stages) {
  let total = 0;
  let reached = 0;
  for (const stage of stages) {
    const weight = WEIGHTS[stage.key] ?? 1;
    total += weight;
    if (COMPLETE.includes(stage.status)) reached += weight;
    else if (stage.status === 'running') reached += weight * Math.min(Math.max(stage.progress ?? 0.04, 0.02), 0.97);
  }
  return total ? reached / total : 0;
}

function progress(job) {
  const bar = $('progress-bar');
  bar.hidden = false;
  const waiting = job.status === 'queued' || !job.stages?.length;
  bar.classList.toggle('waiting', waiting);
  bar.classList.toggle('live', job.status === 'running');
  if (waiting) return;
  const share = job.status === 'done' ? 1 : weighted(job.stages);
  state.progress = Math.max(state.progress, Math.min(share, 1));
  bar.firstElementChild.style.width = `${(state.progress * 100).toFixed(1)}%`;
}

function showPreview(job) {
  const card = $('touchup-preview');
  card.hidden = !job;
  card.classList.remove('comparing');
  if (!job) return;
  for (const [ident, url] of [['touchup-after', job.touchup_preview], ['touchup-before', job.touchup_before]]) {
    if (url && $(ident).dataset.url !== url) {
      $(ident).dataset.url = url;
      $(ident).src = url;
    }
  }
}

function review(job) {
  const pausing = Boolean(job) && job.status === 'awaiting_approval';
  const kind = job?.kind || brush.kind;
  const touching = BRUSH_KINDS.includes(kind);
  const [question, yes] = touching ? WORDS.review[kind] : WORDS.review.create;
  $('approval-text').textContent = question;
  $('approval-continue').textContent = yes;
  if (pausing && touching && job.touchup_preview) brush.waiting = job;
  showPreview(pausing && touching ? brush.waiting : null);
  $('approval').hidden = !pausing;
  $('create').classList.toggle('reviewing', pausing);
  for (const ident of ['approval-continue', 'approval-retry', 'approval-cancel']) $(ident).disabled = state.acting;
  if (pausing && !$('approval').contains(document.activeElement)) $('approval-continue').focus({ preventScroll: true });
}

async function act(verb) {
  const ident = state.job;
  if (!ident || state.acting) return;
  state.acting = true;
  review({ status: 'awaiting_approval' });
  try {
    const job = await api(`/api/jobs/${ident}/${verb}`, {});
    if (verb === 'retry') state.progress = 0;
    state.acting = false;
    onJob(job);
  } catch (problem) {
    note(problem);
    state.acting = false;
    say(problem.code === 0 ? SAY.offline : SAY.start);
    review({ status: 'awaiting_approval' });
  }
}

function paintMode() {
  $('mode-label').textContent = state.mode.label;
  $('mode-toggle').setAttribute('aria-pressed', String(state.mode.review));
  $('mode-toggle').classList.toggle('on', state.mode.review);
}

function paintQuality() {
  const rank = QUALITIES.indexOf(state.quality);
  $('quality-label').textContent = state.quality.label;
  $('quality-toggle').dataset.level = state.quality.name;
  [...$('quality-level').children].forEach((bar, index) => bar.classList.toggle('lit', index <= rank));
}

function cycleMode() {
  state.mode = MODES[(MODES.indexOf(state.mode) + 1) % MODES.length];
  memory.setItem('foundry3d.mode', state.mode.name);
  paintMode();
}

function cycleQuality() {
  state.quality = QUALITIES[(QUALITIES.indexOf(state.quality) + 1) % QUALITIES.length];
  memory.setItem('foundry3d.quality', state.quality.name);
  paintQuality();
}

function restoreToggles() {
  state.mode = MODES.find((mode) => mode.name === memory.getItem('foundry3d.mode')) || MODES[0];
  state.quality = QUALITIES.find((quality) => quality.name === memory.getItem('foundry3d.quality')) || QUALITIES[1];
  paintMode();
  paintQuality();
}

function endProgress() {
  const bar = $('progress-bar');
  bar.classList.remove('waiting', 'live');
  bar.firstElementChild.style.width = '100%';
  window.setTimeout(() => {
    if (state.job) return;
    bar.hidden = true;
    bar.firstElementChild.style.width = '0%';
  }, 500);
}

function running(job) {
  return job.stages.find((stage) => stage.status === 'running') || null;
}

function scanPart(job) {
  const shaping = job.status === 'running' && job.stages.some((stage) => ['build', 'attach'].includes(stage.key) && stage.status === 'running');
  if (shaping && !brush.scanning && viewer?.model) {
    materializer.scanOver(viewer.model);
    brush.scanning = true;
  }
  if (brush.scanning) materializer.setScanning(shaping);
}

function stopScan() {
  if (!brush.scanning) return;
  brush.scanning = false;
  materializer?.cancel();
}

function feed(job) {
  if (!materializer || !state.watching) return;
  if (job.kind === 'part') return scanPart(job);
  if (job.kind === 'touchup') return;
  if (!state.building && (job.status === 'queued' || job.previews.length || running(job))) {
    state.building = true;
    status.build = 'live';
    status.stages = [];
    status.viewer = 'building';
    viewer.spin();
    materializer.begin();
    $('download').hidden = true;
  }
  if (!state.building) return;
  materializer.setScanning(job.status === 'queued' || job.status === 'running');
  for (const entry of job.previews.slice(state.fed)) materializer.step(entry);
  state.fed = job.previews.length;
}

function watch(job) {
  brush.kind = job.kind || null;
  brush.active = BRUSH_KINDS.includes(job.kind);
  brush.waiting = null;
  state.job = job.id;
  state.fed = 0;
  state.progress = 0;
  state.watching = true;
  state.building = false;
  status.stage = null;
  busy(true);
  onJob(job);
  if (FINISHED.includes(job.status)) return;
  if (!window.EventSource) {
    state.timer = window.setTimeout(poll, 1000);
    return;
  }
  const source = new EventSource(`/api/jobs/${job.id}/events`);
  state.source = source;
  source.onmessage = (event) => {
    const heard = JSON.parse(event.data);
    if (FINISHED.includes(heard.status)) source.close();
    onJob(heard);
  };
  source.onerror = () => {
    source.close();
    if (state.job === job.id) state.timer = window.setTimeout(poll, 1000);
  };
}

function onJob(job) {
  if (state.job !== job.id) return;
  progress(job);
  review(job);
  feed(job);
  if (FINISHED.includes(job.status)) finish(job).catch(note);
}

async function poll() {
  const ident = state.job;
  if (!ident) return;
  try {
    const job = await api(`/api/jobs/${ident}`);
    onJob(job);
    if (FINISHED.includes(job.status)) return;
  } catch (problem) {
    note(problem);
    if (problem.code === 404) return onJob({ id: ident, status: 'failed', stages: [], previews: [], asset: null });
  }
  state.timer = window.setTimeout(poll, 1500);
}

async function finish(job) {
  state.job = null;
  if (BRUSH_KINDS.includes(job.kind)) return finishTouchup(job);
  busy(false);
  const built = state.building;
  state.building = state.watching = false;
  await refreshHistory().catch(note);
  if (built) await materializer.idle();
  endProgress();
  status.build = 'idle';
  const measured = built && !materializer.active ? materializer.measured : null;
  if (job.asset) return show(job.asset.name, measured);
  if (job.status === 'failed') {
    say(SAY.failed, true);
    $('alert-close').dataset.job = job.id;
  }
  if (built) materializer.cancel();
  if (state.current) return show(state.current);
  status.viewer = viewer ? 'empty' : status.viewer;
}

async function finishTouchup(job) {
  const kind = job.kind;
  brush.active = false;
  brush.kind = null;
  brush.waiting = null;
  stopScan();
  busy(false);
  state.watching = state.building = false;
  status.build = 'idle';
  endProgress();
  if (job.status === 'done' && job.asset) {
    exitBrush();
    await refreshHistory().catch(note);
    return show(job.asset.name, null, true);
  }
  paintComposer();
  if (job.status === 'failed') {
    say(kind === 'part' ? SAY.part : SAY.touchup, true);
    $('alert-close').dataset.job = job.id;
  }
}

function fresh(url, revision) {
  if (!url || !revision) return url;
  return `${url}${url.includes('?') ? '&' : '?'}v=${revision}`;
}

function settle(asset, measured) {
  status.viewer = 'ready';
  status.asset = asset.name;
  status.triangles = measured.triangles;
}

async function show(name, adopted = null, keep = false) {
  let asset;
  try {
    asset = await api(`/api/assets/${encodeURIComponent(name)}`);
  } catch (problem) {
    note(problem);
    say(SAY.open);
    return;
  }
  if (!adopted && materializer) {
    materializer.cancel();
    state.watching = state.building = false;
    status.build = 'idle';
  }
  state.asset = asset;
  state.current = asset.name;
  memory.setItem('foundry3d.current', asset.name);
  for (const thumb of $('history').children) thumb.setAttribute('aria-current', String(thumb.dataset.name === asset.name));
  $('download').href = `${asset.glb}?download=1`;
  $('download').setAttribute('download', `${asset.name}.glb`);
  $('download').hidden = false;
  if (!viewer) return;
  $('brush-toggle').hidden = false;
  if (adopted) return settle(asset, adopted);
  status.viewer = 'loading';
  if (brush.on && !keep) exitBrush();
  try {
    settle(asset, await viewer.load(fresh(asset.glb, asset.revision), !keep));
  } catch (problem) {
    status.viewer = 'failed';
    note(problem);
    say(SAY.open);
  }
}

async function refreshHistory() {
  const { assets } = await api('/api/assets');
  state.assets = assets;
  $('history').hidden = assets.length === 0;
  $('history').replaceChildren(...assets.map((asset) => {
    const picture = asset.views?.quarter || asset.views?.front || asset.reference;
    const label = asset.prompt || humanize(asset.name);
    const thumb = element('button', { type: 'button', className: 'thumb', title: label }, picture ? [element('img', { src: fresh(picture, asset.revision), alt: '', loading: 'lazy', draggable: false })] : []);
    thumb.dataset.name = asset.name;
    thumb.setAttribute('aria-label', label);
    thumb.setAttribute('aria-current', String(asset.name === state.current));
    thumb.addEventListener('click', () => show(asset.name).catch(note));
    return thumb;
  }));
}

async function submit(event) {
  event.preventDefault();
  closeMenu();
  if (brush.on) return touchUp();
  if (state.job || $('go').disabled) return;
  const prompt = $('prompt').value.trim();
  if (!state.upload && !prompt) {
    $('prompt').focus();
    $('create').classList.remove('nudge');
    void $('create').offsetWidth;
    $('create').classList.add('nudge');
    return;
  }
  say(null);
  remember();
  busy(true);
  state.progress = 0;
  progress({ status: 'queued', stages: [] });
  const quality = state.quality.options;
  const body = state.upload
    ? { prompt: null, image: state.upload, options: { material: chosenMaterial().material, ...quality, views: 'thumb' } }
    : { prompt, image: null, approve_image: state.mode.review, options: { ...chosenMaterial(), ...quality, views: 'thumb' } };
  try {
    watch(await api('/api/jobs', body));
  } catch (problem) {
    note(problem);
    busy(false);
    $('progress-bar').hidden = true;
    say(problem.code === 0 ? SAY.offline : state.upload ? SAY.image : SAY.start);
  }
}

function maskContext(canvas) {
  return canvas.getContext('2d', { willReadFrequently: false });
}

function sizeMask() {
  const wide = Math.max(1, $('canvas').width);
  const tall = Math.max(1, $('canvas').height);
  for (const canvas of [$('mask-canvas'), brush.mask]) {
    canvas.width = wide;
    canvas.height = tall;
  }
  clearMask();
}

function clearMask() {
  for (const canvas of [$('mask-canvas'), brush.mask]) maskContext(canvas).clearRect(0, 0, canvas.width, canvas.height);
  brush.painted = false;
  status.brush.painted = false;
  if (brush.on && !state.job) $('go').disabled = true;
}

function showMask() {
  const canvas = $('mask-canvas');
  const pen = maskContext(canvas);
  pen.globalCompositeOperation = 'copy';
  pen.drawImage(brush.mask, 0, 0);
  pen.globalCompositeOperation = 'source-in';
  pen.fillStyle = STROKE;
  pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.globalCompositeOperation = 'source-over';
}

function spotOf(event) {
  const box = $('canvas').getBoundingClientRect();
  const scale = brush.mask.width / Math.max(box.width, 1);
  return { x: (event.clientX - box.left) * scale, y: (event.clientY - box.top) * scale, reach: brush.size.radius * scale };
}

function dab(from, to) {
  const pen = maskContext(brush.mask);
  pen.globalCompositeOperation = 'source-over';
  pen.strokeStyle = pen.fillStyle = '#ffffff';
  pen.lineCap = pen.lineJoin = 'round';
  pen.lineWidth = to.reach * 2;
  pen.beginPath();
  pen.moveTo(from.x, from.y);
  pen.lineTo(to.x, to.y);
  pen.stroke();
  pen.beginPath();
  pen.arc(to.x, to.y, to.reach, 0, Math.PI * 2);
  pen.fill();
  showMask();
}

function placeRing(event) {
  const ring = $('brush-ring');
  const over = brush.on && !brush.active && event && event.target === $('canvas');
  ring.hidden = !over;
  if (!over) return;
  const side = brush.size.radius * 2;
  ring.style.width = ring.style.height = `${side}px`;
  ring.style.transform = `translate(${event.clientX - side / 2}px, ${event.clientY - side / 2}px)`;
}

function startStroke(event) {
  if (!brush.on || brush.active || event.target !== $('canvas')) return;
  if (event.button !== 0 || event.shiftKey || event.altKey || event.ctrlKey || event.metaKey) return;
  event.stopPropagation();
  event.preventDefault();
  viewer.setOrbitEnabled(false);
  brush.painting = true;
  brush.pointer = event.pointerId;
  $('canvas').setPointerCapture?.(event.pointerId);
  const spot = spotOf(event);
  brush.last = spot;
  dab(spot, spot);
}

function moveStroke(event) {
  placeRing(event);
  if (!brush.painting || event.pointerId !== brush.pointer) return;
  const spot = spotOf(event);
  dab(brush.last, spot);
  brush.last = spot;
}

function endStroke(event) {
  if (!brush.painting || event.pointerId !== brush.pointer) return;
  brush.painting = false;
  brush.pointer = null;
  viewer.setOrbitEnabled(true);
  brush.painted = true;
  status.brush.painted = true;
  if (!state.job) $('go').disabled = false;
}

function paintComposer() {
  const on = brush.on;
  status.brush.on = on;
  $('create').classList.toggle('brushing', on);
  $('app').classList.toggle('painting', on);
  $('brush-tools').hidden = !on;
  $('mask-canvas').hidden = !on;
  if (!on) $('brush-ring').hidden = true;
  $('brush-toggle').classList.toggle('on', on);
  $('brush-toggle').setAttribute('aria-pressed', String(on));
  for (const button of document.querySelectorAll('.size')) button.setAttribute('aria-pressed', String(button.dataset.size === brush.size.name));
  for (const button of document.querySelectorAll('.brush-kind button')) button.setAttribute('aria-pressed', String(button.dataset.kind === brush.mode));
  status.brush.mode = brush.mode;
  $('prompt').placeholder = words().placeholder;
  $('prompt').setAttribute('aria-label', on ? (brush.mode === 'part' ? 'Describe this part' : 'Describe the change') : 'Describe an object');
  if (!state.job) {
    $('go').textContent = words().go;
    $('go').disabled = on && !brush.painted;
  }
}

function enterBrush() {
  if (!viewer || !state.asset || state.job || brush.on) return;
  closeMenu();
  say(null);
  brush.on = true;
  brush.draft = $('prompt').value;
  $('prompt').value = '';
  $('prompt').hidden = false;
  viewer.setBrushing(true);
  sizeMask();
  paintComposer();
  growPrompt();
}

function exitBrush() {
  if (!brush.on) return;
  brush.on = brush.painting = false;
  clearMask();
  viewer?.setBrushing(false);
  viewer?.setOrbitEnabled(true);
  $('prompt').value = brush.draft;
  $('prompt').hidden = Boolean(state.upload);
  paintComposer();
  growPrompt();
}

function pickKind(kind) {
  if (!BRUSH_KINDS.includes(kind) || brush.active) return;
  brush.mode = kind;
  paintComposer();
}

function pickBrush(name) {
  brush.size = BRUSHES.find((size) => size.name === name) || brush.size;
  paintComposer();
}

function stepBrush(by) {
  const at = Math.min(Math.max(BRUSHES.indexOf(brush.size) + by, 0), BRUSHES.length - 1);
  pickBrush(BRUSHES[at].name);
}

async function touchUp() {
  if (state.job || !brush.painted || !state.asset || !viewer) return;
  say(null);
  const kind = brush.mode;
  brush.active = true;
  brush.kind = kind;
  $('brush-ring').hidden = true;
  busy(true);
  state.progress = 0;
  progress({ status: 'queued', stages: [] });
  const body = { camera: viewer.getCameraState(), mask: brush.mask.toDataURL('image/png'), prompt: $('prompt').value.trim() };
  try {
    watch(await api(`/api/assets/${encodeURIComponent(state.asset.name)}/${kind}`, body));
  } catch (problem) {
    note(problem);
    brush.active = false;
    brush.kind = null;
    busy(false);
    $('progress-bar').hidden = true;
    say(problem.code === 0 ? SAY.offline : kind === 'part' ? SAY.part : SAY.touchup);
  }
}

function brushKeys(event) {
  if (!brush.on || settingsOpen() || event.isComposing) return;
  const typing = ['TEXTAREA', 'INPUT', 'SELECT'].includes(document.activeElement?.tagName);
  if (event.key === 'Escape' && !brush.active && !menuOpen()) {
    event.preventDefault();
    exitBrush();
  } else if (!typing && (event.key === '[' || event.key === ']')) {
    event.preventDefault();
    stepBrush(event.key === ']' ? 1 : -1);
  }
}

function comparing(on) {
  if ($('touchup-preview').hidden) return;
  $('touchup-preview').classList.toggle('comparing', on && Boolean($('touchup-before').dataset.url));
}

function remote(info) {
  return Boolean(info) && info.mode !== 'local';
}

function markGpu(info) {
  gpu.info = info;
  status.gpu = info ? { mode: info.mode, ready: Boolean(info.ready) } : null;
  $('settings-dot').hidden = !info || Boolean(info.ready);
}

async function checkGpu() {
  try {
    markGpu(await api('/api/settings/gpu'));
  } catch (problem) {
    note(problem);
  }
}

function settingsOpen() {
  return !$('settings-modal').hidden;
}

function gpuName(card) {
  return `${card.name} (${card.total_gb} GB)`;
}

function settingsError(text) {
  $('settings-error').hidden = !text;
  $('settings-error').textContent = text || '';
}

function chosenGpu() {
  return $('local-gpu-select').hidden ? 'auto' : $('local-gpu-select').value;
}

function offerLocal() {
  const info = gpu.info;
  const changed = !$('local-gpu-select').hidden && chosenGpu() !== (info?.gpu || 'auto');
  $('local-save').hidden = !(remote(info) || changed);
}

function showPane(pane) {
  gpu.pane = pane;
  $('mode-local').setAttribute('aria-pressed', String(pane === 'local'));
  $('mode-remote').setAttribute('aria-pressed', String(pane === 'remote'));
  $('pane-local').hidden = pane !== 'local';
  $('pane-remote').hidden = pane !== 'remote';
  settingsError(null);
  offerLocal();
}

function fillSettings(info) {
  const cards = info.gpus || [];
  const pill = $('settings-status');
  pill.textContent = info.ready ? GPU_SAY.ready : remote(info) ? GPU_SAY.remote : GPU_SAY.local;
  pill.className = `pill ${info.ready ? 'ok' : 'off'}`;
  $('local-gpu-single').hidden = cards.length !== 1;
  $('local-gpu-single').textContent = cards.length === 1 ? gpuName(cards[0]) : '';
  $('local-gpu-none').hidden = cards.length > 0;
  const select = $('local-gpu-select');
  select.hidden = cards.length < 2;
  select.replaceChildren(
    element('option', { value: 'auto', textContent: 'Auto (most free memory)' }),
    ...cards.map((card) => element('option', { value: String(card.index), textContent: `GPU ${card.index} · ${gpuName(card)}` })),
  );
  select.value = cards.some((card) => String(card.index) === info.gpu) ? info.gpu : 'auto';
  const where = remote(info) ? [info.hostname || info.target, info.active_gpu].filter(Boolean).join(' · ') : '';
  $('remote-active').hidden = !where;
  $('remote-active').textContent = where;
  $('remote-disconnect').hidden = !info.can_disconnect;
  if (remote(info) && !$('remote-target').value && document.activeElement !== $('remote-target')) $('remote-target').value = info.target || '';
  offerLocal();
}

function focusSettings() {
  const pick = gpu.pane === 'remote'
    ? [$('remote-target')]
    : [$('local-gpu-select'), $('local-save'), $('mode-local')];
  pick.find((node) => !node.hidden)?.focus();
}

async function openSettings() {
  if (settingsOpen()) return;
  gpu.opener = document.activeElement;
  gpu.chosen = false;
  $('remote-target').value = remote(gpu.info) ? gpu.info.target || '' : '';
  $('remote-code').value = '';
  if (gpu.info) fillSettings(gpu.info);
  showPane(remote(gpu.info) ? 'remote' : 'local');
  $('settings-modal').hidden = false;
  $('settings-open').setAttribute('aria-expanded', 'true');
  focusSettings();
  try {
    const info = await api('/api/settings/gpu');
    markGpu(info);
    if (!settingsOpen() || gpu.busy) return;
    fillSettings(info);
    if (!gpu.chosen && (gpu.pane === 'remote') !== remote(info)) {
      showPane(remote(info) ? 'remote' : 'local');
      focusSettings();
    }
  } catch (problem) {
    note(problem);
    if (!settingsOpen()) return;
    $('settings-status').textContent = GPU_SAY.remote;
    $('settings-status').className = 'pill off';
  }
}

function closeSettings() {
  if (!settingsOpen()) return;
  $('settings-modal').hidden = true;
  $('settings-open').setAttribute('aria-expanded', 'false');
  const back = gpu.opener && document.contains(gpu.opener) ? gpu.opener : $('settings-open');
  gpu.opener = null;
  back.focus();
}

function pickPane(pane) {
  gpu.chosen = true;
  showPane(pane);
  focusSettings();
}

function trapFocus(event) {
  const stops = [...$('settings-modal').querySelectorAll('button, input, select')].filter((node) => !node.disabled && node.getClientRects().length > 0);
  if (!stops.length) return;
  const first = stops[0];
  const last = stops[stops.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  } else if (!$('settings-modal').contains(document.activeElement)) {
    event.preventDefault();
    first.focus();
  }
}

function settingsKeys(event) {
  if (!settingsOpen()) return;
  if (event.key === 'Escape') {
    event.preventDefault();
    if (!gpu.busy) closeSettings();
  } else if (event.key === 'Tab') {
    trapFocus(event);
  }
}

function stopWatching() {
  window.clearTimeout(state.timer);
  state.source?.close();
  state.source = null;
  state.job = null;
  state.watching = state.building = false;
  status.build = 'idle';
  busy(false);
  $('progress-bar').hidden = true;
  $('progress-bar').firstElementChild.style.width = '0%';
}

async function switched() {
  stopWatching();
  materializer?.cancel();
  viewer?.clear();
  exitBrush();
  state.asset = null;
  state.current = null;
  status.asset = null;
  status.triangles = null;
  $('download').hidden = true;
  $('brush-toggle').hidden = true;
  delete $('alert-close').dataset.job;
  say(null);
  await loadLibrary(null);
}

async function switchGpu(body, button, working) {
  const buttons = [$('remote-connect'), $('remote-disconnect'), $('local-save')];
  const label = button.textContent;
  gpu.busy = true;
  for (const node of buttons) node.disabled = true;
  button.textContent = working;
  settingsError(null);
  let info = null;
  try {
    info = await api('/api/settings/gpu', body);
  } catch (problem) {
    note(problem);
    const text = problem.detail || (problem.code === 0 ? SAY.offline : body.mode === 'remote' ? SAY.connect : SAY.switch);
    if (gpu.pane === 'remote') settingsError(text);
    else {
      closeSettings();
      say(text);
    }
  } finally {
    gpu.busy = false;
    for (const node of buttons) node.disabled = false;
    button.textContent = label;
  }
  if (!info) return;
  markGpu(info);
  closeSettings();
  await switched().catch((problem) => {
    note(problem);
    say(problem.code === 0 ? SAY.offline : SAY.load, true);
  });
}

function connectRemote(event) {
  event.preventDefault();
  if (gpu.busy) return;
  const target = $('remote-target').value.trim();
  if (!target) {
    settingsError('Enter the address of your GPU machine.');
    $('remote-target').focus();
    return;
  }
  const code = $('remote-code').value.trim();
  switchGpu(code ? { mode: 'remote', target, code } : { mode: 'remote', target }, $('remote-connect'), 'Connecting…').catch(note);
}

function useLocal(button) {
  if (gpu.busy) return;
  switchGpu({ mode: 'local', gpu: chosenGpu() }, button, button === $('remote-disconnect') ? 'Disconnecting…' : 'Switching…').catch(note);
}

async function loadLibrary(wanted) {
  await refreshHistory();
  const first = state.assets.find((asset) => asset.name === wanted) || state.assets[0];
  if (first) await show(first.name);
  else status.viewer = viewer ? 'empty' : status.viewer;
  const { jobs } = await api('/api/jobs');
  const live = jobs.find((job) => LIVE.includes(job.status));
  const last = jobs[0];
  if (live) watch(live);
  else if (last?.status === 'failed' && memory.getItem('foundry3d.dismissed') !== last.id) {
    say(SAY.failed, true);
    $('alert-close').dataset.job = last.id;
  }
}

async function start() {
  restoreMaterial();
  restoreToggles();
  growPrompt();
  if (!viewer) say(SAY.webgl, true);
  await loadLibrary(new URLSearchParams(window.location.search).get('asset') || memory.getItem('foundry3d.current'));
}

$('create').addEventListener('submit', submit);
$('create').addEventListener('animationend', () => $('create').classList.remove('nudge'));
$('prompt').addEventListener('input', growPrompt);
$('prompt').addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  $('create').requestSubmit();
});
$('image-pick').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', () => takeFile($('file').files[0]));
$('image-clear').addEventListener('click', clearImage);
for (const kind of ['dragenter', 'dragover']) {
  $('create').addEventListener(kind, (event) => {
    if (!event.dataTransfer?.types?.includes('Files')) return;
    event.preventDefault();
    $('create').classList.add('over');
  });
}
$('create').addEventListener('dragleave', (event) => {
  if (!$('create').contains(event.relatedTarget)) $('create').classList.remove('over');
});
$('create').addEventListener('drop', (event) => {
  event.preventDefault();
  $('create').classList.remove('over');
  if (!state.job) takeFile(event.dataTransfer?.files?.[0]);
});
for (const kind of ['dragover', 'drop']) window.addEventListener(kind, (event) => event.preventDefault());

$('material-input').addEventListener('focus', openMenu);
$('material-input').addEventListener('click', openMenu);
$('material-input').addEventListener('input', () => {
  state.highlight = -1;
  paintSwatch();
  remember();
  openMenu();
});
$('material-input').addEventListener('keydown', materialKeys);
$('material-input').addEventListener('blur', closeMenu);
$('material-toggle').addEventListener('mousedown', (event) => event.preventDefault());
$('material-toggle').addEventListener('click', () => {
  if (menuOpen()) return closeMenu();
  $('material-input').focus();
  openMenu();
});
document.addEventListener('pointerdown', (event) => {
  if (menuOpen() && !$('material-box').contains(event.target)) closeMenu();
});

$('mode-toggle').addEventListener('click', cycleMode);
$('quality-toggle').addEventListener('click', cycleQuality);
$('approval-continue').addEventListener('click', () => act('approve').catch(note));
$('approval-retry').addEventListener('click', () => act('retry').catch(note));
$('approval-cancel').addEventListener('click', () => act('cancel').catch(note));

$('brush-toggle').addEventListener('click', () => (brush.on ? exitBrush() : enterBrush()));
$('brush-clear').addEventListener('click', clearMask);
$('brush-cancel').addEventListener('click', exitBrush);
for (const button of document.querySelectorAll('.size')) button.addEventListener('click', () => pickBrush(button.dataset.size));
for (const button of document.querySelectorAll('.brush-kind button')) button.addEventListener('click', () => pickKind(button.dataset.kind));
$('app').addEventListener('pointerdown', startStroke, true);
window.addEventListener('pointermove', moveStroke);
window.addEventListener('pointerup', endStroke);
window.addEventListener('pointercancel', endStroke);
$('canvas').addEventListener('pointerleave', () => {
  if (!brush.painting) $('brush-ring').hidden = true;
});
document.addEventListener('keydown', brushKeys);
if (viewer) {
  viewer.controls.addEventListener('start', () => {
    if (brush.on && !brush.painting && !brush.active) clearMask();
  });
  new ResizeObserver(() => {
    if (brush.on && !brush.active) window.requestAnimationFrame(sizeMask);
  }).observe($('canvas').parentElement);
}
for (const kind of ['pointerdown', 'pointerup', 'pointerleave', 'pointercancel']) $('touchup-preview').addEventListener(kind, () => comparing(kind === 'pointerdown'));
$('touchup-preview').addEventListener('keydown', (event) => {
  if (event.key === ' ' || event.key === 'Enter') {
    event.preventDefault();
    comparing(true);
  }
});
$('touchup-preview').addEventListener('keyup', () => comparing(false));

$('alert-close').addEventListener('click', () => {
  if ($('alert-close').dataset.job) memory.setItem('foundry3d.dismissed', $('alert-close').dataset.job);
  delete $('alert-close').dataset.job;
  say(null);
});

$('settings-open').addEventListener('click', () => openSettings().catch(note));
$('settings-close').addEventListener('click', () => {
  if (!gpu.busy) closeSettings();
});
$('settings-modal').addEventListener('click', (event) => {
  if (event.target === $('settings-modal') && !gpu.busy) closeSettings();
});
document.addEventListener('keydown', settingsKeys);
$('mode-local').addEventListener('click', () => pickPane('local'));
$('mode-remote').addEventListener('click', () => pickPane('remote'));
$('local-gpu-select').addEventListener('change', offerLocal);
$('local-save').addEventListener('click', () => useLocal($('local-save')));
$('remote-disconnect').addEventListener('click', () => useLocal($('remote-disconnect')));
$('remote-form').addEventListener('submit', connectRemote);
$('remote-target').addEventListener('input', () => settingsError(null));
$('remote-code').addEventListener('input', () => settingsError(null));

checkGpu();
start().catch((problem) => {
  note(problem);
  say(problem.code === 0 ? SAY.offline : SAY.load, true);
});
