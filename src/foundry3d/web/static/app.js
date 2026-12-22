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

const FINISHED = ['done', 'failed'];
const COMPLETE = ['done', 'cached', 'skipped'];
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
];
const SAY = {
  failed: "Couldn't generate that. Try again.",
  start: "Couldn't start that. Try again.",
  offline: "Couldn't reach foundry3d. Check that it's running.",
  file: 'Use a PNG, JPEG, or WebP image.',
  image: "That image couldn't be used. Try another.",
  open: "Couldn't open that creation.",
  webgl: "3D preview isn't available in this browser.",
  load: 'Something went wrong. Reload to try again.',
};

const state = { upload: null, job: null, current: null, assets: [], asset: null, fed: 0, watching: false, building: false, progress: 0, timer: null, options: [], highlight: -1 };
const status = { viewer: 'idle', asset: null, triangles: null, errors: [], warnings: [], build: 'idle', stage: null, stages: [], alert: null };
window.foundry3d = status;
window.addEventListener('error', (event) => status.errors.push(String(event.message)));
window.addEventListener('unhandledrejection', (event) => status.errors.push(String(event.reason?.message || event.reason)));

class Refused extends Error {
  constructor(code) {
    super(`request refused (${code})`);
    this.code = code;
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
    throw new Refused(response.status);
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
  $('create').classList.remove('with-image');
  growPrompt();
  $('prompt').focus();
}

function busy(on) {
  $('go').disabled = on;
  $('go').textContent = on ? 'Creating…' : 'Create';
  $('create').classList.toggle('busy', on);
}

function progress(job) {
  const bar = $('progress-bar');
  bar.hidden = false;
  const waiting = job.status === 'queued' || !job.stages?.length;
  bar.classList.toggle('waiting', waiting);
  if (waiting) return;
  const stages = job.stages;
  const complete = stages.filter((stage) => COMPLETE.includes(stage.status)).length;
  const now = stages.find((stage) => stage.status === 'running');
  const partial = now ? Math.min(Math.max(now.progress ?? 0.1, 0.05), 0.95) : 0;
  const share = job.status === 'done' ? 1 : (complete + partial) / stages.length;
  state.progress = Math.max(state.progress, Math.min(share, 1));
  bar.firstElementChild.style.width = `${(state.progress * 100).toFixed(1)}%`;
}

function endProgress() {
  const bar = $('progress-bar');
  bar.classList.remove('waiting');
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

function feed(job) {
  if (!materializer || !state.watching) return;
  if (!state.building && (job.previews.length || running(job))) {
    state.building = true;
    status.build = 'live';
    status.stages = [];
    status.viewer = 'building';
    viewer.spin();
    materializer.begin();
    $('download').hidden = true;
  }
  if (!state.building) return;
  for (const entry of job.previews.slice(state.fed)) materializer.step(entry);
  state.fed = job.previews.length;
}

function watch(job) {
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

function settle(asset, measured) {
  status.viewer = 'ready';
  status.asset = asset.name;
  status.triangles = measured.triangles;
}

async function show(name, adopted = null) {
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
  if (adopted) return settle(asset, adopted);
  status.viewer = 'loading';
  try {
    settle(asset, await viewer.load(asset.glb));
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
    const thumb = element('button', { type: 'button', className: 'thumb', title: label }, picture ? [element('img', { src: picture, alt: '', loading: 'lazy', draggable: false })] : []);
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
  const body = state.upload
    ? { prompt: null, image: state.upload, options: { material: chosenMaterial().material } }
    : { prompt, image: null, options: chosenMaterial() };
  try {
    watch(await api('/api/jobs', body));
  } catch (problem) {
    note(problem);
    busy(false);
    $('progress-bar').hidden = true;
    say(problem.code === 0 ? SAY.offline : state.upload ? SAY.image : SAY.start);
  }
}

async function start() {
  restoreMaterial();
  growPrompt();
  if (!viewer) say(SAY.webgl, true);
  await refreshHistory();
  const wanted = new URLSearchParams(window.location.search).get('asset') || memory.getItem('foundry3d.current');
  const first = state.assets.find((asset) => asset.name === wanted) || state.assets[0];
  if (first) await show(first.name);
  else status.viewer = viewer ? 'empty' : status.viewer;
  const { jobs } = await api('/api/jobs');
  const live = jobs.find((job) => job.status === 'running' || job.status === 'queued');
  const last = jobs[0];
  if (live) watch(live);
  else if (last?.status === 'failed' && memory.getItem('foundry3d.dismissed') !== last.id) {
    say(SAY.failed, true);
    $('alert-close').dataset.job = last.id;
  }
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

$('alert-close').addEventListener('click', () => {
  if ($('alert-close').dataset.job) memory.setItem('foundry3d.dismissed', $('alert-close').dataset.job);
  delete $('alert-close').dataset.job;
  say(null);
});

start().catch((problem) => {
  note(problem);
  say(problem.code === 0 ? SAY.offline : SAY.load, true);
});
