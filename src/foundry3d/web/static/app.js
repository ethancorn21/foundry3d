import { Viewer, LIGHTING } from '/static/viewer.js';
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

const SWATCHES = { native: 'conic-gradient(#c96f4a, #d9b25f, #6f9c6a, #5d7fb5, #c96f4a)' };
const MARKS = { done: '✓', cached: '✓', failed: '×', skipped: '–' };
const FINISHED = ['done', 'failed'];
const REPLAY_DWELL = 0.9;
const VERDICTS = { pass: 'QUALITY GATE PASSED', warn: 'WARN · FINISHED BEST EFFORT', fail: 'QUALITY GATE FAILED' };
const state = { source: 'prompt', material: 'native', plinth: 'none', upload: null, job: null, current: null, timer: null, assets: [], stages: [], asset: null, fed: 0, watching: false, building: false };
const status = { viewer: 'idle', errors: [], warnings: [], build: 'idle', stage: null, stages: [], alert: null, verdict: null };
window.foundry3d = status;
window.addEventListener('error', (event) => status.errors.push(String(event.message)));
window.addEventListener('unhandledrejection', (event) => status.errors.push(String(event.reason?.message || event.reason)));

let viewer = null;
try {
  viewer = new Viewer($('canvas'));
} catch (problem) {
  status.viewer = 'unavailable';
  $('empty').innerHTML = '<strong>3D view unavailable</strong><span>This browser could not start WebGL. Downloads and the contact sheet still work.</span>';
}

function badge(entry, note = '') {
  $('stage-badge').hidden = !entry;
  if (!entry) return;
  $('stage-count').textContent = `STAGE ${entry.index + 1}/${state.stages.length}`;
  $('stage-name').textContent = entry.label.toUpperCase();
  $('stage-note').textContent = note;
  $('stage-badge').classList.toggle('settled', Boolean(entry.settled && entry.kind === 'final'));
  $('stage-ticks').replaceChildren(...state.stages.map((_, index) => element('u', { className: index < entry.index || (index === entry.index && entry.settled) ? 'lit' : index === entry.index ? 'now' : '' })));
}

function staged(entry) {
  if (entry.problem) {
    status.warnings.push(`${entry.kind}: ${entry.problem}`);
    return;
  }
  status.stage = { kind: entry.kind, index: entry.index, label: entry.label, settled: entry.settled };
  if (entry.settled) status.stages.push(entry.kind);
  badge(entry, status.build === 'replay' ? 'replaying saved build' : $('stage-note').textContent);
}

const materializer = viewer ? new Materializer(viewer, staged) : null;

function verdictOf(asset) {
  return asset.verdict || (asset.passed ? 'pass' : 'fail');
}

function openEdges(asset) {
  return asset.openEdges ?? asset.nonManifoldEdges ?? 0;
}

function shortVerdict(asset) {
  const verdict = verdictOf(asset);
  if (verdict === 'pass') return 'PASS';
  const open = openEdges(asset);
  return `${verdict.toUpperCase()}${open ? ` · ${open.toLocaleString()} open edge${open === 1 ? '' : 's'}` : ''}`;
}

function notice(asset) {
  const verdict = asset ? verdictOf(asset) : 'pass';
  status.verdict = asset ? verdict : null;
  $('notice').hidden = verdict === 'pass';
  $('notice').className = `notice ${verdict}`;
  if (verdict === 'pass') return;
  const open = openEdges(asset);
  const what = open ? `${open.toLocaleString()} open edge${open === 1 ? '' : 's'} left` : (asset.problems || [])[0] || 'see Bounds + QA';
  $('notice').textContent = verdict === 'warn' ? `WARN · finished best effort, not watertight: ${what}` : `FAIL · ${what}`;
}

function failedStage(job) {
  const index = job.stages.findIndex((stage) => stage.status === 'failed');
  return index < 0 ? '' : ` at stage ${index + 1}/${job.stages.length} · ${job.stages[index].title}`;
}

function alertJob(job) {
  status.alert = job ? job.id : null;
  $('alert').hidden = !job;
  if (!job) return;
  const lines = String(job.error || 'unknown error').split('\n').map((line) => line.trim()).filter(Boolean);
  $('alert-title').textContent = `Generation failed${failedStage(job)}`;
  $('alert-text').textContent = `“${job.label}” was not added to the history. ${lines[lines.length - 1]}`;
  $('alert-detail').textContent = job.error || '';
  $('alert-close').onclick = () => {
    memory.setItem('foundry3d.dismissed', job.id);
    alertJob(null);
  };
}

function settle(asset, measured) {
  $('empty').hidden = true;
  overlay(asset, measured);
  status.viewer = 'ready';
  status.asset = asset.name;
  status.triangles = measured.triangles;
}

function running(job) {
  const index = job.stages.findIndex((stage) => stage.status === 'running');
  return index < 0 ? null : { ...job.stages[index], index };
}

function feed(job) {
  if (!materializer || !state.watching) return;
  const now = running(job);
  if (!state.building && (job.previews.length || now)) {
    state.building = true;
    status.build = 'live';
    status.stages = [];
    status.viewer = 'building';
    materializer.begin();
    $('empty').hidden = true;
    $('tool-replay').disabled = true;
    $('download').hidden = true;
    $('overlay').replaceChildren();
  }
  if (!state.building) return;
  for (const entry of job.previews.slice(state.fed)) materializer.step(entry);
  state.fed = job.previews.length;
  const note = now ? `now: ${now.title} · ${now.model}${now.progress != null ? ` ${Math.round(now.progress * 100)}%` : ''}` : '';
  if (status.stage && state.fed) $('stage-note').textContent = note;
  else if (now) badge({ kind: now.key, index: now.index, label: now.title, settled: false }, `${now.model}${now.progress != null ? ` ${Math.round(now.progress * 100)}%` : ''}`);
}

function watch(job) {
  state.job = job.id;
  state.fed = 0;
  state.watching = true;
  state.building = false;
  status.stage = null;
  $('go').disabled = true;
  $('go').textContent = 'Working…';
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
  renderJob(job);
  feed(job);
  if (FINISHED.includes(job.status)) finish(job).catch((problem) => status.errors.push(String(problem.message || problem)));
}

async function finish(job) {
  state.job = null;
  $('go').disabled = false;
  $('go').textContent = 'Generate asset';
  const built = state.building;
  state.building = state.watching = false;
  await refreshHistory();
  if (built) await materializer.idle();
  $('tool-replay').disabled = false;
  status.build = 'idle';
  const measured = built && !materializer.active ? materializer.measured : null;
  $('stage-note').textContent = '';
  if (job.asset) return show(job.asset.name, measured);
  if (job.status === 'failed') alertJob(job);
  if (built) materializer.cancel();
  badge(null);
  if (state.current) {
    await show(state.current);
    renderJob(job);
    return;
  }
  status.viewer = 'empty';
  $('empty').hidden = false;
}

async function replay() {
  const asset = state.asset;
  if (!materializer || !asset?.build?.length || state.building) return;
  status.build = 'replay';
  status.stages = [];
  status.viewer = 'building';
  const session = materializer.begin();
  $('tool-replay').disabled = true;
  for (const entry of asset.build) materializer.step(entry, entry.kind === 'final' ? 0 : REPLAY_DWELL);
  await materializer.idle();
  if (materializer.session !== session) return;
  $('tool-replay').disabled = false;
  status.build = 'idle';
  $('stage-note').textContent = '';
  if (materializer.measured && !materializer.active) settle(asset, materializer.measured);
  else await show(asset.name);
}

async function api(path, body) {
  const response = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `request failed (${response.status})`);
  return payload;
}

function element(tag, properties = {}, children = []) {
  const node = Object.assign(document.createElement(tag), properties);
  for (const child of [].concat(children)) node.append(child);
  return node;
}

function chips(host, entries, key) {
  host.replaceChildren(...entries.map((entry) => {
    const swatch = entry.swatch ? [element('i', { style: `background:${entry.swatch}` })] : [];
    const button = element('button', { type: 'button', title: entry.summary || '' }, [...swatch, entry.label]);
    button.setAttribute('aria-pressed', String(state[key] === entry.name));
    button.addEventListener('click', () => {
      state[key] = entry.name;
      for (const other of host.children) other.setAttribute('aria-pressed', String(other === button));
      if (key === 'material') $('material-hint').textContent = entry.summary;
      memory.setItem(`foundry3d.${key}`, entry.name);
    });
    return button;
  }));
}

function toggle(id, apply) {
  const button = $(id);
  button.addEventListener('click', () => {
    const on = button.getAttribute('aria-pressed') !== 'true';
    button.setAttribute('aria-pressed', String(on));
    apply(on);
  });
}

function setSource(source) {
  state.source = source;
  $('tab-prompt').setAttribute('aria-selected', String(source === 'prompt'));
  $('tab-image').setAttribute('aria-selected', String(source === 'image'));
  $('source-prompt').hidden = source !== 'prompt';
  $('source-image').hidden = source !== 'image';
}

function takeFile(file) {
  if (!file) return;
  if (!/^image\/(png|jpeg|webp)$/.test(file.type)) {
    $('form-note').textContent = 'Pictures must be PNG, JPEG or WebP.';
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    state.upload = { name: file.name, data: reader.result };
    $('drop-preview').src = reader.result;
    $('drop-preview').hidden = false;
    $('drop-hint').hidden = true;
    $('form-note').textContent = '';
  };
  reader.readAsDataURL(file);
}

function seconds(value) {
  return value == null ? '' : value >= 60 ? `${Math.floor(value / 60)}m ${Math.round(value % 60)}s` : `${value.toFixed(1)}s`;
}

function renderJob(job) {
  $('progress').hidden = false;
  $('job-label').textContent = job.label;
  $('job-state').textContent = job.status === 'queued' && job.queue_position > 1 ? `queued #${job.queue_position}` : job.status;
  $('job-state').className = `state ${job.tone || job.status}`;
  $('job-log').parentElement.hidden = !job.log.length;
  $('steps').replaceChildren(...job.stages.map((stage, index) => {
    const item = element('li', { className: stage.status }, [
      element('span', { className: 'mark', textContent: MARKS[stage.status] || String(index + 1) }),
      element('span', { className: 'what' }, [element('b', { textContent: stage.title }), element('small', { textContent: stage.status === 'cached' ? `${stage.model} · cached` : stage.status === 'skipped' ? `${stage.model} · skipped` : stage.model })]),
      element('span', { className: 'took', textContent: stage.status === 'done' ? seconds(stage.seconds) : '' }),
    ]);
    if (stage.status === 'running' && stage.progress != null) item.append(element('span', { className: 'meter' }, [element('i', { style: `width:${Math.round(stage.progress * 100)}%` })]));
    return item;
  }));
  $('job-error').hidden = !job.error;
  $('job-error').textContent = job.error || '';
  $('job-log').textContent = job.log.join('\n');
}

function renderPipeline(asset) {
  if (state.job) return;
  const timings = asset?.timings || {};
  renderJob({
    label: asset ? asset.name : 'Pipeline',
    status: asset ? `${seconds(timings.total ?? 0) || '0.0s'} total` : 'idle',
    tone: asset ? 'total' : 'idle',
    stages: state.stages.map((stage) => ({ ...stage, status: !asset ? 'pending' : timings[stage.key] ? 'done' : 'cached', seconds: timings[stage.key] ?? null, progress: null })),
    log: [],
    error: null,
  });
}

async function poll() {
  const ident = state.job;
  if (!ident) return;
  try {
    const job = await api(`/api/jobs/${ident}`);
    onJob(job);
    if (FINISHED.includes(job.status)) return;
  } catch (problem) {
    $('form-note').textContent = String(problem.message);
  }
  state.timer = window.setTimeout(poll, 1000);
}

function overlay(asset, measured) {
  const row = (label, value, tone = '') => [element('dt', { textContent: label }), element('dd', { textContent: value, className: tone })];
  const clean = (count) => (count === 0 ? 'good' : 'bad');
  const size = asset.size || [];
  $('overlay').replaceChildren(
    element('div', { className: `verdict ${verdictOf(asset)}`, textContent: VERDICTS[verdictOf(asset)] }),
    element('dl', {}, [
      ...row('triangles', Number(asset.triangles ?? measured?.triangles ?? 0).toLocaleString()),
      ...row('closed solids', String(asset.solids ?? '?')),
      ...row('non-manifold edges', String(openEdges(asset)), clean(openEdges(asset))),
      ...row('inside-out solids', String(asset.insideOutSolids ?? '?'), clean(asset.insideOutSolids)),
      ...row('size x y z (m)', size.map((value) => value.toFixed(3)).join(' × ')),
      ...row('z min', (asset.zMin ?? 0).toFixed(3), Math.abs(asset.zMin ?? 0) < 1e-5 ? 'good' : 'bad'),
      ...row('material / plinth', `${asset.material} / ${asset.plinth}`),
      ...row('textures', `${asset.textureSize} px`),
      ...(asset.vram ? row('VRAM estimate', `${asset.vram.total} MB`) : []),
    ]),
    ...(asset.problems || []).map((text) => element('div', { className: verdictOf(asset) === 'warn' ? 'note' : 'bad', textContent: text })),
    ...(asset.warnings || []).map((text) => element('div', { className: 'note', textContent: text })),
  );
}

async function show(name, adopted = null) {
  const asset = await api(`/api/assets/${encodeURIComponent(name)}`);
  if (!adopted && materializer) {
    materializer.cancel();
    state.watching = state.building = false;
    status.build = 'idle';
    $('tool-replay').disabled = false;
    badge(null);
  }
  state.asset = asset;
  $('tool-replay').hidden = !(materializer && asset.build?.length > 1);
  state.current = asset.name;
  memory.setItem('foundry3d.current', asset.name);
  for (const card of $('history').children) card.setAttribute('aria-current', String(card.dataset.name === asset.name));
  $('download').href = `${asset.glb}?download=1`;
  $('download').setAttribute('download', `${asset.name}.glb`);
  $('download').hidden = false;
  const views = Object.entries(asset.views || {});
  $('gallery').hidden = !views.length;
  $('sheet-link').href = asset.sheet || '#';
  $('views').replaceChildren(...views.map(([view, url]) => {
    const button = element('button', { type: 'button' }, [element('img', { src: url, alt: `${asset.name} ${view}` }), element('span', { textContent: view.replace('_', ' ') })]);
    button.addEventListener('click', () => openLightbox(url, `${asset.name} · ${view.replace('_', ' ')}`));
    return button;
  }));
  overlay(asset, null);
  notice(asset);
  renderPipeline(asset);
  if (!viewer) return;
  if (adopted) return settle(asset, adopted);
  status.viewer = 'loading';
  try {
    settle(asset, await viewer.load(asset.glb));
  } catch (problem) {
    status.viewer = 'failed';
    status.errors.push(String(problem.message || problem));
    $('empty').hidden = false;
    $('empty').innerHTML = '<strong>Could not load this asset</strong><span></span>';
    $('empty').lastChild.textContent = String(problem.message || problem);
  }
}

function openLightbox(url, caption) {
  $('lightbox-image').src = url;
  $('lightbox-caption').textContent = caption;
  $('lightbox').hidden = false;
  $('lightbox-close').focus();
}

async function refreshHistory() {
  const { assets } = await api('/api/assets');
  state.assets = assets;
  $('history-count').textContent = assets.length ? String(assets.length) : '';
  $('history-empty').hidden = assets.length > 0;
  $('history').replaceChildren(...assets.map((asset) => {
    const thumb = asset.views?.quarter || asset.views?.front;
    const card = element('button', { type: 'button', className: 'card' }, [
      thumb ? element('img', { src: thumb, alt: '', loading: 'lazy' }) : element('span', { className: 'blank' }),
      element('span', {}, [
        element('b', { textContent: asset.name }),
        element('small', { textContent: `${Number(asset.triangles || 0).toLocaleString()} tris · ${asset.material}${asset.plinth !== 'none' ? ` · ${asset.plinth}` : ''}` }),
        element('small', { className: `badge ${verdictOf(asset)}`, textContent: shortVerdict(asset) }),
      ]),
    ]);
    card.dataset.name = asset.name;
    card.title = asset.prompt || asset.name;
    card.setAttribute('aria-current', String(asset.name === state.current));
    card.addEventListener('click', () => show(asset.name));
    return card;
  }));
}

async function submit(event) {
  event.preventDefault();
  const prompt = $('prompt').value.trim();
  if (state.source === 'prompt' && !prompt) {
    $('form-note').textContent = 'Describe the object first.';
    return;
  }
  if (state.source === 'image' && !state.upload) {
    $('form-note').textContent = 'Choose a picture first.';
    return;
  }
  $('form-note').textContent = '';
  alertJob(null);
  $('go').disabled = true;
  $('go').textContent = 'Working…';
  try {
    const job = await api('/api/jobs', {
      prompt: state.source === 'prompt' ? prompt : null,
      image: state.source === 'image' ? state.upload : null,
      options: { material: state.material, plinth: state.plinth, tris: Number($('tris').value), texture_res: Number($('texture').value), seed: Number($('seed').value), size: Number($('size').value) },
    });
    watch(job);
  } catch (problem) {
    $('form-note').textContent = String(problem.message);
    $('go').disabled = false;
    $('go').textContent = 'Generate asset';
  }
}

async function start() {
  const presets = await api('/api/presets');
  state.material = memory.getItem('foundry3d.material') || presets.defaults.material;
  state.plinth = memory.getItem('foundry3d.plinth') || presets.defaults.plinth;
  const shown = ['native', 'bronze', 'marble', 'terracotta', 'aged-wood', 'iron', 'limestone', 'gold'];
  const looks = shown.map((name) => presets.materials.find((entry) => entry.name === name)).filter(Boolean).map((entry) => ({
    ...entry,
    label: entry.name === 'aged-wood' ? 'Wood' : entry.label,
    swatch: entry.tint ? `rgb(${entry.tint.map((value) => Math.round(value * 255)).join(',')})` : SWATCHES.native,
  }));
  chips($('materials'), looks, 'material');
  $('material-hint').textContent = (looks.find((entry) => entry.name === state.material) || looks[0]).summary;
  chips($('plinths'), presets.plinths.map((entry) => ({ ...entry, label: entry.name[0].toUpperCase() + entry.name.slice(1) })), 'plinth');
  $('texture').replaceChildren(...presets.textureSizes.map((size) => element('option', { value: size, textContent: `${size} px`, selected: size === presets.defaults.texture_res })));
  $('tool-light').replaceChildren(...Object.entries(LIGHTING).map(([name, look]) => element('option', { value: name, textContent: look.label })));
  $('library').textContent = presets.library;
  state.stages = presets.stages;
  renderPipeline(null);
  await refreshHistory();
  const wanted = new URLSearchParams(window.location.search).get('asset') || memory.getItem('foundry3d.current');
  const first = state.assets.find((asset) => asset.name === wanted) || state.assets[0];
  if (first) await show(first.name);
  else status.viewer = viewer ? 'empty' : status.viewer;
  api('/api/environment').then((report) => {
    const failing = report.checks.filter((entry) => entry.status === 'fail');
    $('environment').className = `environment ${report.ok ? 'ok' : 'fail'}`;
    $('environment-text').textContent = report.ok ? 'environment ready' : `not ready: ${failing.map((entry) => entry.name).join(', ')}`;
    $('environment').title = report.checks.map((entry) => `${entry.status.toUpperCase()}  ${entry.name}: ${entry.detail}${entry.fix && entry.status !== 'ok' ? `\n      fix: ${entry.fix}` : ''}`).join('\n');
  }).catch(() => {
    $('environment-text').textContent = 'environment check failed';
  });
  const jobs = await api('/api/jobs');
  const live = jobs.jobs.find((job) => job.status === 'running' || job.status === 'queued');
  const last = jobs.jobs[0];
  if (live) watch(live);
  else if (last?.status === 'failed' && memory.getItem('foundry3d.dismissed') !== last.id) alertJob(last);
}

$('tab-prompt').addEventListener('click', () => setSource('prompt'));
$('tab-image').addEventListener('click', () => setSource('image'));
$('tris').addEventListener('input', () => { $('tris-out').textContent = Number($('tris').value).toLocaleString(); });
$('create').addEventListener('submit', submit);
$('drop').addEventListener('click', () => $('file').click());
$('drop').addEventListener('keydown', (event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); $('file').click(); } });
$('file').addEventListener('change', () => takeFile($('file').files[0]));
for (const kind of ['dragenter', 'dragover']) $('drop').addEventListener(kind, (event) => { event.preventDefault(); $('drop').classList.add('over'); });
for (const kind of ['dragleave', 'drop']) $('drop').addEventListener(kind, (event) => { event.preventDefault(); $('drop').classList.remove('over'); });
$('drop').addEventListener('drop', (event) => takeFile(event.dataTransfer.files[0]));
$('lightbox-close').addEventListener('click', () => { $('lightbox').hidden = true; });
$('lightbox').addEventListener('click', (event) => { if (event.target === $('lightbox')) $('lightbox').hidden = true; });
window.addEventListener('keydown', (event) => { if (event.key === 'Escape') $('lightbox').hidden = true; });
toggle('tool-spin', (on) => viewer?.setSpin(on));
toggle('tool-wire', (on) => viewer?.setWireframe(on));
toggle('tool-grid', (on) => viewer?.setGrid(on));
toggle('tool-box', (on) => { viewer?.setBounds(on); $('overlay').hidden = !on; });
$('tool-replay').addEventListener('click', () => replay().catch((problem) => status.errors.push(String(problem.message || problem))));
$('tool-light').addEventListener('change', () => viewer?.setLighting($('tool-light').value));

start().catch((problem) => {
  status.errors.push(String(problem.message || problem));
  $('form-note').textContent = String(problem.message || problem);
});
