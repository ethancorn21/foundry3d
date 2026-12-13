import { Viewer, LIGHTING } from '/static/viewer.js';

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
const state = { source: 'prompt', material: 'native', plinth: 'none', upload: null, job: null, current: null, timer: null, assets: [], stages: [] };
const status = { viewer: 'idle', errors: [] };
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
  if (!state.job) return;
  try {
    const job = await api(`/api/jobs/${state.job}`);
    renderJob(job);
    if (job.status === 'done' || job.status === 'failed') {
      state.job = null;
      $('go').disabled = false;
      $('go').textContent = 'Generate asset';
      await refreshHistory();
      if (job.asset) await show(job.asset.name);
      return;
    }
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
    element('div', { className: `verdict ${asset.passed ? 'pass' : 'fail'}`, textContent: asset.passed ? 'QUALITY GATE PASSED' : 'QUALITY GATE FAILED' }),
    element('dl', {}, [
      ...row('triangles', Number(asset.triangles ?? measured?.triangles ?? 0).toLocaleString()),
      ...row('closed solids', String(asset.solids ?? '?')),
      ...row('non-manifold edges', String(asset.nonManifoldEdges ?? '?'), clean(asset.nonManifoldEdges)),
      ...row('inside-out solids', String(asset.insideOutSolids ?? '?'), clean(asset.insideOutSolids)),
      ...row('size x y z (m)', size.map((value) => value.toFixed(3)).join(' × ')),
      ...row('z min', (asset.zMin ?? 0).toFixed(3), Math.abs(asset.zMin ?? 0) < 1e-5 ? 'good' : 'bad'),
      ...row('material / plinth', `${asset.material} / ${asset.plinth}`),
      ...row('textures', `${asset.textureSize} px`),
      ...(asset.vram ? row('VRAM estimate', `${asset.vram.total} MB`) : []),
    ]),
    ...[...(asset.problems || []), ...(asset.warnings || [])].map((text) => element('div', { className: 'bad', textContent: text })),
  );
}

async function show(name) {
  const asset = await api(`/api/assets/${encodeURIComponent(name)}`);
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
  renderPipeline(asset);
  if (!viewer) return;
  status.viewer = 'loading';
  try {
    const measured = await viewer.load(asset.glb);
    $('empty').hidden = true;
    overlay(asset, measured);
    status.viewer = 'ready';
    status.asset = asset.name;
    status.triangles = measured.triangles;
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
        element('small', { className: `badge ${asset.passed ? 'pass' : 'fail'}`, textContent: asset.passed ? 'PASS' : 'FAIL' }),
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
  $('go').disabled = true;
  $('go').textContent = 'Working…';
  try {
    const job = await api('/api/jobs', {
      prompt: state.source === 'prompt' ? prompt : null,
      image: state.source === 'image' ? state.upload : null,
      options: { material: state.material, plinth: state.plinth, tris: Number($('tris').value), texture_res: Number($('texture').value), seed: Number($('seed').value), size: Number($('size').value) },
    });
    state.job = job.id;
    renderJob(job);
    poll();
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
  if (live) {
    state.job = live.id;
    $('go').disabled = true;
    $('go').textContent = 'Working…';
    poll();
  }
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
$('tool-light').addEventListener('change', () => viewer?.setLighting($('tool-light').value));

start().catch((problem) => {
  status.errors.push(String(problem.message || problem));
  $('form-note').textContent = String(problem.message || problem);
});
