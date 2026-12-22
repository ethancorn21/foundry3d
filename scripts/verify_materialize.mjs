import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { firefox } from 'playwright';

const args = process.argv.slice(2);
const option = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
const plain = args.filter((value, index) => !value.startsWith('--') && !(index > 0 && args[index - 1].startsWith('--')));
const url = plain[0] || 'http://127.0.0.1:7860/';
const folder = plain[1] || 'materialize_shots';
const prompt = option('--prompt');
const wanted = option('--asset');
const patience = Number(option('--minutes') || 15) * 60000;
const problems = [];
const shots = {};
mkdirSync(folder, { recursive: true });

const browser = await firefox.launch({
  headless: true,
  env: { ...process.env, LIBGL_ALWAYS_SOFTWARE: '1' },
  firefoxUserPrefs: { 'webgl.force-enabled': true, 'webgl.disable-fail-if-major-performance-caveat': true },
});
const page = await browser.newPage({ viewport: { width: 1680, height: 1000 }, deviceScaleFactor: 1 });
const replayFeed = '/api/jobs/replay/events';
page.on('console', (message) => { if (message.type() === 'error' && !message.text().includes(replayFeed)) problems.push(`console: ${message.text()}`); });
page.on('pageerror', (error) => problems.push(`page: ${error.message}`));
page.on('requestfailed', (request) => { if (!request.url().endsWith(replayFeed)) problems.push(`request: ${request.url()} ${request.failure()?.errorText}`); });
page.on('response', (response) => { if (response.status() >= 400) problems.push(`http ${response.status()}: ${response.url()}`); });

const state = () => page.evaluate(() => ({ viewer: window.foundry3d.viewer, build: window.foundry3d.build, stages: [...window.foundry3d.stages], stage: window.foundry3d.stage, errors: window.foundry3d.errors, warnings: window.foundry3d.warnings, asset: window.foundry3d.asset }));
const snap = async (name) => {
  shots[name] = join(folder, `${name}.png`);
  await page.screenshot({ path: shots[name] });
};

await page.goto(wanted ? `${url}?asset=${encodeURIComponent(wanted)}` : url, { waitUntil: 'load' });
await page.waitForFunction(() => ['ready', 'failed', 'unavailable', 'empty', 'building'].includes(window.foundry3d?.viewer), null, { timeout: 60000 });

let expected = null;
if (prompt) {
  await page.fill('#prompt', prompt);
  await page.click('#go');
} else {
  const name = (await state()).asset;
  const steps = await page.evaluate(async (asset) => (await (await fetch(`/api/assets/${encodeURIComponent(asset)}/build`)).json()).steps, name);
  expected = steps.map((step) => step.kind);
  let polls = 0;
  const job = () => {
    const shown = Math.min(polls, steps.length);
    const finished = polls > steps.length + 1;
    const stages = Array.from({ length: 8 }, (_, index) => ({ key: `stage-${index}`, status: finished || index < shown ? 'done' : index === shown ? 'running' : 'pending', progress: index === shown ? 0.5 : null, seconds: null }));
    return { id: 'replay', status: finished ? 'done' : 'running', label: name, stages, previews: steps.slice(0, shown), log: [], error: null, asset: finished ? { name } : null, queue_position: 0 };
  };
  const reply = (route, status, body) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });
  await page.route(`**${replayFeed}`, (route) => route.abort());
  await page.route('**/api/jobs/replay', (route) => { polls += 1; reply(route, 200, job()); });
  await page.route('**/api/jobs', (route) => (route.request().method() === 'POST' ? reply(route, 202, job()) : route.continue()));
  await page.fill('#prompt', name);
  await page.click('#go');
}
await page.waitForFunction(() => window.foundry3d.build !== 'idle', null, { timeout: 60000 });

const seen = [];
const deadline = Date.now() + patience;
while (Date.now() < deadline) {
  const now = await state();
  for (const kind of now.stages) {
    if (seen.includes(kind)) continue;
    seen.push(kind);
    await snap(`stage_${seen.length}_${kind}`);
  }
  if (now.build === 'idle' && ['ready', 'failed', 'empty'].includes(now.viewer)) break;
  await page.waitForTimeout(150);
}
await page.waitForTimeout(800);
await snap('final_asset');
const end = await state();
const closing = await page.evaluate(() => ({
  download: document.getElementById('download').hidden ? null : document.getElementById('download').getAttribute('href'),
  ready: document.getElementById('go').textContent === 'Create' && !document.getElementById('go').disabled,
  alert: window.foundry3d.alert,
}));
await browser.close();

const missing = (expected || ['final']).filter((kind) => !seen.includes(kind));
const failed = problems.length > 0 || end.errors.length > 0 || end.warnings.length > 0 || end.viewer !== 'ready' || missing.length > 0 || !closing.download || !closing.ready || Boolean(closing.alert);
console.log(JSON.stringify({ ok: !failed, mode: prompt ? 'live' : 'replay', url, asset: end.asset, stages: seen, missing, problems, scriptErrors: end.errors, warnings: end.warnings, viewer: end.viewer, ...closing, screenshots: shots }, null, 1));
process.exit(failed ? 1 : 0);
