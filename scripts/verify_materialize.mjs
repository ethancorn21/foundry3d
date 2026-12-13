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
page.on('console', (message) => { if (message.type() === 'error') problems.push(`console: ${message.text()}`); });
page.on('pageerror', (error) => problems.push(`page: ${error.message}`));
page.on('requestfailed', (request) => problems.push(`request: ${request.url()} ${request.failure()?.errorText}`));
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
  if (option('--tris')) await page.evaluate((value) => { document.getElementById('tris').value = value; }, option('--tris'));
  await page.click('#go');
} else {
  expected = await page.evaluate(async (name) => (await (await fetch(`/api/assets/${encodeURIComponent(name)}/build`)).json()).steps.map((step) => step.kind), (await state()).asset);
  await page.click('#tool-replay');
}
await page.waitForFunction(() => window.foundry3d.build !== 'idle', null, { timeout: 60000 });

const seen = [];
const badges = {};
const deadline = Date.now() + patience;
while (Date.now() < deadline) {
  const now = await state();
  for (const kind of now.stages) {
    if (seen.includes(kind)) continue;
    seen.push(kind);
    badges[kind] = await page.evaluate(() => `${document.getElementById('stage-count').textContent} · ${document.getElementById('stage-name').textContent}`);
    await snap(`stage_${seen.length}_${kind}`);
  }
  if (now.build === 'idle' && ['ready', 'failed', 'empty'].includes(now.viewer)) break;
  await page.waitForTimeout(150);
}
await page.waitForTimeout(800);
await snap('final_asset');
const end = await state();
const closing = await page.evaluate(() => ({
  replayButton: !document.getElementById('tool-replay').hidden,
  verdict: document.querySelector('#overlay .verdict')?.textContent,
  views: [...document.querySelectorAll('#views img')].filter((image) => image.complete && image.naturalWidth > 0).length,
  jobState: document.getElementById('job-state').textContent,
  jobError: document.getElementById('job-error').textContent,
}));
await browser.close();

const missing = (expected || ['final']).filter((kind) => !seen.includes(kind));
const failed = problems.length > 0 || end.errors.length > 0 || end.warnings.length > 0 || end.viewer !== 'ready' || missing.length > 0 || !closing.replayButton || closing.views !== 7;
console.log(JSON.stringify({ ok: !failed, mode: prompt ? 'live' : 'replay', url, asset: end.asset, stages: seen, badges, missing, problems, scriptErrors: end.errors, warnings: end.warnings, viewer: end.viewer, ...closing, screenshots: shots }, null, 1));
process.exit(failed ? 1 : 0);
