import { firefox } from 'playwright';

const url = process.argv[2] || 'http://127.0.0.1:7860/';
const shot = process.argv[3] || 'web_studio.png';
const problems = [];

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

await page.goto(url, { waitUntil: 'load' });
await page.waitForFunction(() => ['ready', 'failed', 'unavailable'].includes(window.foundry3d?.viewer), null, { timeout: 60000 });
await page.waitForFunction(() => [...document.querySelectorAll('#views img')].every((image) => image.complete && image.naturalWidth > 0), null, { timeout: 30000 });
await page.click('#tool-box');
await page.click('#tool-spin');
await page.waitForTimeout(1500);

const state = await page.evaluate(async () => {
  const canvas = document.getElementById('canvas');
  const probe = document.createElement('canvas');
  probe.width = 64;
  probe.height = 64;
  const context = probe.getContext('2d');
  context.drawImage(canvas, canvas.width * 0.3, canvas.height * 0.25, canvas.width * 0.4, canvas.height * 0.5, 0, 0, 64, 64);
  const pixels = context.getImageData(0, 0, 64, 64).data;
  let drawn = 0;
  for (let k = 3; k < pixels.length; k += 4) if (pixels[k] > 0) drawn += 1;
  return {
    viewer: window.foundry3d.viewer,
    asset: window.foundry3d.asset,
    triangles: window.foundry3d.triangles,
    scriptErrors: window.foundry3d.errors,
    drawnPixelShare: drawn / (64 * 64),
    views: document.querySelectorAll('#views img').length,
    history: document.querySelectorAll('#history .card').length,
    verdict: document.querySelector('#overlay .verdict')?.textContent,
    download: document.getElementById('download').getAttribute('href'),
    stages: (await (await fetch('/api/presets')).json()).stages.length,
    lighting: document.querySelectorAll('#tool-light option').length,
  };
});
await page.screenshot({ path: shot });
await browser.close();

const failed = problems.length > 0 || state.scriptErrors.length > 0 || state.viewer !== 'ready' || state.drawnPixelShare < 0.05 || state.views !== 7;
console.log(JSON.stringify({ ok: !failed, url, screenshot: shot, problems, ...state }, null, 1));
process.exit(failed ? 1 : 0);
