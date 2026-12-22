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
await page.waitForTimeout(1500);
await page.click('#material-toggle');
const menuOptions = await page.locator('#material-menu .option').count();
await page.keyboard.press('Escape');
await page.fill('#material-input', 'wood');
const swatch = await page.evaluate(() => document.getElementById('material-swatch').style.background);
await page.fill('#material-input', '');
await page.keyboard.press('Escape');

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
    canvas: Boolean(canvas && canvas.width > 0 && canvas.height > 0),
    material: Boolean(document.getElementById('material-input')),
    history: document.querySelectorAll('#history .thumb').length,
    download: document.getElementById('download').hidden ? null : document.getElementById('download').getAttribute('href'),
    alert: window.foundry3d.alert,
  };
});
await page.screenshot({ path: shot });
await browser.close();

const failed = problems.length > 0 || state.scriptErrors.length > 0 || state.viewer !== 'ready' || state.drawnPixelShare < 0.05 || !state.canvas || !state.material || state.history < 1 || !state.download || menuOptions !== 8 || !swatch;
console.log(JSON.stringify({ ok: !failed, url, screenshot: shot, problems, menuOptions, swatch, ...state }, null, 1));
process.exit(failed ? 1 : 0);
