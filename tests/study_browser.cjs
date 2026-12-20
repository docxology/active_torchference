// Run against a locally generated report. Usage in docs/STUDIES.md.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright-core');

test('study report works offline with a mouse, keyboard and narrow viewport', async t => {
  const file = pathToFileURL(process.env.STUDY_HTML);
  const browser = await chromium.launch({executablePath:process.env.SHELL_BROWSER});
  t.after(() => browser.close());
  const context = await browser.newContext({offline:true, acceptDownloads:true});
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('request', req=>{ if (/^https?:/.test(req.url())) errors.push(req.url()); });
  await page.goto(file.href);
  const data = JSON.parse(await page.locator('#data').textContent());
  assert.equal(await page.locator('tbody tr').count(), data.runs.length);
  const lines = page.locator('#chart polyline');
  assert.equal(await lines.count(),data.runs.length);
  for (const field of ['vfe','efe','distance_to_goal']) {
    await page.selectOption('#metric',field);
    await page.selectOption('#episode',{value:String(data.episodes-1)});
    const end = data.runs[0].traces.timesteps.lastIndexOf(0);
    const value = data.runs[0].traces[field][end];
    if (await page.isEnabled('#step')) await page.press('#step','Home');
    assert.equal(await page.locator('#index').textContent(),'1');
    assert.ok((await page.locator('#legend button').first().textContent()).endsWith(String(+value.toPrecision(5))));
    await page.locator('#chart').hover();
    assert.doesNotMatch(await page.locator('#chart').innerHTML(), /NaN|Infinity/);
  }
  const buttons = page.locator('#legend button');
  for (let i=0;i<data.runs.length-1;i++) await buttons.nth(i).click();
  assert.equal(await lines.count(),1);
  const last = data.runs.at(-1).traces.timesteps;
  assert.equal(await page.locator('#step').getAttribute('max'),String(last.at(-1)+1));
  assert.doesNotMatch(await buttons.last().textContent(),/Ended/);
  await page.click('#all');
  assert.equal(await lines.count(),data.runs.length);
  await page.setViewportSize({width:360,height:740});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  const download = page.waitForEvent('download');
  await page.click('#csv');
  const csv = readFileSync(await (await download).path(),'utf8').trim().split('\r\n');
  assert.equal(csv.length,data.runs.length+1);
  const fields = csv[0].split(',');
  data.runs.forEach((row,i)=>assert.equal(csv[i+1],fields.map(k=>row[k]).join(',')));
  assert.deepEqual(errors,[]);
});
