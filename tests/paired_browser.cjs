// Run with STUDY_HTML pointing to a locally exported paired report.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright-core');

const display = v => v == null ? 'Ended' : String(+v.toPrecision(5));
const signed = v => v > 0 ? '+' + display(v) : display(v);

function boundaries({traces:{timesteps}}) {
  return [...timesteps.flatMap((step,i) => step === 0 ? [i] : []), timesteps.length];
}

function episodeTrace(run, episode, field) {
  const {traces} = run, starts = boundaries(run);
  return traces[field].slice(starts[episode], starts[episode+1]);
}

async function checkCursor(page, left, right, index) {
  const a = left[index], b = right[index];
  const delta = a == null || b == null ? 'No pair' : signed(b-a);
  assert.equal(await page.locator('#stepNo').textContent(), String(index+1));
  assert.deepEqual(await page.locator('#cursor span').allTextContents(),
    ['Left '+display(a), 'Right '+display(b), 'Δ '+delta]);
  assert.equal(await page.locator('#focus circle').count(), Number(a != null) + Number(b != null));
}

async function checkTrace(page, pair, episode, field) {
  await page.selectOption('#trace', field);
  await page.selectOption('#episode', {value:String(episode)});
  const left = episodeTrace(pair.left, episode, field);
  const right = episodeTrace(pair.right, episode, field);
  const length = Math.max(left.length, right.length);
  const slider = page.getByRole('slider', {name:'Observed step'});
  assert.equal(await slider.getAttribute('max'), String(length));
  assert.equal(await slider.isDisabled(), length === 1);
  assert.deepEqual(await page.locator('#plot polyline').evaluateAll(lines => lines.map(l => l.points.length)),
    [left.length, right.length]);
  if (length > 1) await slider.press('End');
  await checkCursor(page, left, right, length-1);
  if (length > 1) {
    await slider.press('Home');
    await checkCursor(page, left, right, 0);
    await slider.press('ArrowRight');
    await checkCursor(page, left, right, 1);
  }
  const plot = page.locator('#plot');
  await plot.tap({position:{x:5, y:50}});
  await checkCursor(page, left, right, 0);
  assert.doesNotMatch(await plot.innerHTML(), /NaN|Infinity/);
}

async function checkCsv(page, pairs, metrics, keys) {
  const download = page.waitForEvent('download');
  await page.getByRole('button', {name:/Download pairs/}).click();
  const file = await download;
  assert.equal(file.suggestedFilename(), 'paired-seeds.csv');
  const rows = readFileSync(await file.path(), 'utf8').trimEnd().split(/\r?\n/);
  const fields = keys.flatMap(k => ['left_'+k,'right_'+k,'delta_'+k,'mean_without_seed_'+k]);
  assert.equal(rows.shift(), ['seed', ...fields].join(','));
  assert.deepEqual(rows, pairs.map((pair,i) => [pair.seed, ...keys.flatMap(k =>
    [pair.left[k], pair.right[k], pair.deltas[k], metrics[k].without[i]])].join(',')));
}

test('offline paired report follows the selected seed, episode and metric through export', async t => {
  const browser = await chromium.launch({executablePath:process.env.SHELL_BROWSER});
  t.after(() => browser.close());
  const context = await browser.newContext({offline:true, acceptDownloads:true, hasTouch:true});
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('request', req => { if (/^https?:/.test(req.url())) errors.push(req.url()); });
  await page.goto(pathToFileURL(process.env.STUDY_HTML).href);
  const {pairs, metrics, episodes, environment, mode} = JSON.parse(await page.locator('#data').textContent());
  const keys = Object.keys(metrics).filter(key => metrics[key] != null);
  assert.equal(keys.includes('goal_rate'), environment !== 'oscillator');
  assert.match(await page.locator('.meta').textContent(), mode === 'shared' ? /Shared random stream/ : /Isolated CPU episodes/);
  assert.deepEqual(await page.locator('#metric option').allTextContents(), keys.map(k => metrics[k].label));
  assert.equal(await page.locator('#episode option').count(), episodes);
  const table = await page.locator('tbody tr').evaluateAll(rows =>
    rows.map(row => Array.from(row.cells, cell => Number(cell.textContent))));
  assert.equal(table.length, pairs.length);
  for (const [i, pair] of pairs.entries()) {
    assert.equal(table[i][0], pair.seed);
    assert.equal(table[i].length, keys.length+1);
    keys.forEach((key, j) => {
      const raw = pair.deltas[key];
      // The static table uses five significant digits.
      assert.ok(Math.abs(table[i][j+1]-raw) <= Math.abs(raw)*0.000051);
    });
  }
  assert.equal(await page.locator('#metric').inputValue(), 'terminal_distance_mean');

  for (const key of keys) {
    await page.getByLabel('Summary metric').selectOption(key);
    const m = metrics[key];
    assert.deepEqual(await page.locator('#cards strong').allTextContents(),
      [signed(m.delta.mean), display(m.left), display(m.right), signed(m.median)]);
    assert.ok((await page.locator('#cards small').last().textContent()).endsWith(display(m.delta.std)));
    const deltas = pairs.map(p => p.deltas[key]);
    assert.deepEqual(await page.locator('#signs span').allTextContents(), [
      deltas.filter(v => v<0).length+' negative', deltas.filter(v => v===0).length+' unchanged',
      deltas.filter(v => v>0).length+' positive'
    ]);
    assert.deepEqual(await page.locator('#without title').allTextContents(),
      pairs.map((p,i) => 'Omit '+p.seed+' · '+signed(m.without[i])));
    assert.doesNotMatch(await page.locator('#without svg').innerHTML(), /NaN|Infinity/);

    for (const [order,score] of Object.entries({
      signed:p => p.deltas[key], magnitude:p => -Math.abs(p.deltas[key]), seed:p => p.seed
    })) {
      await page.getByLabel('Sort seeds').selectOption(order);
      const ordered = [...pairs].sort((a,b) => score(a)-score(b));
      assert.deepEqual(await page.locator('.seed span:first-child').allTextContents(), ordered.map(p => String(p.seed)));
      assert.deepEqual(await page.locator('.seed span:last-child').allTextContents(), ordered.map(p => signed(p.deltas[key])));
    }

    const i = pairs.length-1, pair = pairs[i];
    await page.locator('#seeds button').nth(i).press('Enter');
    assert.equal(await page.locator('#selection').textContent(), 'Seed '+pair.seed);
    assert.deepEqual(await page.locator('#values b').allTextContents(),
      [display(pair.left[key]), display(pair.right[key]), signed(pair.deltas[key])]);
    assert.equal(await page.locator('#without p strong').textContent(), signed(m.without[i]));
    await page.selectOption('#order', 'magnitude');
    assert.equal(await page.locator('.seed[aria-pressed=true] span:first-child').textContent(), String(pair.seed));
    const expectedTrace = {vfe_mean:'vfe', efe_mean:'efe'}[key] || 'distance_to_goal';
    assert.equal(await page.locator('#trace').inputValue(), expectedTrace);
    await checkTrace(page, pair, episodes-1, expectedTrace);
  }

  await page.setViewportSize({width:360,height:740});
  await page.selectOption('#order', 'seed');
  // Inspect a trial that ended early when the studies include one.
  for (const [i, pair] of pairs.entries()) {
    const a = boundaries(pair.left), b = boundaries(pair.right);
    const unequal = a.findIndex((start,j) => start !== b[j]);
    if (unequal === -1) continue;
    await page.locator('#seeds button').nth(i).tap();
    await checkTrace(page, pair, unequal-1, 'distance_to_goal');
    break;
  }
  await page.locator('#seeds button').first().tap();
  assert.equal(await page.locator('#selection').textContent(), 'Seed '+pairs[0].seed);
  for (const field of ['distance_to_goal','vfe','efe']) await checkTrace(page, pairs[0], 0, field);
  await page.locator('details summary').tap();
  assert.equal(await page.locator('details code').count(), 2);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await checkCsv(page, pairs, metrics, keys);
  assert.deepEqual(errors, []);
});
