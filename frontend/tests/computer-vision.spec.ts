import { test, expect } from '@playwright/test';

test('T1 video playback, overlay controls, selects, seeking and mobile layout', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('/computer-vision?clip=test_match');
  await expect(page.locator('.t1-figure')).toHaveText('90.89%', { timeout: 30000 });
  const video = page.locator('video');
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThan(1);
  const lens = await video.boundingBox();
  expect(lens!.height).toBeGreaterThan(300);
  expect(Math.abs(lens!.width - lens!.height)).toBeLessThan(2);
  await page.screenshot({ path: '../outputs/t1/desktop.png' });
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeGreaterThan(0.12);
  await page.getByRole('button', { name: 'Pause' }).click();
  await expect(page.getByRole('button', { name: 'Play', exact: true })).toBeVisible();
  const step = page.getByRole('slider', { name: 'Seek frame' });
  const start = Number(await step.inputValue());
  await page.getByRole('button', { name: 'Next frame' }).click();
  await expect(step).toHaveValue(String(start + 1));
  await page.getByRole('button', { name: 'Previous frame' }).click();
  await expect(step).toHaveValue(String(start));
  await page.getByRole('button', { name: 'Next gap' }).click();
  await expect(page.locator('.t1-badge')).toHaveText('Lost');
  await page.locator('.t1-metrics button').first().click();
  await expect(page.locator('.t1-owner')).toHaveText('On ball · Team A #6');
  await expect(step).toHaveValue('45');
  await page.locator('.t1-person').last().click();
  await expect(page.locator('.t1-readout h3')).toContainText('Player ');
  await page.getByRole('button', { name: 'Clear player' }).click();
  await page.getByRole('button', { name: 'Players', exact: true }).click();
  await expect(page.locator('.t1-person')).toHaveCount(0);
  await page.getByRole('button', { name: 'Players', exact: true }).click();
  await page.locator('.t1-metrics summary').click();
  await expect(page.locator('.t1-metrics table')).toContainText('457');
  await page.getByRole('searchbox').fill('team goal');
  await page.locator('.t1-list button').click();
  await expect(page.locator('.t1-figure')).toHaveText('83.60%');
  await expect(page.locator('.t1-person').first()).toBeVisible();
  await expect(step).toHaveValue('0');
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.screenshot({ path: '../outputs/t1/mobile.png', fullPage: true });
  expect(errors).toEqual([]);
});

test('the selected player survives a missed frame and returns under the same number', async ({page}) => {
  await page.goto('/computer-vision?clip=test_match');
  const step = page.getByRole('slider');
  await step.fill('460');
  const runner = page.locator('.t1-person[data-player="1"]');
  await runner.click();
  await expect(page.locator('.t1-readout h3')).toContainText('Player #1');
  await page.getByRole('button', {name:/Rejoined after 1 missed frame/}).click();
  await expect(step).toHaveValue('464');
  await step.fill('469');
  await expect(runner).toHaveCount(0);
  await expect(page.locator('.t1-readout h3')).toContainText('Player #1 · Estimated position');
  await expect(page.locator('.t1-player-estimate')).toBeVisible();
  await expect(page.locator('.t1-estimated-foot')).toBeVisible();
  await page.getByRole('button', {name:'Go to next sighting'}).click();
  await expect(step).toHaveValue('470');
  await expect(page.locator('.t1-player-estimate,.t1-estimated-foot')).toHaveCount(0);
  await step.fill('475');
  await expect(runner).toContainText('A1');
  await expect(page.locator('.t1-readout h3')).toContainText('Player #1 · Team A');
  await expect(page.getByRole('button',{name:'Select player #1',exact:true})).toHaveAttribute('aria-pressed','true');
  await page.locator('#t1-team_goal').click();
  const dribbler = page.locator('.t1-person[data-player="19"]');
  await step.fill('124');
  await expect(dribbler).toHaveAttribute('data-track', '7');
  await step.fill('130');
  await expect(dribbler).toHaveCount(0);
  await step.fill('138');
  await expect(dribbler).toHaveAttribute('data-track', '7');
  await expect(page.locator('.t1-share button').filter({hasText:'Pass #19 → #19'})).toHaveCount(0);
  await expect(page.locator('.t1-share tr').filter({hasText:'Completed passes'}).locator('td')).toHaveText(['0','9','9']);
  await expect(page.locator('.t1-share tr').filter({hasText:'Interceptions'}).locator('td')).toHaveText(['0','0','0']);
  await expect(page.locator('.t1-share button').filter({hasText:'Pass #12 → #22'})).toHaveCount(1);
  await expect(page.locator('.t1-share button').filter({hasText:'Pass #22 → #21'})).toHaveCount(1);
});

test('new views explain the detector source, transfer evidence and camera refit', async ({page}) => {
  await page.goto('/computer-vision?clip=southampton');
  const step = page.getByRole('slider');
  await step.fill('38');
  await expect(page.locator('.t1-inference-note')).toContainText('zoomed search');
  await step.fill('227');
  await expect(page.locator('.t1-flight-evidence')).toContainText('27 of 33 frames');
  await expect(page.locator('.t1-flight-evidence')).toContainText('Longest gap 0.13s');
  await expect(page.locator('.t1-share tr').filter({hasText:'Completed passes'}).locator('td')).toHaveText(['0','9','9']);
  await expect(page.locator('.t1-share tr').filter({hasText:'Interceptions'}).locator('td')).toHaveText(['0','0','0']);
  await page.goto('/computer-vision?clip=m26_youtube_04_06_04_15');
  await step.fill('24');
  await expect(page.locator('.t1-map-info')).toContainText('Landmarks · Refit');
  await expect(page.locator('.t1-map polygon')).toBeVisible();
});

test('every T1 short clip has playable frames and an annotated download', async ({ page, request }) => {
  const { clips } = await (await request.get('/api/cv/t1/catalog')).json();
  const shorts = clips.filter((clip: { group: string }) => clip.group !== 'Full match');
  expect(shorts.length).toBeGreaterThanOrEqual(23);
  await page.goto('/computer-vision');
  for (const clip of shorts) {
    expect(clip.status, clip.id).toBe('ready');
    const numbers = Object.values(clip.summary.roster);
    expect(new Set(numbers).size).toBeLessThanOrEqual(22);
    expect(numbers.every(n => Number(n) >= 1 && Number(n) <= 22)).toBeTruthy();
    expect(clip.summary.clip_stats.events).toBeInstanceOf(Array);
    await page.locator('#t1-' + clip.id).click();
    const video = page.locator('video');
    await expect(video).toHaveAttribute('src', '/api/cv/t1/' + clip.id + '/video.mp4');
    await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(2);
    const target = Math.floor(clip.frames / 2);
    await video.evaluate(
      (v: HTMLVideoElement, time) => {
        v.currentTime = time;
      },
      (target + 0.25) / clip.fps,
    );
    await expect(page.getByRole('slider')).toHaveValue(String(target));
    const slots = await page.locator('.t1-person[data-player]').evaluateAll(nodes =>
      nodes.map(node => Number(node.getAttribute('data-player'))));
    expect(new Set(slots).size).toBe(slots.length);
    await expect(page.locator('.t1-person text').filter({hasText:/[AB]\?/})).toHaveCount(0);
    await expect(page.locator('.t1-figure')).toHaveText(
      clip.summary.coverage === null
        ? '—'
        : (((clip.summary.observed + clip.summary.recovered + (clip.summary.carrier_search?.visual ?? 0)) / clip.summary.gameplay) * 100).toFixed(2) + '%',
    );
    await expect(page.getByLabel('Clip stats')).toBeVisible();
    const map = page.getByLabel('Pitch homography');
    await expect(map).toHaveAttribute('data-frame', String(target));
    if (await map.locator('.t1-map-gap').count()) {
      await map.getByRole('button', { name: 'Next mapped frame' }).click();
    }
    await expect(map.locator('polygon')).toHaveCount(1);
    await expect(map.getByRole('button', { name: /Select player/ }).first()).toBeVisible();
    const link = await page.getByText('Annotated MP4').getAttribute('href');
    const res = await request.get(link!, { headers: { Range: 'bytes=0-127' } });
    expect(res.status()).toBe(206);
    expect(res.headers()['content-disposition']).toContain(clip.id + '-T1.mp4');
    expect((await res.body()).length).toBe(128);
  }
});

test('enter the workspace, compare coverage and open the selected result', async ({ page }) => {
  await page.goto('/');
  await page
    .getByRole('dialog')
    .getByRole('link', { name: /Open Computer Vision/ })
    .click({ timeout: 15000 });
  await expect(page).toHaveURL(/computer-vision/);
  await page.getByRole('button', { name: 'Compare clips' }).click();
  await page.getByRole('combobox', { name: 'Source group' }).selectOption('Originals');
  const rows = page.locator('.t1-table tbody tr');
  await expect(rows).toHaveCount(4);
  await page.getByRole('combobox', { name: 'Clip order' }).selectOption('lowest');
  await expect(rows.first()).toContainText('Giroud');
  await page.screenshot({ path: '../outputs/t1/compare.png' });
  await rows.first().getByRole('button').click();
  await expect(page).toHaveURL(/clip=giroud/);
  await expect(page.locator('.t1-figure')).toHaveText('70.44%');
  await page.getByRole('combobox', { name: 'Playback speed' }).selectOption('0.25');
  await expect
    .poll(() => page.locator('video').evaluate((v: HTMLVideoElement) => v.playbackRate))
    .toEqual(0.25);
  await page.getByRole('button', { name: 'Next reviewed miss' }).click();
  await expect(page.locator('.t1-reference')).toHaveCount(1);
  await expect(page.locator('.t1-checks')).toContainText('25 of 31');
  await page.getByRole('slider').fill('320');
  await expect(page.locator('.t1-checks')).toContainText('Human box · matched');
  await expect(page.locator('.t1-badge')).toContainText('Recovered');
  await page.getByRole('slider').fill('127');
  await expect(page.locator('.t1-inference-note')).toContainText('reverse scan');
  await expect(page.locator('.t1-checks')).toContainText('Human box · matched');
  await page.getByRole('slider').fill('66');
  await expect(page.locator('.t1-checks')).toContainText('Human box · matched');
  await expect(page.locator('.t1-badge')).toContainText('Recovered');
  await page.getByRole('button', { name: 'Clear all' }).click();
  await expect(page.locator('.t1-reference')).toHaveCount(0);
  await expect(page.locator('.t1-sight circle,.t1-person,.t1-sight polyline')).toHaveCount(0);
  await page.getByRole('button', { name: 'Candidates', exact: true }).click();
  await page.getByRole('button', { name: 'Players', exact: true }).click();
  await expect(page.locator('.t1-person').first()).toBeVisible();
});

test('pitch follows the video and shares player selection and overlay controls', async ({ page }) => {
  await page.goto('/computer-vision?clip=youtube_aQds7_Drif0_09_20_09_25');
  const map = page.getByLabel('Pitch homography');
  await expect(map).toContainText('125 / 125 mapped');
  await page.getByRole('button', { name: 'Expand pitch' }).click();
  await page.getByRole('button', { name: 'Pitch lines' }).click();
  await expect(page.locator('.t1-guides')).toBeVisible();
  await page.getByRole('button', { name: 'Next frame' }).click();
  await expect(map).toHaveAttribute('data-frame', '1');
  const marker = map.getByRole('button', { name: /Select player/ }).last();
  const id = (await marker.getAttribute('aria-label'))!.split(' ').at(-1);
  await marker.click();
  await expect(page.locator('.t1-readout h3')).toContainText('Player ' + id);
  await expect(marker).toHaveAttribute('aria-pressed', 'true');
  await page.screenshot({ path: '../outputs/t1/pitch-example.png' });
  await page.getByRole('button', { name: 'Players', exact: true }).click();
  await expect(map.getByRole('button', { name: /Select player/ })).toHaveCount(0);
  await page.locator('#t1-test_match').click();
  await expect(map).toContainText('538 / 538 mapped');
  await page.getByRole('slider').fill('155');
  await expect(map).toContainText('Motion estimate');
  await expect(map).toContainText('after frame 152');
  await expect(map).toContainText('View shift');
  await expect(map.locator('polygon')).toHaveCount(1);
  await page.getByRole('button', { name: 'Expand pitch' }).click();
  await page.getByRole('button', { name: 'Pitch lines' }).click();
  await expect(page.locator('.t1-guides')).toBeVisible();
  await page.screenshot({ path: '../outputs/t1/camera-recovered.png' });
  await page.getByRole('slider').fill('205');
  await expect(map).toContainText('before frame 224');
  await page.getByRole('slider').fill('223');
  await expect(map).not.toContainText('Motion estimate');
  await page.getByRole('slider').fill('375');
  await expect(map).toContainText('Pan + player tracks');
  await expect(map.locator('polygon')).toHaveCount(1);
  await page.getByRole('slider').fill('26');
  await expect(map).toContainText('Filtered frame');
  await expect(map.locator('polygon')).toHaveCount(0);
  await map.getByRole('button', { name: 'Next mapped frame' }).click();
  await expect(map.locator('polygon')).toHaveCount(1);
});

test('inferred ball follows the player and clears when the detector reacquires it', async ({ page }) => {
  await page.goto('/computer-vision?clip=test_match');
  const badge = page.locator('.t1-badge');
  await page.getByRole('button', { name: 'Next estimate' }).click();
  await expect(badge).toContainText('Inferred');
  await expect(page.locator('.t1-inferred')).toBeVisible();
  await expect(page.locator('.t1-pitch-inferred')).toBeVisible();
  await page.getByRole('button', { name: 'Ball', exact: true }).click();
  await expect(page.locator('.t1-inferred,.t1-pitch-inferred')).toHaveCount(0);
  await page.getByRole('button', { name: 'Ball', exact: true }).click();
  await page.getByRole('slider').fill('190');
  await expect(page.locator('.t1-owner')).toHaveText('Inferred · Team A #1');
  await expect(page.locator('.t1-share tr').filter({ hasText: 'Pass share' }).locator('td')).toHaveText([
    '100.0%',
    '0.0%',
    '—',
  ]);
  await expect(page.locator('.t1-inference-note')).toContainText('Possible occlusion by #1');
  await expect(page.locator('.t1-pitch-inferred')).toHaveCount(1);
  await page.screenshot({ path: '../outputs/t1/temporal-occlusion.png' });
  await page.getByRole('slider').fill('374');
  await expect(page.locator('.t1-owner')).toHaveText('On ball · Team A #3');
  await page.getByRole('button', { name: 'Next frame' }).click();
  await expect(badge).toContainText('Recovered');
  await expect(page.locator('.t1-owner')).toHaveText('On ball · Team A #3');
  await expect(page.locator('.t1-pitch-inferred')).toHaveCount(0);
  await expect(page.locator('.t1-inference-note')).toContainText('higher-resolution pass');
  await expect(page.locator('.t1-figure')).toHaveText('90.89%');
  await page.screenshot({ path: '../outputs/t1/inferred-ball.png' });
  await page.getByRole('button', { name: 'Next frame' }).click();
  await expect(badge).toContainText('Observed');
  await expect(page.locator('.t1-inferred')).toHaveCount(0);
  await page.locator('#t1-giroud').click();
  await expect(page.locator('.t1-figure')).toHaveText('70.44%');
  await page.getByRole('button', { name: 'Next recovery' }).click();
  await expect(badge).toContainText('Recovered');
});

test('teammates keep their IDs through the Giroud crossing and backcasts are labelled', async ({ page }) => {
  await page.goto('/computer-vision?clip=giroud');
  const step = page.getByRole('slider');
  await step.fill('34');
  await expect(page.locator('.t1-inference-note')).toContainText('before reacquisition');
  const position = async (id: number) =>
    (await page.locator('.t1-person[data-track="' + id + '"]').boundingBox())!.x;
  // The pass recipient previously changed from 62 to 63 repeatedly here.
  await step.fill('331');
  const runner = page.locator('.t1-person[data-track="62"]');
  await runner.dispatchEvent('click');
  const number = await runner.getAttribute('data-player');
  expect(number).toBeTruthy();
  for (const frame of [332,334,342,349,357,398]) {
    await step.fill(String(frame));
    await expect(runner).toBeVisible();
    await expect(runner).toHaveAttribute('data-player',number!);
    await expect(page.locator('.t1-focus')).toContainText('#'+number);
  }
  expect(await position(38)).toBeLessThan(await position(62));
  await step.fill('425');
  await expect(runner).toBeVisible();
  expect(await position(38)).toBeGreaterThan(await position(62));
  await page.locator('#t1-youtube_aQds7_Drif0_19_20_19_35').click();
  await step.fill('186');
  await expect(page.getByLabel('Pitch homography')).toContainText('checked against field markings');
});

test('current player follows fresh evidence at 14s and passes link to the correct frame', async ({
  page,
}) => {
  await page.goto('/computer-vision?clip=youtube_aQds7_Drif0_19_20_19_35&t=14');
  await expect(page.getByRole('slider')).toHaveValue('350');
  const group = async (name: string) =>
    page
      .locator('.t1-person[data-team="' + name + '"]')
      .evaluateAll((nodes) =>
        nodes.map((node) => Number(node.getAttribute('data-track'))).sort((a, b) => a - b),
      );
  expect(await group('Team A')).toEqual([3, 27, 40, 43, 44]);
  expect(await group('Team B')).toEqual([6, 7, 8, 36, 37]);
  expect(await group('Other')).toEqual([41, 49]);
  await expect(page.locator('.t1-owner')).toHaveText('On ball · Team A #11');
  await expect(page.locator('.t1-person[data-on-ball="control"]')).toHaveAttribute('data-track', '44');
  await expect(page.locator('.t1-field [data-on-ball="control"]')).toHaveAttribute(
    'aria-label',
    'Select player #11',
  );
  await expect(page.locator('.t1-share tr').filter({ hasText: 'Completed passes' }).locator('td')).toHaveText(
    ['2', '0', '2'],
  );
  await expect(page.locator('.t1-share tr').filter({ hasText: 'Time in control' }).locator('td')).toHaveText([
    '5.20s',
    '0.96s',
    '6.16s',
  ]);
  await expect(page.locator('.t1-share tr').filter({ hasText: 'Possession' }).locator('td')).toHaveText([
    '84.4%',
    '15.6%',
    '—',
  ]);
  await page.screenshot({ path: '../outputs/t1/team-separation.png' });
  await page.getByRole('slider').fill('353');
  await expect(page.locator('.t1-owner')).toHaveText('On ball · Team A #11');
  await page.locator('.t1-person[data-track="40"]').click();
  await expect(page.locator('.t1-readout')).toContainText('Team A');
  await expect(page.locator('.t1-readout')).toContainText('kit samples');
  await page.getByRole('slider').fill('200');
  expect(await group('Team A')).toContain(12);
  expect(await group('Team B')).toContain(14);
  await page.getByRole('slider').fill('24');
  expect(await group('Team A')).toContain(12);
  expect(await group('Team B')).toContain(14);

  await page.locator('.t1-share button').filter({ hasText: 'Pass #9 → #6' }).click();
  await expect(page.getByRole('slider')).toHaveValue('130');
  await expect(page.locator('.t1-flight-evidence')).toContainText('Ball seen in 16 of 16 frames');
  await expect(page.locator('.t1-owner')).toHaveText('On ball · Team A #9');
  await page.locator('.t1-owner').click();
  await expect(page.locator('.t1-readout')).toContainText('Player #9');
  await page.getByRole('button', { name: 'Next frame' }).click();
  await expect(page.locator('.t1-owner')).toHaveText('Pass in flight');
  await expect(page.locator('[data-on-ball]')).toHaveCount(0);
  await expect(page.locator('.t1-player-stats')).toContainText('1/1 passes completed');
  await page.locator('.t1-transfer').click();
  await expect(page.getByRole('slider')).toHaveValue('145');
  await expect(page.locator('.t1-owner')).toHaveText('On ball · Team A #6');
  await page.locator('.t1-owner').click();
  await expect(page.locator('.t1-player-stats')).toContainText('1 received');
  await page.locator('.t1-transfer').click();
  await expect(page.getByRole('slider')).toHaveValue('130');
  await page.getByRole('button', { name: 'Clear all' }).click();
  await page.getByRole('button', { name: 'Next possession' }).click();
  await expect(page.locator('.t1-owner')).toHaveText('On ball · Team A #6');
});

test('a measured touch can end a pass and start a shot, with image-space evidence through the finish', async ({ page }) => {
  await page.goto('/computer-vision?clip=southampton');
  await expect(page.locator('.t1-share tr').filter({ hasText: 'Shot candidates' }).locator('td')).toHaveText([
    '0',
    '1',
    '1',
  ]);
  await expect(page.locator('.t1-share tr').filter({ hasText: 'Possible goals' }).locator('td')).toHaveText(['0','1','1']);
  await page.locator('.t1-share button').filter({ hasText: 'Shot candidate' }).click();
  await expect(page.getByRole('slider')).toHaveValue('612');
  await expect(page.locator('.t1-owner')).toHaveText('On ball · Team B #16');
  await expect(page.locator('.t1-shot polyline')).toBeVisible();
  await page.locator('.t1-transfer').click();
  await expect(page.getByRole('slider')).toHaveValue('623');
  await expect(page.locator('.t1-owner')).toHaveText('Shot in flight');
  await expect(page.locator('.t1-shot path')).toBeVisible();
  await expect(page.locator('[data-on-ball]')).toHaveCount(0);
  await page.locator('.t1-transfer').click();
  await expect(page.getByRole('slider')).toHaveValue('612');
  await page.getByRole('slider').fill('624');
  await expect(page.locator('.t1-shot')).toHaveCount(0);
});

test('filtered penalty spots cannot claim possession or acquire a pitch marker', async ({ page }) => {
  await page.goto('/computer-vision?clip=m28_youtube_01_05_01_21');
  await page.getByRole('slider').fill('350');
  await expect(page.locator('.t1-badge')).toContainText('Spot filtered');
  await expect(page.locator('.t1-inference-note')).toContainText('stationary penalty mark');
  await expect(page.locator('[data-on-ball],.t1-inferred,.t1-pitch-inferred')).toHaveCount(0);
  await page.getByRole('slider').fill('381');
  await expect(page.locator('.t1-badge')).not.toContainText('Spot filtered');
});

test('a truncated play does not manufacture a goal at the end',async({page})=>{
  await page.goto('/computer-vision?clip=youtube_aQds7_Drif0_09_32_09_39');
  await expect(page.locator('.t1-share tr').filter({hasText:'Possible goals'}).locator('td')).toHaveText(['0','0','0']);
  await expect(page.locator('.t1-share button').filter({hasText:'Shot candidate'})).toHaveCount(0);
});

test('Ask TactiqAI follows the pitch and video selection and plays the focused shot', async ({ page }) => {
  await page.goto('/computer-vision?clip=southampton&t=20.43');
  const panel = page.locator('.t1-ask');
  const response = panel.locator('.t1-response');
  await expect(page.getByRole('slider')).toHaveValue('612');
  await page.getByRole('button', { name: 'Select player #16', exact: true }).click();
  await expect(panel).toContainText('Player #16');
  await panel.getByText('Show my player’s stats').click();
  await expect(response).toContainText('Player #16');
  await expect(response).toContainText('1 possible goal');
  await panel.getByText('Show their shots').click();
  await expect(response).toContainText('1 shot candidate');
  await expect(response).not.toContainText('visible');
  await expect.poll(() => page.locator('video').evaluate((v: HTMLVideoElement) => v.currentTime)).toBeLessThan(20.43);
  await expect(page.locator('.t1-player-stats')).toBeVisible();
  await page.getByRole('slider').fill('612');
  await page.locator('.t1-transfer').filter({ hasText: 'Finish' }).click();
  await expect(panel).toContainText('Player #16 · Clear focus');
  await expect(response).toContainText('1 shot candidate');
  await page.getByRole('slider').fill('612');
  const other = page.locator('.t1-person[data-player]:not([data-player="16"])').first();
  const number = await other.getAttribute('data-player');
  await other.click();
  await expect(response).toHaveCount(0);
  await expect(panel).toContainText('Player #' + number + ' · Clear focus');
  await panel.locator('input').fill('How many shots did they take?');
  await panel.getByRole('button', { name: 'Ask TactiqAI' }).click();
  await expect(response).toContainText('Player #' + number + ' · 0 shot candidates');
  await panel.getByText(/Clear focus/).click();
  await expect(panel).toContainText('Whole clip');
  await panel.locator('input').fill('How many passes did team B make?');
  await panel.getByRole('button', { name: 'Ask TactiqAI' }).click();
  await expect(response).toContainText('Team B · 9 of 9');
  await page.locator('#t1-giroud').click();
  await expect(response).toHaveCount(0);
  await expect(panel.locator('input')).toHaveValue('');
});

test('finish inspection distinguishes a recovered ball in the net from a shot cut short', async ({ page }) => {
  const shot = page.locator('.t1-share button').filter({ hasText: 'Shot candidate' });
  const finish = page.locator('.t1-transfer').filter({ hasText: 'Finish' });
  await page.goto('/computer-vision?clip=giroud');
  await shot.click();
  await expect(finish).toContainText('Possible goal');
  await finish.click();
  await expect(page.getByRole('slider')).toHaveValue('434');
  await expect(page.locator('.t1-shot path')).toBeVisible();
  await expect(page.locator('[data-on-ball]')).toHaveCount(0);

  await page.goto('/computer-vision?clip=m28_youtube_05_23_05_36');
  await shot.click();
  await expect(finish).toContainText('Shot candidate');
  await finish.click();
  await expect(page.getByRole('slider')).toHaveValue('324');
  await expect(page.locator('.t1-share tr').filter({ hasText: 'Possible goals' }).locator('td')).toHaveText(['0', '0', '0']);
});

test('a stale catalog cannot hide the team numbers on the full match', async ({page}) => {
  await page.route('**/api/cv/t1/catalog', async route => {
    const response = await route.fetch();
    const json = await response.json();
    delete json.clips.find((clip:{id:string}) => clip.id === 'tottenham_arsenal_long').summary.roster;
    await route.fulfill({response,json});
  });
  await page.goto('/computer-vision?clip=tottenham_arsenal_long&t=82.145');
  const players = page.locator('.t1-person:is([data-team="Team A"],[data-team="Team B"])');
  await expect(players.first()).toBeVisible({timeout:20000});
  const numbers = await players.locator('text').allTextContents();
  expect(numbers.length).toBeGreaterThanOrEqual(12);
  expect(numbers.every(tag => /^(A([1-9]|1[01])|B(1[2-9]|2[012]))$/.test(tag))).toBeTruthy();
  expect(new Set(numbers).size).toBe(numbers.length);
  await expect.poll(() => page.locator('video').evaluate((v: HTMLVideoElement) =>
    !v.seeking && v.readyState >= 2 && Math.floor(v.currentTime * 50) === 4107)).toBeTruthy();
  await page.evaluate(() => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
  await page.screenshot({path:'../outputs/t1/numbered-match.png'});
});

test('a selected player keeps focus on both sides of a camera break', async ({page,request}) => {
  const root = '/api/cv/t1/tottenham_arsenal_long';
  const info = await (await request.get(root + '/summary')).json();
  test.skip(!info.summary.returns, 'Needs a retention export');
  const roster = info.summary.roster;
  expect([...new Set(Object.values(roster))].sort((a,b)=>Number(a)-Number(b))).toEqual(Array.from({length:22},(_,i)=>i+1));
  const link = info.summary.returns.find((r: {reason:string,id:number}) => r.reason === 'cut' && roster[r.id]);
  expect(link).toBeTruthy();
  await page.goto(`/computer-vision?clip=tottenham_arsenal_long&track=${link.id}&t=${(link.from+0.25)/info.fps}`);
  const slider = page.getByRole('slider', {name:'Seek frame'});
  await expect(slider).toHaveValue(String(link.from),{timeout:20000});
  const player = page.locator('.t1-person[data-track="'+link.id+'"]');
  await expect(player).toBeVisible({timeout:20000});
  await expect(player).toHaveAttribute('data-player',String(roster[link.id]));
  await expect(page.locator('.t1-focus')).toContainText('#'+roster[link.id]);
  const buttons = page.locator('.t1-return').filter({hasText:'Camera break'}).first();
  await buttons.getByText('Player returns').click();
  await expect(slider).toHaveValue(String(link.to));
  await expect(player).toBeVisible({timeout:20000});
  await expect(player).toHaveAttribute('data-player',String(roster[link.id]));
  await expect(page.locator('.t1-focus')).toContainText('#'+roster[link.id]);
  await page.getByText('Show my player’s stats').click();
  await expect(page.locator('.t1-response')).toContainText('Player #'+roster[link.id]);
  await buttons.getByText('Last sighting').click();
  await expect(slider).toHaveValue(String(link.from));
  await expect(player).toBeVisible();
});

test('pan return preserves the player and a carrier search stays distinct from possession', async ({page,request}) => {
  const root = '/api/cv/t1/tottenham_arsenal_long';
  const { summary } = await (await request.get(root + '/summary')).json();
  test.skip(!summary.edge_retention, 'Needs the edge memory export');
  const number = summary.roster[154];
  await page.goto('/computer-vision?clip=tottenham_arsenal_long&track=154&t=64.665');
  const slider = page.getByRole('slider', {name:'Seek frame'});
  await expect(slider).toHaveValue('3233', {timeout:20000});
  const player = page.locator('.t1-person[data-track="154"]');
  await expect(player).toHaveAttribute('data-player', String(number));
  await slider.fill('3331');
  await expect(player).toHaveAttribute('data-player', String(number));
  await expect(page.locator('.t1-focus')).toContainText('#' + number);
  await slider.fill('3612');
  await expect(page.getByText(/Ball candidate found near/)).toBeVisible();
  await expect(page.locator('.t1-owner')).toContainText('Likely');
  await expect(page.locator('.t1-inferred')).toHaveCount(0);
});

test('A11 stays on the right through an offscreen return across data pages', async ({page}) => {
  await page.goto('/computer-vision?clip=tottenham_arsenal_long&track=3904&t=1897.445');
  const slider = page.getByRole('slider', {name:'Seek frame'});
  const player = page.locator('.t1-person[data-track="3904"]');
  await expect(player).toHaveAttribute('data-player','11',{timeout:20000});
  await slider.fill('95030');
  await expect(page.locator('.t1-edge-memory[data-side="right"]')).toContainText('#11 offscreen');
  await expect(player).toHaveCount(0);
  await expect(page.locator('.t1-person[data-player="11"]')).toHaveCount(0);
  await page.locator('.t1-return').filter({hasText:'Right edge'}).getByText('Player returns').click();
  await expect(slider).toHaveValue('95207');
  await expect(player).toHaveAttribute('data-player','11');
  await expect(page.locator('.t1-edge-memory')).toHaveCount(0);
});

test('one match clock preserves player focus, passes and questions', async ({page,request}) => {
  const root = '/api/cv/t1/tottenham_arsenal_long';
  const info = await (await request.get(root + '/summary')).json();
  test.skip(!info.summary.unified, 'Needs a unified export');
  await page.goto('/computer-vision?clip=tottenham_arsenal_long&t=480');
  const slider = page.getByRole('slider');
  await expect(slider).toHaveAttribute('max','154953');
  await expect(page.locator('.t1-map polygon')).toBeVisible({timeout:20000});
  await page.locator('.t1-ask input').fill('How many passes were completed?');
  await page.locator('.t1-send').click();
  const total = info.summary.clip_stats.events.filter((e:{kind:string})=>e.kind==='completed').length;
  expect(total).toBeGreaterThan(0);
  await expect(page.locator('.t1-response')).toContainText(total+' estimated completed pass');
  if(info.summary.clean_fusion) {
    await page.getByLabel('Filter match events').selectOption('completed');
    await expect(page.locator('.t1-share button.t1-jump')).toHaveCount(total);
  }
  await slider.fill('25029');
  const ids = await page.locator('.t1-person[data-player]').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('data-track')));
  await slider.fill('25030');
  const after = await page.locator('.t1-person[data-player]').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('data-track')));
  const shared=after.find(id=>ids.includes(id));
  expect(shared).toBeTruthy();
  await page.locator('.t1-person[data-track="'+shared+'"]').dispatchEvent('click');
  await slider.fill('25029');
  await expect(page.locator('.t1-focus')).toContainText('#'+info.summary.roster[shared!]);
  await page.getByText('Show my player’s stats').click();
  await expect(page.locator('.t1-response')).toContainText('visible');
  const pass = page.locator('.t1-share button').filter({hasText:'Pass #'}).first();
  await pass.click({timeout:30000});
  await expect(page.locator('.t1-map')).toBeVisible();
  await expect(page.locator('video')).toHaveAttribute('src',root+'/video.mp4');
  await expect(page.locator('.t1-person').first()).toBeVisible({timeout:15000});
});
