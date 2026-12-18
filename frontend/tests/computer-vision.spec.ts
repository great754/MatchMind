import { test, expect } from '@playwright/test';

test('T1 video playback, overlay controls, selects, seeking and mobile layout', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('/computer-vision?clip=test_match');
  await expect(page.locator('.t1-figure')).toHaveText('84.94%', { timeout: 30000 });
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
  await expect(page.locator('.t1-owner')).toHaveText('Possession #68');
  await expect(step).toHaveValue('356');
  await page.locator('.t1-person').last().click();
  await expect(page.locator('.t1-readout h3')).toContainText('Track #');
  await page.getByRole('button', { name: 'Clear player' }).click();
  await page.getByRole('button', { name: 'Players', exact: true }).click();
  await expect(page.locator('.t1-person')).toHaveCount(0);
  await page.getByRole('button', { name: 'Players', exact: true }).click();
  await page.locator('.t1-metrics summary').click();
  await expect(page.locator('.t1-metrics table')).toContainText('457');
  await page.getByRole('searchbox').fill('team goal');
  await page.locator('.t1-list button').click();
  await expect(page.locator('.t1-figure')).toHaveText('74.20%');
  await expect(page.locator('.t1-person').first()).toBeVisible();
  await expect(step).toHaveValue('0');
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.screenshot({ path: '../outputs/t1/mobile.png', fullPage: true });
  expect(errors).toEqual([]);
});

test('every registered T1 clip has playable frames and an annotated download', async ({ page, request }) => {
  const { clips } = await (await request.get('/api/cv/t1/catalog')).json();
  expect(clips.length).toBeGreaterThanOrEqual(23);
  await page.goto('/computer-vision');
  for (const clip of clips) {
    expect(clip.status, clip.id).toBe('ready');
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
    await expect(page.locator('.t1-figure')).toHaveText(
      clip.summary.coverage === null ? '—' : (clip.summary.coverage * 100).toFixed(2) + '%',
    );
    const map = page.getByLabel('Pitch homography');
    await expect(map).toHaveAttribute('data-frame', String(target));
    if (await map.locator('.t1-map-gap').count()) {
      await map.getByRole('button', { name: 'Next mapped frame' }).click();
    }
    await expect(map.locator('polygon')).toHaveCount(1);
    await expect(map.getByRole('button', { name: /Select track/ }).first()).toBeVisible();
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
  await expect(page.locator('.t1-figure')).toHaveText('43.56%');
  await page.getByRole('combobox', { name: 'Playback speed' }).selectOption('0.25');
  await expect
    .poll(() => page.locator('video').evaluate((v: HTMLVideoElement) => v.playbackRate))
    .toEqual(0.25);
  await page.getByRole('button', { name: 'Next reviewed miss' }).click();
  await expect(page.locator('.t1-reference')).toHaveCount(1);
  await expect(page.locator('.t1-checks')).toContainText('9 of 31');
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
  const marker = map.getByRole('button', { name: /Select track/ }).last();
  const id = (await marker.getAttribute('aria-label'))!.split(' ').at(-1);
  await marker.click();
  await expect(page.locator('.t1-readout h3')).toContainText('Track #' + id);
  await expect(marker).toHaveAttribute('aria-pressed', 'true');
  await page.screenshot({ path: '../outputs/t1/pitch-example.png' });
  await page.getByRole('button', { name: 'Players', exact: true }).click();
  await expect(map.getByRole('button', { name: /Select track/ })).toHaveCount(0);
  await page.locator('#t1-test_match').click();
  await expect(map).toContainText('431 / 538 mapped');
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
  await expect(map).toContainText('No reliable camera fit');
  await expect(map.locator('polygon')).toHaveCount(0);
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
  await page.getByRole('slider').fill('374');
  await expect(page.locator('.t1-owner')).toHaveText('Possession #68');
  await page.getByRole('button', { name: 'Next frame' }).click();
  await expect(badge).toHaveText('Inferred · Near #68');
  await expect(page.locator('.t1-owner')).toHaveCount(0);
  await expect(page.locator('.t1-pitch-inferred')).toHaveCount(0);
  await expect(page.locator('.t1-inference-note')).toContainText('held possession');
  await expect(page.locator('.t1-figure')).toHaveText('84.94%');
  await page.screenshot({ path: '../outputs/t1/inferred-ball.png' });
  await page.getByRole('button', { name: 'Next frame' }).click();
  await expect(badge).toContainText('Observed');
  await expect(page.locator('.t1-inferred')).toHaveCount(0);
  await page.locator('#t1-giroud').click();
  await expect(page.locator('.t1-figure')).toHaveText('43.56%');
  await expect(page.getByRole('button', { name: 'Next estimate' })).toHaveCount(0);
});
