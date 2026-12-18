import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  testMatch: 'computer-vision.spec.ts',
  outputDir: '/tmp/tactiq-t1-browser',
  workers: 1,
  timeout: 180000,
  use: { baseURL: 'http://127.0.0.1:5173', channel: 'chrome', viewport: { width: 1440, height: 930 } },
});
