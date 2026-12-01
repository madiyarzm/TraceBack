import { defineConfig } from 'vitest/config';

// `npm run demo:capture` — records the realistic demo for the browser preview.
export default defineConfig({
  test: {
    include:     ['demo/capture.run.ts'],
    environment: 'node',
    testTimeout: 300_000,
    reporters:   ['default'],
  },
});
