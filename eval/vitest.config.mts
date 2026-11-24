import { defineConfig } from 'vitest/config';

// `npm run eval` — real-session evals over local data (not part of `npm test`).
export default defineConfig({
  test: {
    include:     ['eval/**/*.eval.ts'],
    environment: 'node',
    testTimeout: 600_000,
    reporters:   ['verbose'],
  },
});
