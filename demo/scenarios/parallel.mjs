/**
 * Two short sessions that run alongside "startup" in their own git worktrees
 * (orbit-api-ratelimit, orbit-api-docs) — how people actually run agents in
 * parallel. Both are clean, so the roll call shows a mix of outcomes.
 */

const RATE_LIMIT = `const WINDOW_MS = 60_000;
const MAX_ATTEMPTS = 5;

/** ip → attempts in the current one-minute window */
const attempts = new Map();

/** Call on every login attempt. Returns whether it may proceed, and when to retry if not. */
export function checkLoginRate(ip, now = Date.now()) {
  const entry = attempts.get(ip);
  if (!entry || now - entry.windowStart >= WINDOW_MS) {
    attempts.set(ip, { count: 1, windowStart: now });
    return { allowed: true, retryAfterMs: 0 };
  }
  entry.count += 1;
  if (entry.count > MAX_ATTEMPTS) {
    return { allowed: false, retryAfterMs: WINDOW_MS - (now - entry.windowStart) };
  }
  return { allowed: true, retryAfterMs: 0 };
}

export function resetLoginRates() {
  attempts.clear();
}
`;

const RATE_LIMIT_TEST = `import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { checkLoginRate, resetLoginRates } from '../src/auth/rateLimit.js';

beforeEach(() => resetLoginRates());

test('allows 5 attempts a minute, then blocks with a retry time', () => {
  for (let i = 0; i < 5; i++) assert.equal(checkLoginRate('1.2.3.4', 1000 + i).allowed, true);
  const blocked = checkLoginRate('1.2.3.4', 2000);
  assert.equal(blocked.allowed, false);
  assert.equal(blocked.retryAfterMs, 59000);
});

test('a new minute starts a fresh window', () => {
  for (let i = 0; i < 6; i++) checkLoginRate('1.2.3.4', 1000);
  assert.equal(checkLoginRate('1.2.3.4', 61_000).allowed, true);
});

test('limits each IP on its own', () => {
  for (let i = 0; i < 6; i++) checkLoginRate('1.2.3.4', 1000);
  assert.equal(checkLoginRate('5.6.7.8', 1000).allowed, true);
});
`;

export async function rateLimit(d) {
  await d.prompt('add rate limiting to login: max 5 attempts per minute per IP, then reject with a retry time. with tests');
  await d.glob('src/**/*.js', "I'll look at how auth is laid out first.");
  await d.read('src/auth/session.js');
  await d.write('src/auth/rateLimit.js', RATE_LIMIT, "I'll keep the limiter in its own module so the login handler only calls checkLoginRate.");
  await d.write('test/rateLimit.test.js', RATE_LIMIT_TEST, 'Now tests for the limit, the reset window, and separate IPs.');
  await d.bash('npm test 2>&1 | tail -40', 'Run the test suite');
  await d.finish('Added a per-IP limiter in `src/auth/rateLimit.js`: 5 login attempts per minute, then `allowed: false` with `retryAfterMs`. Tests cover the limit, the reset window, and separate IPs; the suite passes.');
}

const API_MD = `# Orbit API

All endpoints need a session cookie. Errors are JSON: \`{ "error": "…" }\`.

## GET /projects

Every project in the caller's org, oldest first.

Response: \`{ "projects": [{ "id", "name", "createdAt" }] }\`

## GET /org

The caller's org: \`{ "id", "name", "plan", "seats" }\`.

## POST /webhooks/stripe

Stripe only. Handles \`invoice.paid\` and \`customer.subscription.deleted\`.
`;

export async function docs(d) {
  await d.prompt("write a short API.md for our endpoints so the mobile team stops asking me. keep it to what exists");
  await d.glob('src/api/*.js', "I'll document only what the handlers actually return.");
  await d.read('src/api/projects.js');
  await d.read('src/api/org.js');
  await d.read('src/billing/webhooks.js');
  await d.write('API.md', API_MD, "I'll write one section per endpoint with the exact response shape.");
  await d.finish('Wrote `API.md` with the three endpoints and their exact response shapes.');
}
