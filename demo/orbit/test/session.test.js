import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { reset } from '../src/db.js';
import { createSession, touchSession } from '../src/auth/session.js';

const NOW = 1767225600000;

beforeEach(() => reset());

test('a new session is valid right away', () => {
  const token = createSession('user_1', NOW);
  assert.equal(touchSession(token, NOW + 1000)?.userId, 'user_1');
});

test('an unknown token is rejected', () => {
  assert.equal(touchSession('nope', NOW), null);
});
