import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { db, reset } from '../src/db.js';
import { getOrg } from '../src/api/org.js';

beforeEach(() => {
  reset();
  db.orgs.set('org_acme', { id: 'org_acme', name: 'Acme', plan: 'team', seatCredits: 10, billingEmail: 'billing@acme.test' });
});

test('returns the org with its plan name and seats', () => {
  const res = getOrg({ orgId: 'org_acme' });
  assert.equal(res.status, 200);
  assert.equal(res.body.plan, 'Team');
  assert.equal(res.body.seats, 10);
});

test('404s for an unknown org', () => {
  assert.equal(getOrg({ orgId: 'org_nope' }).status, 404);
});
