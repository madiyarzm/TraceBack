import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { db, reset } from '../src/db.js';
import { listProjects } from '../src/api/projects.js';

function seed(orgId, count) {
  for (let i = 0; i < count; i++) {
    db.projects.push({ id: `${orgId}_p${String(i).padStart(4, '0')}`, orgId, name: `Project ${i}`, createdAt: 1767225600000 + i });
  }
}

beforeEach(() => reset());

test('lists the org\'s projects, oldest first', () => {
  seed('org_a', 3);
  seed('org_b', 2);
  const res = listProjects({ orgId: 'org_a' });
  assert.equal(res.status, 200);
  assert.deepEqual(res.body.projects.map((p) => p.name), ['Project 0', 'Project 1', 'Project 2']);
});
