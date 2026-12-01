import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { db, reset } from '../src/db.js';
import { outbox, clearOutbox } from '../src/email.js';
import { handleStripeEvent } from '../src/billing/webhooks.js';

const DAY = 24 * 60 * 60;
const JAN_1 = 1767225600;

function invoicePaid(invoiceId, quantity, created = JAN_1) {
  return {
    id: `evt_${invoiceId}`,
    type: 'invoice.paid',
    data: { object: {
      id: invoiceId, created, amount_paid: quantity * 1500,
      metadata: { orgId: 'org_acme' },
      lines: [{ price: 'price_team_monthly', quantity }],
    } },
  };
}

beforeEach(() => {
  reset();
  clearOutbox();
  db.orgs.set('org_acme', { id: 'org_acme', name: 'Acme', plan: 'starter', seatCredits: 0, billingEmail: 'billing@acme.test' });
});

test('invoice.paid credits seats and emails one receipt', () => {
  handleStripeEvent(invoicePaid('in_jan', 5));
  assert.equal(db.orgs.get('org_acme').seatCredits, 5);
  assert.equal(db.orgs.get('org_acme').plan, 'team');
  assert.equal(outbox.length, 1);
  assert.equal(outbox[0].template, 'receipt');
});

test('a mid-month seat upgrade credits the extra seats', () => {
  handleStripeEvent(invoicePaid('in_jan', 5));
  handleStripeEvent(invoicePaid('in_jan_upgrade', 3, JAN_1 + 12 * DAY)); // proration invoice
  assert.equal(db.orgs.get('org_acme').seatCredits, 8);
  assert.equal(outbox.length, 2);
});

test('subscription.deleted drops the org to free', () => {
  handleStripeEvent(invoicePaid('in_jan', 5));
  handleStripeEvent({ id: 'evt_del', type: 'customer.subscription.deleted', data: { object: { metadata: { orgId: 'org_acme' } } } });
  assert.equal(db.orgs.get('org_acme').plan, 'free');
  assert.equal(db.orgs.get('org_acme').seatCredits, 0);
});
