import { db } from '../db.js';
import { sendEmail } from '../email.js';
import { planFor } from './plans.js';

/** POST /webhooks/stripe, after the signature check in middleware. */
export function handleStripeEvent(event) {
  switch (event.type) {
    case 'invoice.paid':
      return onInvoicePaid(event.data.object);
    case 'customer.subscription.deleted':
      return onSubscriptionDeleted(event.data.object);
    default:
      return { ignored: event.type };
  }
}

function onInvoicePaid(invoice) {
  const org = db.orgs.get(invoice.metadata.orgId);
  if (!org) throw new Error(`invoice ${invoice.id}: unknown org ${invoice.metadata.orgId}`);

  const seats = invoice.lines.reduce((n, line) => n + line.quantity, 0);
  org.plan = planFor(invoice.lines[0]?.price) ?? org.plan;
  org.seatCredits += seats;
  org.lastPaidAt = invoice.created * 1000;
  db.invoices.set(invoice.id, { ...invoice, status: 'paid' });

  sendEmail({
    to: org.billingEmail,
    template: 'receipt',
    data: { invoiceId: invoice.id, amountCents: invoice.amount_paid, seats },
  });
  return { ok: true, seats };
}

function onSubscriptionDeleted(subscription) {
  const org = db.orgs.get(subscription.metadata.orgId);
  if (!org) return { ignored: 'unknown org' };
  org.plan = 'free';
  org.seatCredits = 0;
  return { ok: true };
}
