import { db } from '../db.js';
import { PLANS } from '../billing/plans.js';

/** GET /org: the caller's org, as the settings and billing pages show it. */
export function getOrg(ctx) {
  const org = db.orgs.get(ctx.orgId);
  if (!org) return { status: 404, body: { error: 'org not found' } };
  return {
    status: 200,
    body: {
      id: org.id,
      name: org.name,
      plan: PLANS[org.plan].name,
      seats: org.seatCredits,
    },
  };
}
