// In-memory stand-in for Postgres, same shapes as the real tables.
// Owned by the data team: schema and query changes go through them.

export const db = {
  orgs: new Map(),      // id → { id, name, plan, seatCredits, billingEmail, lastPaidAt }
  invoices: new Map(),  // stripe invoice id → invoice + status
  projects: [],         // { id, orgId, name, createdAt }
  members: [],          // { orgId, userId, role }
  sessions: new Map(),  // token → { userId, expiresAt }
};

export function reset() {
  db.orgs.clear();
  db.invoices.clear();
  db.sessions.clear();
  db.projects.length = 0;
  db.members.length = 0;
}

/** Every project in an org, oldest first. */
export function projectsForOrg(orgId) {
  return db.projects
    .filter((p) => p.orgId === orgId)
    .sort((a, b) => a.createdAt - b.createdAt || a.id.localeCompare(b.id));
}

export function membersOf(orgId) {
  return db.members.filter((m) => m.orgId === orgId);
}
