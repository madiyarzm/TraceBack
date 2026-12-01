import { projectsForOrg } from '../db.js';

/** GET /projects: every project in the caller's org, oldest first. */
export function listProjects(ctx) {
  const projects = projectsForOrg(ctx.orgId).map(toJSON);
  return { status: 200, body: { projects } };
}

function toJSON(project) {
  return {
    id: project.id,
    name: project.name,
    createdAt: new Date(project.createdAt).toISOString(),
  };
}
