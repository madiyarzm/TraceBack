import crypto from 'node:crypto';
import { db } from '../db.js';

const SESSION_TTL = 7 * 24 * 60 * 60; // 7 days
const REFRESH_WINDOW = 24 * 60 * 60;  // slide the expiry when less than a day is left

export function createSession(userId, now = Date.now()) {
  const token = crypto.randomBytes(24).toString('base64url');
  db.sessions.set(token, { userId, expiresAt: now + SESSION_TTL });
  return token;
}

/** Called on every authenticated request. Returns the session, or null. */
export function touchSession(token, now = Date.now()) {
  const session = db.sessions.get(token);
  if (!session) return null;
  if (session.expiresAt <= now) {
    db.sessions.delete(token);
    return null;
  }
  if (session.expiresAt - now < REFRESH_WINDOW) {
    session.expiresAt = now + SESSION_TTL;
  }
  return session;
}
