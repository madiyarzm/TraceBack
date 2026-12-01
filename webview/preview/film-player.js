// Film player (dev only): plays the captured three-agent session (film.json)
// into the real webview on a clock the director controls, and holds the
// install step until someone clicks Approve or Deny — like the extension does.
//
//   __film.run(rate)        advance the clock (capture-seconds per second)
//   __film.pause()
//   __film.until(sec)       resolves when the clock reaches `sec`
//   __film.untilMain(sec)   same, on the main agent's clock (stops while held)
//   __film.show(label)      put an agent's session in front
const raw = await fetch('/preview/film.json').then((r) => r.json());
// The capture ran compressed; real agent work takes minutes. Stretch time by K
// and start "now", so durations and "x ago" labels read like a real session.
const K = 18;
const base = Date.now();
const at = (ts) => base + (ts - raw.t0) * K;
const film = {
  t0: base,
  sessions: raw.sessions.map((s) => ({
    ...s,
    startedAt: at(s.startedAt),
    nodes: s.nodes.map((n) => ({
      ...n, timestamp: at(n.timestamp), durationMs: n.durationMs ? n.durationMs * K : n.durationMs,
      batchItems: n.batchItems?.map((b) => ({ ...b, durationMs: b.durationMs ? b.durationMs * K : b.durationMs })),
    })),
    turnEnds: (s.turnEnds ?? []).map((e) => ({ ...e, timestamp: at(e.timestamp) })),
    ledger: (s.ledger ?? []).map((l) => ({ ...l, timestamp: at(l.timestamp) })),
    anomalyHistory: (s.anomalyHistory ?? []).map((a) => ({ ...a, detectedAt: at(a.detectedAt) })),
  })),
};
const t0 = film.t0;
let T = 0;               // clock, ms since t0 (capture time)
let rate = 0;
let shown = film.sessions[0].id;
const shift = {};        // per-session time lost waiting on you
let hold = null;         // { sessionId, at, approval }
let denied = null;       // { note }
let released = new Set();
const waiters = [];

const main = film.sessions.find((s) => s.label === 'orbit-api');
const installNode = main.nodes.find((n) => String(n.toolInput?.command ?? '').includes('npm install base64url'));
const pkgEdit = main.nodes.find((n) => n.timestamp > installNode.timestamp && String(n.toolInput?.file_path ?? '').endsWith('package.json'));

function local(s) {
  if (hold && hold.sessionId === s.id) return hold.at;
  return T - (shift[s.id] ?? 0);
}

function snapshot(s) {
  const now = t0 + local(s);
  let nodes = s.nodes.filter((n) => n.timestamp <= now).map((n) => {
    if (n.toolName.startsWith('__') || n.timestamp + (n.durationMs ?? 0) <= now) return n;
    return { ...n, status: 'pending', detail: undefined, durationMs: undefined, testsRan: undefined, coverage: undefined };
  });
  if (s.id === main.id && denied) {
    nodes = nodes.filter((n) => n.id !== pkgEdit?.id).map((n) => n.id === installNode.id
      ? { ...n, status: 'error', detail: `⛔ Denied by you${denied.note ? `: ${denied.note}` : ''}`, durationMs: n.durationMs }
      : n);
  }
  if (hold && hold.sessionId === s.id) nodes = nodes.map((n) => (n.id === installNode.id ? { ...n, status: 'pending', detail: undefined } : n));
  const lastEnd = Math.max(...(s.turnEnds ?? []).map((e) => e.timestamp));
  return {
    ...s, nodes,
    nodeCount: nodes.filter((n) => !n.toolName.startsWith('__')).length,
    turnEnds: (s.turnEnds ?? []).filter((e) => e.timestamp <= now),
    ledger: (s.ledger ?? []).filter((l) => l.timestamp <= now),
    anomalyHistory: (s.anomalyHistory ?? []).filter((a) => a.detectedAt <= now),
    anomaly: undefined,
    stopped: now >= lastEnd,
  };
}

function send() {
  const all = film.sessions.filter((s) => s.startedAt <= t0 + local(s)).map(snapshot);
  const approvals = hold ? [hold.approval] : [];
  window.postMessage({ type: 'session_update', session: { id: shown }, allSessions: all, history: [], approvals, reviewed: window.__reviewed ?? [] }, '*');
}

window.__onVsMessage = (m) => {
  if (m.type === 'resolve_approval' && hold && m.id === hold.approval.id) {
    shift[hold.sessionId] = T - hold.at;
    if (m.decision === 'deny') denied = { note: m.note?.trim() };
    released.add(hold.sessionId);
    hold = null;
    send();
  }
  if (m.type === 'set_reviewed') {
    const r = new Set(window.__reviewed ?? []);
    if (m.reviewed) r.add(m.key); else r.delete(m.key);
    window.__reviewed = [...r];
    send();
  }
};

let last = performance.now();
function tick(now) {
  const dt = now - last;
  last = now;
  if (rate > 0) {
    T += dt * rate;
    // The install step waits for a person, like the real hook.
    if (!hold && !released.has(main.id) && t0 + local(main) >= installNode.timestamp) {
      hold = { sessionId: main.id, at: installNode.timestamp - t0, approval: {
        id: 'ap-film', sessionId: main.id, what: 'install base64url', rule: 'Installing packages',
        toolName: 'Bash', command: 'npm install base64url', cwd: '/Users/dev/orbit-api', requestedAt: Date.now() } };
    }
    for (const w of [...waiters]) if (w.done()) { waiters.splice(waiters.indexOf(w), 1); w.resolve(); }
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
setInterval(() => { if (rate > 0) send(); }, 120);

window.__film = {
  run: (r = 1) => { rate = r * K; },
  pause: () => { rate = 0; send(); },
  until: (sec) => new Promise((resolve) => waiters.push({ done: () => T >= sec * 1000 * K, resolve })),
  /** Resolves when the main agent's own clock (it stops while held) reaches `sec`. */
  untilMain: (sec) => new Promise((resolve) => waiters.push({ done: () => !hold && local(main) >= sec * 1000 * K, resolve })),
  show: (label) => { shown = film.sessions.find((s) => s.label === label)?.id ?? shown; send(); },
  holding: () => !!hold,
  get t() { return T / 1000 / K; },
};
window.addEventListener('load', () => setTimeout(send, 300));
