import { useEffect, useRef } from 'react';
import { computeChapters } from './chapters';
import { buildReport } from './report';
import type { FullSessionData } from './useSessionFeed';
import vscode from './vscodeApi';

/**
 * Tells the extension what's waiting on the person in charge, so the status
 * bar can say "1 to fix · 3 to review" and a finished request that needs
 * attention can raise a notification — even while the panel is closed.
 * Verdicts are computed here because the report logic lives in the webview.
 */
export function useInbox(sessions: FullSessionData[], reviewed: Set<string>): void {
  const seen = useRef<Set<string> | null>(null);
  useEffect(() => {
    let toFix = 0, toReview = 0;
    const finished: { key: string; verdict: string; title: string; agent: string; finding?: string }[] = [];
    for (const s of sessions) {
      const chapters = computeChapters(s.nodes);
      chapters.forEach((c, i) => {
        const live = !s.stopped && i === chapters.length - 1;
        if (live || !c.nodes.length) return;
        const end = c.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : c.endTimestamp;
        const finalText = [...(s.turnEnds ?? [])].reverse().find((e) => e.timestamp >= c.timestamp && e.timestamp <= end)?.text;
        const r = buildReport(c, { live: false, finalText, records: s.anomalyHistory, ledger: s.ledger });
        const key = `${s.id}:${c.id}`;
        if (!reviewed.has(key)) {
          if (r.verdict === 'fix') toFix++;
          if (r.verdict === 'fix' || r.verdict === 'check' || r.verdict === 'good') toReview++;
        }
        finished.push({ key, verdict: r.verdict, title: c.text.replace(/\s+/g, ' ').slice(0, 80), agent: s.label, finding: r.items[0]?.title });
      });
    }
    vscode.postMessage({ type: 'inbox', toFix, toReview });
    // First pass only learns what already finished; later passes announce new ones.
    if (seen.current === null) { seen.current = new Set(finished.map((f) => f.key)); return; }
    for (const f of finished) {
      if (seen.current.has(f.key)) continue;
      seen.current.add(f.key);
      if (f.verdict === 'fix' || f.verdict === 'check') vscode.postMessage({ type: 'request_done', ...f });
    }
  }, [sessions, reviewed]);
}
