import { chapterBadge, PromptChapter, timeAgo, ChapterBadge } from '../chapters';
import { Verdict, VERDICT_TEXT } from '../report';
import StatusGlyph, { GlyphKind } from './StatusGlyph';

interface Props {
  chapters:       PromptChapter[];
  selectedIndex:  number;             // chapter.index of the focused chapter
  isLive:         boolean;
  /** chapter.index → anomaly count (for the badge). */
  anomalyCounts:  Map<number, number>;
  /** chapter.index → verdict of its report. */
  verdicts?:      Map<number, Verdict>;
  /** chapter.index of requests marked reviewed. */
  reviewed?:      Set<number>;
  onSelect:       (index: number) => void;
}


/**
 * Left-rail chapter index: one row per user prompt, newest last, with a
 * status badge and action count. Clicking focuses the main panel on that
 * prompt's slice of the session.
 */
export default function PromptList({ chapters, selectedIndex, isLive, anomalyCounts, verdicts, reviewed, onSelect }: Props) {
  if (chapters.length === 0) return null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 2, padding: '0 8px 4px' }}>
      {chapters.map((c) => (
        <PromptRow
          key={c.index}
          chapter={c}
          selected={c.index === selectedIndex}
          badge={chapterBadge(c, {
            isLast: c.index === chapters.length,
            isLive,
            anomalyCount: anomalyCounts.get(c.index) ?? 0,
          })}
          verdict={verdicts?.get(c.index)}
          reviewed={reviewed?.has(c.index) ?? false}
          onClick={() => onSelect(c.index)}
        />
      ))}
    </div>
  );
}

const VERDICT_GLYPH: Record<Verdict, GlyphKind> = {
  working: 'working', good: 'pass', check: 'warn', fix: 'fail', answered: 'neutral', empty: 'skip',
};

const VERDICT_DOT: Record<Verdict, string> = {
  working: 'var(--tb-blue)', good: 'var(--tb-green)', check: 'var(--tb-amber)',
  fix: 'var(--tb-red)', answered: 'var(--tb-text-dim)', empty: 'var(--tb-text-dim)',
};

function PromptRow({ chapter, selected, badge, verdict, reviewed, onClick }: {
  chapter:  PromptChapter;
  selected: boolean;
  badge:    { badge: ChapterBadge; label: string };
  verdict?: Verdict;
  reviewed: boolean;
  onClick:  () => void;
}) {
  const typed = (chapter.prompt?.segments ?? []).filter((x) => x.type === 'text').map((x) => x.text).join(' ');
  const preview = (typed || chapter.text).replace(/\s+/g, ' ').trim().slice(0, 140);
  const v = verdict ?? (badge.badge === 'active' ? 'working' : 'answered');
  return (
    <div
      className="tb-row"
      onClick={onClick}
      style={{ padding: '8px 10px', borderRadius: 6, background: selected ? 'var(--tb-selected)' : undefined, cursor: 'pointer' }}
    >
      <div style={{
        fontSize: 13, lineHeight: 1.4,
        color: badge.badge === 'queued' || reviewed ? 'var(--tb-text-muted)' : 'var(--tb-text)',
        overflow: 'hidden', display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical',
      }}>
        {preview}
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 7, marginTop: 4, fontSize: 12, color: 'var(--tb-text-dim)' }}>
        <StatusGlyph kind={reviewed ? 'reviewed' : VERDICT_GLYPH[v]} size={12} />
        <span style={{ color: reviewed || v === 'answered' || v === 'empty' ? undefined : VERDICT_DOT[v] }}>{reviewed ? 'Reviewed' : VERDICT_TEXT[v]}</span>
        <span style={{ flex: 1 }} />
        <span>{badge.badge === 'active' ? 'now' : timeAgo(chapter.timestamp)}</span>
      </div>
    </div>
  );
}
