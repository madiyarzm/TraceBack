import { chapterBadge, PromptChapter, timeAgo, ChapterBadge } from '../chapters';

interface Props {
  chapters:       PromptChapter[];
  selectedIndex:  number;             // chapter.index of the focused chapter
  isLive:         boolean;
  /** chapter.index → anomaly count (for the badge). */
  anomalyCounts:  Map<number, number>;
  onSelect:       (index: number) => void;
}


/**
 * Left-rail chapter index: one row per user prompt, newest last, with a
 * status badge and action count. Clicking focuses the main panel on that
 * prompt's slice of the session.
 */
export default function PromptList({ chapters, selectedIndex, isLive, anomalyCounts, onSelect }: Props) {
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
          onClick={() => onSelect(c.index)}
        />
      ))}
    </div>
  );
}

function PromptRow({ chapter, selected, badge, onClick }: {
  chapter:  PromptChapter;
  selected: boolean;
  badge:    { badge: ChapterBadge; label: string };
  onClick:  () => void;
}) {
  const preview = chapter.text.replace(/\s+/g, ' ').slice(0, 140);
  // Only exceptions get a word: "done" is the normal state and stays silent.
  const flag =
    badge.badge === 'active'    ? { text: 'Working', color: 'var(--tb-blue)' }
    : badge.badge === 'errors'    ? { text: badge.label, color: 'var(--tb-amber)' }
    : badge.badge === 'anomalies' ? { text: badge.label, color: 'var(--tb-red)' }
    : null;

  return (
    <div
      className="tb-row"
      onClick={onClick}
      style={{
        padding: '7px 10px',
        borderRadius: 6,
        background: selected ? 'var(--tb-selected)' : undefined,
        cursor: 'pointer',
      }}
    >
      <div style={{
        fontSize: 13, lineHeight: 1.4,
        color: badge.badge === 'queued' ? 'var(--tb-text-muted)' : 'var(--tb-text)',
        overflow: 'hidden',
        display: '-webkit-box',
        WebkitLineClamp: 2, WebkitBoxOrient: 'vertical',
      }}>
        {preview}
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 3, fontSize: 12, color: 'var(--tb-text-dim)' }}>
        {flag && <span style={{ color: flag.color }}>{flag.text}</span>}
        {flag && <span>·</span>}
        <span>{chapter.actionCount > 0 ? `${chapter.actionCount} action${chapter.actionCount === 1 ? '' : 's'}` : 'no actions'}</span>
        <span style={{ flex: 1 }} />
        <span>{badge.badge === 'active' ? 'now' : timeAgo(chapter.timestamp)}</span>
      </div>
    </div>
  );
}
