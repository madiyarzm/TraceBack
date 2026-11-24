import { ReactNode, useEffect, useRef, useState } from 'react';

/**
 * Smooth expand/collapse for content of any height (grid-track 0fr → 1fr, see
 * `.tb-collapse` in index.css). Children mount on open and unmount after the
 * close transition, so heavy bodies (diffs, raw logs) cost nothing while shut.
 */
export default function Collapse({ open, children }: { open: boolean; children: ReactNode }) {
  const [mounted, setMounted] = useState(open);
  const [shown, setShown]     = useState(open);
  const raf = useRef<number[]>([]);

  useEffect(() => {
    raf.current.forEach(cancelAnimationFrame);
    raf.current = [];
    if (open) {
      setMounted(true);
      // Two frames: commit the closed state first, then open, so it transitions.
      raf.current.push(requestAnimationFrame(() => {
        raf.current.push(requestAnimationFrame(() => setShown(true)));
      }));
      return;
    }
    setShown(false);
    // Fallback in case transitionend never fires (reduced motion, hidden tab).
    const t = setTimeout(() => setMounted(false), 320);
    return () => clearTimeout(t);
  }, [open]);

  useEffect(() => () => raf.current.forEach(cancelAnimationFrame), []);

  if (!mounted) return null;
  return (
    <div
      className={`tb-collapse${shown ? ' is-open' : ''}`}
      onTransitionEnd={(e) => {
        if (e.target === e.currentTarget && !open) setMounted(false);
      }}
    >
      <div className="tb-collapse-inner">{children}</div>
    </div>
  );
}
