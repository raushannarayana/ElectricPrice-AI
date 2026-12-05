import { DependencyList, useCallback, useEffect, useRef, useState } from 'react';

export function useAsync<T>(fn: (signal: AbortSignal) => Promise<T>, deps: DependencyList, enabled = true) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [errorCode, setCode] = useState<string | null>(null);
  const [loading, setLoading] = useState(enabled);
  const [tick, setTick] = useState(0);
  const fnRef = useRef(fn);
  fnRef.current = fn;
  useEffect(() => {
    if (!enabled) { setLoading(false); return; }
    const ac = new AbortController();
    setLoading(true); setError(null); setCode(null);
    fnRef.current(ac.signal)
      .then((d) => { if (!ac.signal.aborted) { setData(d); setLoading(false); } })
      .catch((e) => { if (!ac.signal.aborted && e?.name !== 'AbortError') { setError(e.message); setCode(e.code ?? null); setData(null); setLoading(false); } });
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, enabled, tick]);
  const reload = useCallback(() => setTick((t) => t + 1), []);
  // 'pending' covers the render between enabling a query and its effect starting (data/error both still empty)
  const pending = enabled && data === null && error === null;
  return { data, error, errorCode, loading: loading || pending, reload };
}

export const fmt = (v: number | null | undefined, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? '-' : v.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d }));
export const fmtTs = (s: string | null | undefined) => (s ? new Date(s + (s.endsWith('Z') ? '' : 'Z')).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short', timeZone: 'UTC' }) + ' UTC' : '-');
