import { createContext, ReactNode, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { api, Dataset, Health, Market, Prefs } from './api';

const DEFAULT_PREFS: Prefs = { theme: 'system', default_market: 'DE_LU', default_horizon: 24, anomaly_contamination: 0.01, anomaly_z_threshold: 4, interval_level: 0.9 };

interface Ctx {
  datasets: Dataset[]; dataset: Dataset | null; setDatasetId: (id: number) => void; reloadDatasets: () => Promise<void>; datasetsLoading: boolean; datasetsError: string | null;
  health: Health | null; markets: Market[]; prefs: Prefs; savePrefs: (p: Prefs) => Promise<void>; dark: boolean;
}
const AppCtx = createContext<Ctx>(null as unknown as Ctx);
export const useApp = () => useContext(AppCtx);

export function AppProvider({ children }: { children: ReactNode }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetsLoading, setLoading] = useState(true);
  const [datasetsError, setError] = useState<string | null>(null);
  const [datasetId, setId] = useState<number | null>(() => Number(localStorage.getItem('epai-dataset')) || null);
  const [health, setHealth] = useState<Health | null>(null);
  const [markets, setMarkets] = useState<Market[]>([]);
  const [prefs, setPrefs] = useState<Prefs>(() => ({ ...DEFAULT_PREFS, theme: (localStorage.getItem('epai-theme') as Prefs['theme']) || 'system' }));
  const [sysDark, setSysDark] = useState(window.matchMedia('(prefers-color-scheme: dark)').matches);

  const reloadDatasets = useCallback(async () => {
    setLoading(true);
    try {
      const d = await api.get<Dataset[]>('/datasets');
      setDatasets(d); setError(null);
      setId((cur) => (cur && d.some((x) => x.id === cur) ? cur : d[0]?.id ?? null));
    } catch (e) { setError((e as Error).message); } finally { setLoading(false); }
  }, []);

  useEffect(() => {
    reloadDatasets();
    api.get<Health>('/health').then(setHealth).catch(() => undefined);
    api.get<Market[]>('/markets').then(setMarkets).catch(() => undefined);
    api.get<Prefs>('/settings').then((p) => { setPrefs(p); localStorage.setItem('epai-theme', p.theme); }).catch(() => undefined);
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const fn = (e: MediaQueryListEvent) => setSysDark(e.matches);
    mq.addEventListener('change', fn);
    return () => mq.removeEventListener('change', fn);
  }, [reloadDatasets]);

  const dark = prefs.theme === 'dark' || (prefs.theme === 'system' && sysDark);
  useEffect(() => { document.documentElement.classList.toggle('dark', dark); }, [dark]);
  useEffect(() => { if (datasetId) localStorage.setItem('epai-dataset', String(datasetId)); }, [datasetId]);

  const savePrefs = useCallback(async (p: Prefs) => {
    setPrefs(p); localStorage.setItem('epai-theme', p.theme);
    await api.put('/settings', p);
  }, []);

  const value = useMemo<Ctx>(() => ({
    datasets, dataset: datasets.find((d) => d.id === datasetId) ?? null, setDatasetId: setId, reloadDatasets, datasetsLoading, datasetsError, health, markets, prefs, savePrefs, dark,
  }), [datasets, datasetId, reloadDatasets, datasetsLoading, datasetsError, health, markets, prefs, savePrefs, dark]);
  return <AppCtx.Provider value={value}>{children}</AppCtx.Provider>;
}
