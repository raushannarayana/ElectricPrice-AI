import { Activity, BarChart3, Brain, Database, FileText, FlaskConical, Gauge, LineChart, Menu, Moon, ScanSearch, Settings, Sun, X, Zap } from 'lucide-react';
import { useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import { useApp } from '../store';
import { Badge } from './ui';

const NAV = [
  { to: '/', label: 'Overview', icon: Gauge }, { to: '/price-forecast', label: 'Price Forecast', icon: LineChart },
  { to: '/demand-forecast', label: 'Demand Forecast', icon: BarChart3 }, { to: '/market-intelligence', label: 'Market Intelligence', icon: Activity },
  { to: '/anomalies', label: 'Anomaly Detection', icon: ScanSearch }, { to: '/explainable-ai', label: 'Explainable AI', icon: Brain },
  { to: '/model-lab', label: 'Model Lab', icon: FlaskConical }, { to: '/data', label: 'Data Management', icon: Database },
  { to: '/reports', label: 'Reports', icon: FileText }, { to: '/settings', label: 'Settings', icon: Settings },
];

export default function Layout() {
  const { datasets, dataset, setDatasetId, prefs, savePrefs, dark, health } = useApp();
  const [open, setOpen] = useState(false);
  const nav = (
    <nav aria-label="Main" className="flex flex-col gap-0.5 p-3">
      {NAV.map(({ to, label, icon: Icon }) => (
        <NavLink key={to} to={to} end={to === '/'} onClick={() => setOpen(false)}
          className={({ isActive }) => `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium ${isActive ? 'bg-brand-500/15 text-brand-700 dark:text-brand-400' : 'text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800'}`}>
          <Icon size={17} />{label}
        </NavLink>
      ))}
    </nav>
  );
  const brand = <div className="flex items-center gap-2 px-5 py-4"><span className="grid h-8 w-8 place-items-center rounded-lg bg-ink-800 text-brand-400"><Zap size={18} /></span><div><div className="text-sm font-semibold leading-tight text-slate-900 dark:text-white">ElectricPrice AI</div><div className="text-[11px] text-slate-500">Market intelligence</div></div></div>;
  return (
    <div className="min-h-screen lg:flex">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-white focus:p-2">Skip to content</a>
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-ink-800 lg:block">{brand}{nav}</aside>
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation">
          <div className="absolute inset-0 bg-black/50" onClick={() => setOpen(false)} />
          <aside className="relative h-full w-64 bg-white dark:bg-ink-800"><button aria-label="Close menu" className="absolute right-2 top-3 p-2" onClick={() => setOpen(false)}><X size={18} /></button>{brand}{nav}</aside>
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex flex-wrap items-center gap-3 border-b border-slate-200 bg-white/85 px-4 py-2.5 backdrop-blur dark:border-slate-800 dark:bg-ink-900/85">
          <button className="btn-ghost px-2 lg:hidden" aria-label="Open menu" onClick={() => setOpen(true)}><Menu size={18} /></button>
          <label className="flex items-center gap-2 text-sm"><span className="sr-only sm:not-sr-only text-slate-500">Dataset</span>
            <select className="input max-w-[16rem] py-1.5" value={dataset?.id ?? ''} onChange={(e) => setDatasetId(Number(e.target.value))} disabled={!datasets.length} aria-label="Active dataset">
              {!datasets.length && <option value="">No datasets</option>}
              {datasets.map((d) => <option key={d.id} value={d.id}>{d.is_demo ? '[DEMO] ' : ''}{d.name}</option>)}
            </select></label>
          {dataset && <span className="hidden text-xs text-slate-500 md:inline">{dataset.market_id} · {dataset.n_rows.toLocaleString()} h</span>}
          <div className="ml-auto flex items-center gap-2">
            {health && <Badge tone={health.status === 'ok' ? 'green' : 'red'}>API {health.status}</Badge>}
            <button className="btn-ghost px-2" aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'} onClick={() => savePrefs({ ...prefs, theme: dark ? 'light' : 'dark' }).catch(() => undefined)}>{dark ? <Sun size={17} /> : <Moon size={17} />}</button>
          </div>
        </header>
        {dataset?.is_demo && (
          <div role="status" className="border-b border-amber-300 bg-amber-100 px-4 py-1.5 text-center text-xs font-semibold text-amber-900 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-200">
            DEMO DATA - synthetic and simulated. Nothing shown here is a real market price, load or forecast.
          </div>
        )}
        <main id="main" className="mx-auto w-full max-w-[1500px] flex-1 space-y-4 p-4 sm:p-6"><Outlet /></main>
      </div>
    </div>
  );
}
