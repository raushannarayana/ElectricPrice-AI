import { Download, Trash2, UploadCloud, Wand2 } from 'lucide-react';
import { FormEvent, useState } from 'react';
import { api, ApiError, Dataset, download } from '../api';
import { Badge, Card, EmptyState, ErrorState, Field, Notes, Spinner, Table } from '../components/ui';
import { fmt, fmtTs } from '../hooks';
import { useApp } from '../store';

const TZ = ['UTC', 'Europe/Berlin', 'Europe/Paris', 'Europe/Madrid', 'Europe/Amsterdam', 'Europe/London', 'Asia/Kolkata', 'America/New_York', 'America/Chicago', 'America/Los_Angeles', 'Australia/Sydney'];
const CANON = ['timestamp', 'date', 'hour', 'price', 'load', 'temperature', 'wind_speed', 'solar_radiation', 'cloud_cover', 'wind_generation', 'solar_generation', 'hydro_generation', 'thermal_generation', 'nuclear_generation'];

export function QualityReport({ q }: { q: Record<string, any> }) {
  if (!q || !Object.keys(q).length) return <p className="text-sm text-slate-500">No quality report.</p>;
  const miss = Object.entries(q.missing_pct_after ?? {}) as [string, number][];
  return (
    <div className="space-y-3 text-sm">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {[['Quality score', `${fmt(q.quality_score, 0)}/100`], ['Hourly rows', (q.rows_hourly ?? 0).toLocaleString()], ['Target coverage', `${fmt(q.coverage_pct, 1)}%`], ['Longest gap', `${q.gaps?.longest_hours ?? 0} h`]]
          .map(([l, v]) => <div key={l} className="rounded-lg bg-slate-100 p-3 dark:bg-slate-800"><div className="text-xs text-slate-500">{l}</div><div className="text-lg font-semibold">{v}</div></div>)}
      </div>
      <Notes items={q.warnings ?? []} />
      {q.actions?.length > 0 && <div><div className="label">Preprocessing applied</div><ul className="list-disc pl-5 text-xs">{q.actions.map((a: string, i: number) => <li key={i}>{a}</li>)}</ul></div>}
      <div className="grid gap-4 md:grid-cols-2">
        <div><div className="label">Missing values after cleaning (%)</div>
          <Table head={['Column', 'Missing %', 'Before %', 'Imputed']} rows={miss.map(([c, v]) => [c, fmt(v, 2), fmt(q.missing_pct_before?.[c], 2), q.imputed_values?.[c] ?? 0])} /></div>
        <div><div className="label">Checks</div>
          <Table head={['Check', 'Result']} rows={[['Input step (min)', q.inferred_step_minutes ?? '-'], ['Duplicate timestamps merged', q.duplicates_merged ?? 0], ['Invalid timestamps', q.invalid_timestamps ?? 0],
            ['Negative price hours', q.negative_price_hours ?? '-'], ['IQR price outliers (3×)', q.price_iqr_outliers ?? '-'], ['Gaps > 24 h', q.gaps?.gaps_over_24h ?? 0],
            ['Out-of-range → NaN', JSON.stringify(q.out_of_range_set_to_nan ?? {})], ['Usable for', Object.entries(q.usable_for ?? {}).filter(([, v]) => v).map(([k]) => k).join(', ') || 'neither (too little data)']]} /></div>
      </div>
    </div>
  );
}

export default function DataManagement() {
  const { datasets, dataset, setDatasetId, reloadDatasets, datasetsLoading, datasetsError, markets, prefs, health } = useApp();
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState('');
  const [days, setDays] = useState(730);
  const [file, setFile] = useState<File | null>(null);
  const [inspect, setInspect] = useState<any>(null);
  const [mapping, setMapping] = useState<Record<string, string>>({});
  const [opt, setOpt] = useState({ name: '', market_id: prefs.default_market, timezone: 'UTC', price_unit: 'currency/MWh', power_unit: 'MW', dayfirst: false, decimal: '.' });
  const [fetchOpt, setFetchOpt] = useState({ market_id: 'DE_LU', start: '', end: '', include_weather: true });
  const [view, setView] = useState<Dataset | null>(null);
  const run = async (key: string, fn: () => Promise<void>) => { setBusy(key); setMsg(null); try { await fn(); } catch (e) { setMsg({ ok: false, text: (e as ApiError).message }); } finally { setBusy(''); } };

  const doInspect = (f: File) => run('inspect', async () => {
    setFile(f); setInspect(null);
    const fd = new FormData(); fd.append('file', f); fd.append('decimal', opt.decimal);
    const r = await api.upload('/datasets/inspect', fd);
    setInspect(r); setMapping(Object.fromEntries(Object.entries(r.detected_mapping).filter(([, v]) => v).map(([k, v]) => [k, v as string])));
    setOpt((o) => ({ ...o, name: o.name || f.name.replace(/\.[^.]+$/, '') }));
  });
  const doUpload = (e: FormEvent) => { e.preventDefault(); if (!file) return;
    run('upload', async () => {
      const fd = new FormData(); fd.append('file', file); Object.entries(opt).forEach(([k, v]) => fd.append(k, String(v))); fd.append('mapping', JSON.stringify(mapping));
      const ds: Dataset = await api.upload('/datasets/upload', fd);
      await reloadDatasets(); setDatasetId(ds.id); setView(ds); setFile(null); setInspect(null);
      setMsg({ ok: true, text: `Dataset "${ds.name}" imported: ${ds.n_rows.toLocaleString()} hourly rows.` });
    }); };
  const mk = markets.find((m) => m.id === fetchOpt.market_id);

  return (
    <>
      <div><h1 className="text-xl font-semibold text-slate-900 dark:text-white">Data management</h1>
        <p className="text-sm text-slate-500">Upload CSV/Excel, fetch from ENTSO-E, or create a labelled demo dataset. Data is validated, converted to UTC/hourly and quality-checked on import.</p></div>
      {msg && <div role="status" className={`rounded-lg p-3 text-sm ${msg.ok ? 'bg-emerald-50 text-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-200' : 'bg-red-50 text-red-800 dark:bg-red-950/40 dark:text-red-300'}`}>{msg.text}</div>}
      <div className="grid gap-4 lg:grid-cols-3">
        <Card title="Demo data (synthetic)" subtitle="Simulated, always labelled DEMO - not real market data">
          <Field label="History length (days)">{(id) => <input id={id} type="number" min={90} max={1500} className="input" value={days} onChange={(e) => setDays(Number(e.target.value))} />}</Field>
          <button className="btn-primary mt-3 w-full" disabled={!!busy || days < 90 || days > 1500} onClick={() => run('demo', async () => { const d = await api.post<Dataset>('/datasets/demo', { days, seed: 7, market_id: prefs.default_market }); await reloadDatasets(); setDatasetId(d.id); setMsg({ ok: true, text: 'Synthetic demo dataset created.' }); })}>
            <Wand2 size={16} />{busy === 'demo' ? 'Generating…' : 'Create demo dataset'}</button>
          <p className="mt-2 text-xs text-slate-500">≥ 24 months recommended: with 12 months, models may fail to beat naive baselines in validation.</p>
        </Card>
        <Card title="Live data: ENTSO-E (+ Open-Meteo weather)" subtitle="Official Transparency Platform API">
          {!health?.entsoe_configured && <Notes tone="slate" items={['ENTSOE_API_TOKEN is not configured on the server. Add a free token to .env and restart, or use CSV upload.']} />}
          <form className="mt-2 space-y-2" onSubmit={(e) => { e.preventDefault(); run('fetch', async () => { const d = await api.post<Dataset>('/datasets/fetch', { ...fetchOpt, start: fetchOpt.start + 'T00:00:00', end: fetchOpt.end + 'T00:00:00' }); await reloadDatasets(); setDatasetId(d.id); setView(d); setMsg({ ok: true, text: 'Live data imported.' }); }); }}>
            <Field label="Market">{(id) => <select id={id} className="input" value={fetchOpt.market_id} onChange={(e) => setFetchOpt({ ...fetchOpt, market_id: e.target.value })}>{markets.filter((m) => m.live_adapter).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select>}</Field>
            <div className="grid grid-cols-2 gap-2"><Field label="Start">{(id) => <input id={id} required type="date" className="input" value={fetchOpt.start} onChange={(e) => setFetchOpt({ ...fetchOpt, start: e.target.value })} />}</Field>
              <Field label="End">{(id) => <input id={id} required type="date" className="input" value={fetchOpt.end} onChange={(e) => setFetchOpt({ ...fetchOpt, end: e.target.value })} />}</Field></div>
            <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={fetchOpt.include_weather} onChange={(e) => setFetchOpt({ ...fetchOpt, include_weather: e.target.checked })} />Include Open-Meteo weather</label>
            <button className="btn-primary w-full" disabled={!!busy || !health?.entsoe_configured}>{busy === 'fetch' ? 'Fetching…' : 'Fetch from ENTSO-E'}</button>
            {mk && <p className="text-xs text-slate-500">{mk.source}</p>}
          </form>
        </Card>
        <Card title="Upload CSV / Excel" subtitle={`.csv .txt .xlsx · max ${25} MB`}>
          <label className="flex cursor-pointer flex-col items-center gap-2 rounded-xl border-2 border-dashed border-slate-300 p-5 text-center text-sm hover:border-brand-500 dark:border-slate-700">
            <UploadCloud size={24} className="text-slate-400" /><span>{file ? file.name : 'Choose a file to inspect'}</span>
            <input type="file" className="sr-only" accept=".csv,.txt,.xlsx" onChange={(e) => e.target.files?.[0] && doInspect(e.target.files[0])} /></label>
          {busy === 'inspect' && <Spinner label="Reading file" />}
        </Card>
      </div>

      {inspect && (
        <Card title="Map columns and import" subtitle={`${inspect.n_rows.toLocaleString()} rows detected. Verify the automatic mapping.`}>
          <form onSubmit={doUpload} className="space-y-4">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {CANON.map((c) => (
                <Field key={c} label={c.replace(/_/g, ' ')}>{(id) => <select id={id} className="input" value={mapping[c] ?? ''} onChange={(e) => setMapping({ ...mapping, [c]: e.target.value })}>
                  <option value="">- none -</option>{inspect.columns.map((col: string) => <option key={col}>{col}</option>)}</select>}</Field>))}
            </div>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Field label="Dataset name">{(id) => <input id={id} className="input" maxLength={200} value={opt.name} onChange={(e) => setOpt({ ...opt, name: e.target.value })} />}</Field>
              <Field label="Market">{(id) => <select id={id} className="input" value={opt.market_id} onChange={(e) => setOpt({ ...opt, market_id: e.target.value })}>{markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select>}</Field>
              <Field label="Timestamp timezone" tip="Timezone of naive timestamps in the file. Converted to UTC; DST-ambiguous hours are dropped and reported.">{(id) => <input id={id} list="tzs" className="input" value={opt.timezone} onChange={(e) => setOpt({ ...opt, timezone: e.target.value })} />}</Field>
              <Field label="Price unit">{(id) => <select id={id} className="input" value={opt.price_unit} onChange={(e) => setOpt({ ...opt, price_unit: e.target.value })}>{inspect.price_units.map((u: string) => <option key={u}>{u}</option>)}</select>}</Field>
              <Field label="Power/energy unit">{(id) => <select id={id} className="input" value={opt.power_unit} onChange={(e) => setOpt({ ...opt, power_unit: e.target.value })}>{inspect.power_units.map((u: string) => <option key={u}>{u}</option>)}</select>}</Field>
              <Field label="Decimal separator">{(id) => <select id={id} className="input" value={opt.decimal} onChange={(e) => setOpt({ ...opt, decimal: e.target.value })}><option value=".">. (dot)</option><option value=",">, (comma)</option></select>}</Field>
              <label className="flex items-end gap-2 pb-2 text-sm"><input type="checkbox" checked={opt.dayfirst} onChange={(e) => setOpt({ ...opt, dayfirst: e.target.checked })} />Day-first dates (31/12/2024)</label>
            </div>
            <datalist id="tzs">{TZ.map((t) => <option key={t} value={t} />)}</datalist>
            <details className="text-xs"><summary className="cursor-pointer text-slate-500">Preview first rows</summary><pre className="mt-2 max-h-48 overflow-auto rounded bg-slate-100 p-2 dark:bg-slate-800">{JSON.stringify(inspect.preview, null, 1)}</pre></details>
            <div className="flex gap-2"><button className="btn-primary" disabled={!!busy || !(mapping.timestamp || (mapping.date && mapping.hour))}>{busy === 'upload' ? 'Importing…' : 'Validate and import'}</button>
              <button type="button" className="btn-ghost" onClick={() => { setInspect(null); setFile(null); }}>Cancel</button></div>
          </form>
        </Card>
      )}

      <Card title="Datasets">
        {datasetsLoading ? <Spinner /> : datasetsError ? <ErrorState message={datasetsError} onRetry={reloadDatasets} /> : !datasets.length ? <EmptyState title="No datasets yet" text="Create the demo dataset or upload a file above." /> : (
          <Table head={['', 'Name', 'Market', 'Source', 'Range (UTC)', 'Rows', 'Quality', 'Columns', 'Actions']} rows={datasets.map((d) => [
            <input key="r" type="radio" name="ds" aria-label={`Select ${d.name}`} checked={dataset?.id === d.id} onChange={() => setDatasetId(d.id)} />,
            <span key="n" className="font-medium">{d.name} {d.is_demo && <Badge tone="amber">DEMO</Badge>}</span>, d.market_id, d.source,
            `${d.start_ts?.slice(0, 10)} → ${d.end_ts?.slice(0, 10)}`, d.n_rows.toLocaleString(), `${fmt(d.quality?.quality_score, 0)}/100`, d.columns.length,
            <span key="a" className="flex gap-1">
              <button className="btn-ghost px-2 py-1" onClick={() => setView(d)}>Quality</button>
              <button className="btn-ghost px-2 py-1" aria-label="Export CSV" onClick={() => run('exp', () => download(`/datasets/${d.id}/export.csv`, `dataset_${d.id}.csv`))}><Download size={14} /></button>
              {!d.is_demo && d.source !== 'demo_synthetic' && <button className="btn-ghost px-2 py-1" title="Append real Open-Meteo forecast weather for the coming days" onClick={() => run('wf', async () => { await api.post(`/datasets/${d.id}/weather-forecast`); await reloadDatasets(); setMsg({ ok: true, text: 'Forecast weather appended.' }); })}>+Weather fcst</button>}
              <button className="btn-danger px-2 py-1" aria-label={`Delete ${d.name}`} onClick={() => confirm(`Delete "${d.name}" and its models?`) && run('del', async () => { await api.del(`/datasets/${d.id}`); await reloadDatasets(); })}><Trash2 size={14} /></button></span>])} />
        )}
      </Card>
      {view && <Card title={`Data-quality report: ${view.name}`} actions={<button className="btn-ghost" onClick={() => setView(null)}>Close</button>}><QualityReport q={view.quality} /></Card>}
    </>
  );
}
