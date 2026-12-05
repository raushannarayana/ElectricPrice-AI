import { useState } from 'react';
import { api } from '../api';
import { Badge, Card, EmptyState, ErrorState, Field, Kpi, Segmented, Spinner, Table } from '../components/ui';
import { COLORS, Plot } from '../components/Plot';
import { fmt } from '../hooks';
import { useApp } from '../store';

const SEV = { high: COLORS.rose, medium: COLORS.amber, low: COLORS.violet } as const;

export default function Anomalies() {
  const { dataset, prefs } = useApp();
  const [c, setC] = useState(prefs.anomaly_contamination); const [z, setZ] = useState(prefs.anomaly_z_threshold); const [days, setDays] = useState<number>(90);
  const [res, setRes] = useState<any>(null); const [busy, setBusy] = useState(false); const [err, setErr] = useState<string | null>(null);
  const [sev, setSev] = useState<'all' | 'high' | 'medium' | 'low'>('all');
  if (!dataset) return <EmptyState title="No dataset selected" />;
  if (!dataset.columns.includes('price')) return <EmptyState title="Dataset has no price column" />;
  const run = async () => { setBusy(true); setErr(null); try { setRes(await api.post('/anomalies/detect', { dataset_id: dataset.id, contamination: c, z_threshold: z, days: days || undefined })); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); } };
  const s = res?.summary;
  const ev = (res?.events ?? []).filter((e: any) => sev === 'all' || e.severity === sev);
  const eps = (res?.episodes ?? []).filter((e: any) => sev === 'all' || e.severity === sev);
  return (
    <>
      <div><h1 className="text-xl font-semibold text-slate-900 dark:text-white">Anomaly detection</h1>
        <p className="text-sm text-slate-500">Isolation Forest + robust statistical z-score on price, rolling-median deviation, calendar and load residual features. Retrospective analysis.</p></div>
      <Card title="Detection settings"><div className="grid items-end gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <Field label={`Expected outlier share: ${(c * 100).toFixed(1)}%`} tip="Isolation Forest contamination parameter.">{(id) => <input id={id} type="range" min={0.001} max={0.05} step={0.001} value={c} onChange={(e) => setC(Number(e.target.value))} className="w-full accent-cyan-600" />}</Field>
        <Field label={`Robust z threshold: ${z.toFixed(1)}`}>{(id) => <input id={id} type="range" min={2} max={8} step={0.5} value={z} onChange={(e) => setZ(Number(e.target.value))} className="w-full accent-cyan-600" />}</Field>
        <Field label="Window">{(id) => <select id={id} className="input" value={days} onChange={(e) => setDays(Number(e.target.value))}><option value={30}>Last 30 days</option><option value={90}>Last 90 days</option><option value={365}>Last 12 months</option><option value={0}>Entire dataset</option></select>}</Field>
        <button className="btn-primary" onClick={run} disabled={busy}>{busy ? 'Detecting…' : 'Run detection'}</button></div></Card>
      {busy && <Spinner label="Running detectors" />}{err && <ErrorState message={err} onRetry={run} />}
      {!res && !busy && !err && <EmptyState title="No detection run yet" text="Set the sensitivity and run detection. Results are stored in the database." />}
      {res && (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4"><Kpi label="Flagged hours" value={s.n_hours_flagged} sub={`${fmt(s.pct_hours, 2)}% of hours`} /><Kpi label="Episodes" value={s.n_episodes} sub="consecutive hours merged" />
            <Kpi label="Spikes / drops" value={`${s.by_kind.spike ?? 0} / ${s.by_kind.drop ?? 0}`} /><Kpi label="Negative prices" value={s.by_kind.negative ?? 0} /></div>
          <Card title="Price with flagged anomalies" actions={<Segmented label="Severity filter" value={sev} onChange={setSev} options={[{ value: 'all', label: 'All' }, { value: 'high', label: 'High' }, { value: 'medium', label: 'Medium' }, { value: 'low', label: 'Low' }]} />}>
            <Plot ariaLabel="Price series with anomalies" height={380} layout={{ yaxis: { title: { text: 'price' } }, hovermode: 'closest' }} data={[
              { x: res.series.ts, y: res.series.value, type: 'scattergl', mode: 'lines', name: 'Price', line: { color: COLORS.slate, width: 1 } } as any,
              { x: res.series.ts, y: res.series.expected, type: 'scattergl', mode: 'lines', name: 'Rolling median', line: { color: COLORS.brand, width: 1, dash: 'dot' } } as any,
              ...(['high', 'medium', 'low'] as const).map((k) => ({ x: ev.filter((e: any) => e.severity === k).map((e: any) => e.ts), y: ev.filter((e: any) => e.severity === k).map((e: any) => e.value), type: 'scatter', mode: 'markers', name: `${k} severity`, marker: { color: SEV[k], size: 7 } } as any))]} />
            <p className="mt-2 text-xs text-slate-500">{res.method_note}</p></Card>
          <Card title={`Anomaly episodes (${eps.length})`} subtitle="Sorted by size of deviation from expected">
            <div className="max-h-96 overflow-y-auto"><Table head={['Start (UTC)', 'Hours', 'Kind', 'Peak value', 'Expected', 'Deviation', 'Severity']} empty="Nothing flagged at this setting."
              rows={eps.slice(0, 200).map((e: any) => [e.start.replace('T', ' ').slice(0, 16), e.hours, e.kind, fmt(e.peak_value), fmt(e.peak_expected), fmt(e.peak_value - e.peak_expected), <Badge key="s" tone={e.severity === 'high' ? 'red' : e.severity === 'medium' ? 'amber' : 'slate'}>{e.severity}</Badge>])} /></div></Card>
        </>
      )}
    </>
  );
}
