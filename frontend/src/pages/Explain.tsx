import { useEffect, useState } from 'react';
import { api, Forecast } from '../api';
import { Card, EmptyState, ErrorState, Field, NoModel, Segmented, Skeleton, Spinner } from '../components/ui';
import { COLORS, Plot } from '../components/Plot';
import { fmt, useAsync } from '../hooks';
import { useApp } from '../store';

export default function Explain() {
  const { dataset } = useApp();
  const id = dataset?.id;
  const [task, setTask] = useState<'price' | 'load'>('price'); const [horizon, setHorizon] = useState(24);
  const g = useAsync((s) => api.get('/explain/global', { dataset_id: id, task, horizon }, s), [id, task, horizon], !!id);
  const fc = useAsync((s) => api.get<Forecast>('/forecasts', { dataset_id: id, task, horizon }, s), [id, task, horizon], !!id);
  const [ts, setTs] = useState(''); const [cmp, setCmp] = useState('');
  useEffect(() => { if (fc.data && !ts) setTs(fc.data.points[Math.min(12, fc.data.points.length - 1)].ts); }, [fc.data, ts]);
  useEffect(() => { setTs(''); setCmp(''); }, [id, task, horizon]);
  const loc = useAsync((s) => api.get('/explain/local', { dataset_id: id, task, horizon, ts, compare_ts: cmp || undefined }, s), [id, task, horizon, ts, cmp], !!id && !!ts);
  if (!dataset) return <EmptyState title="No dataset selected" />;
  const noModel = g.errorCode === 'no_model';
  const gf = g.data?.features?.slice(0, 15).reverse() ?? [];
  const lc = loc.data;
  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-3"><div><h1 className="text-xl font-semibold text-slate-900 dark:text-white">Explainable AI</h1>
        <p className="text-sm text-slate-500">SHAP attributions for tree models. Summaries are generated from the computed numbers only.</p></div>
        <div className="flex gap-2"><Segmented label="Target" value={task} onChange={setTask} options={[{ value: 'price', label: 'Price' }, { value: 'load', label: 'Demand' }]} />
          <Segmented label="Horizon" value={horizon} onChange={setHorizon} options={[{ value: 24, label: '24 h' }, { value: 48, label: '48 h' }, { value: 168, label: '7 d' }]} /></div></div>
      {noModel ? <NoModel task={task} message={g.error!} /> : (
        <>
          <Card title="Global feature importance" subtitle={g.data ? `${g.data.model.version} · mean |SHAP| over ${g.data.n_samples} sampled hours (${g.data.unit_note})` : undefined}>
            {g.loading ? <Skeleton /> : g.error ? <ErrorState message={g.error} onRetry={g.reload} /> : (
              <>
                <Plot ariaLabel="Global SHAP feature importance" height={420} layout={{ margin: { l: 170, r: 16, t: 10, b: 40 }, hovermode: 'closest', xaxis: { title: { text: 'mean |SHAP|' } } }}
                  data={[{ type: 'bar', orientation: 'h', y: gf.map((f: any) => f.feature), x: gf.map((f: any) => f.mean_abs_shap), marker: { color: gf.map((f: any) => (f.direction_corr >= 0 ? COLORS.rose : COLORS.emerald)) }, customdata: gf.map((f: any) => f.direction_corr.toFixed(2)), hovertemplate: '%{y}<br>mean |SHAP| %{x:.2f}<br>value↔SHAP corr %{customdata}<extra></extra>' } as any]} />
                <p className="text-xs text-slate-500">Red = higher feature values tend to raise the prediction; green = lower it (sign of correlation between feature value and SHAP value).</p>
                <p className="mt-2 rounded-lg bg-slate-100 p-3 text-sm dark:bg-slate-800">{g.data.summary}</p>
              </>)}
          </Card>
          <Card title="Why is this hour's prediction higher or lower?" subtitle="Local SHAP explanation compared with another hour (default: 24 h earlier)">
            <div className="mb-3 grid gap-3 sm:grid-cols-2">
              <Field label="Explain forecast hour">{(i) => <select id={i} className="input" value={ts} onChange={(e) => setTs(e.target.value)}>{(fc.data?.points ?? []).map((p) => <option key={p.ts} value={p.ts}>{p.ts.replace('T', ' ').slice(0, 16)} - {fmt(p.yhat)}</option>)}</select>}</Field>
              <Field label="Compare with (optional, UTC)">{(i) => <input id={i} type="datetime-local" className="input" value={cmp} onChange={(e) => setCmp(e.target.value)} />}</Field></div>
            {loc.loading ? <Spinner label="Computing SHAP values" /> : loc.error ? <ErrorState message={loc.error} onRetry={loc.reload} /> : lc && (
              <div className="space-y-4">
                <p className="rounded-lg bg-brand-50 p-3 text-sm text-slate-800 dark:bg-brand-700/20 dark:text-slate-100">{lc.summary}</p>
                <div className="grid gap-4 xl:grid-cols-2">
                  <div><div className="label">Feature contributions at selected hour (value → SHAP)</div>
                    <Plot ariaLabel="Local feature contributions" height={340} layout={{ margin: { l: 150, r: 16, t: 10, b: 40 }, hovermode: 'closest' }}
                      data={[{ type: 'bar', orientation: 'h', y: [...lc.contributions].reverse().map((c: any) => `${c.feature} = ${fmt(c.value, 2)}`), x: [...lc.contributions].reverse().map((c: any) => c.shap), marker: { color: [...lc.contributions].reverse().map((c: any) => (c.shap >= 0 ? COLORS.rose : COLORS.emerald)) } } as any]} /></div>
                  <div><div className="label">What changed vs comparison hour (Δ SHAP)</div>
                    <Plot ariaLabel="Change in contributions" height={340} layout={{ margin: { l: 150, r: 16, t: 10, b: 40 }, hovermode: 'closest' }}
                      data={[{ type: 'bar', orientation: 'h', y: [...lc.changes].reverse().map((c: any) => `${c.feature}: ${fmt(c.value_before, 1)}→${fmt(c.value_now, 1)}`), x: [...lc.changes].reverse().map((c: any) => c.shap_change), marker: { color: [...lc.changes].reverse().map((c: any) => (c.shap_change >= 0 ? COLORS.rose : COLORS.emerald)) } } as any]} /></div>
                </div>
                <p className="text-xs text-slate-500">Prediction {fmt(lc.prediction, 2)} = trailing-7-day level {fmt(lc.level, 2)} + model adjustment (average adjustment {fmt(lc.expected_adjustment, 2)} + feature effects). These are model attributions, not market causes.</p>
              </div>)}
          </Card>
        </>)}
    </>
  );
}
