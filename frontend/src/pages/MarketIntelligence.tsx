import { useState } from 'react';
import { api } from '../api';
import { Card, EmptyState, ErrorState, Kpi, Notes, NoModel, Segmented, Skeleton, Spinner, Table, Tabs } from '../components/ui';
import { COLORS, Plot } from '../components/Plot';
import { fmt, useAsync } from '../hooks';
import { useApp } from '../store';

function Drivers({ id }: { id: number }) {
  const q = useAsync((s) => api.get('/intelligence', { dataset_id: id }, s), [id]);
  if (q.loading) return <Skeleton h="h-96" />;
  if (q.error) return <ErrorState message={q.error} onRetry={q.reload} />;
  const d = q.data; const st = d.stats; const u = d.unit;
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <Kpi label="Mean" value={fmt(st.mean)} unit={u} /><Kpi label="Median" value={fmt(st.median)} unit={u} /><Kpi label="Std dev" value={fmt(st.std)} unit={u} />
        <Kpi label="P5 - P95" value={`${fmt(st.p5, 0)} - ${fmt(st.p95, 0)}`} unit={u} /><Kpi label="Negative-price hours" value={`${fmt(st.negative_hours_pct, 2)}%`} />
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Average price by weekday and hour (UTC)"><Plot ariaLabel="Price heatmap by weekday and hour" height={320} layout={{ hovermode: 'closest', xaxis: { title: { text: 'hour of day (UTC)' } }, yaxis: { autorange: 'reversed' } }}
          data={[{ z: d.heatmap.z, x: d.heatmap.hours, y: d.heatmap.days, type: 'heatmap', colorscale: 'Viridis', colorbar: { title: { text: u } } } as any]} /></Card>
        {d.merit_curve && <Card title="Price vs residual load" subtitle="Residual load = demand − wind − solar. Median with 10-90% band (descriptive association)">
          <Plot ariaLabel="Merit order style curve" height={320} layout={{ xaxis: { title: { text: 'residual load (MW)' } }, yaxis: { title: { text: u } } }} data={[
            { x: [...d.merit_curve.x, ...[...d.merit_curve.x].reverse()], y: [...d.merit_curve.p90, ...[...d.merit_curve.p10].reverse()], fill: 'toself', fillcolor: 'rgba(6,182,212,0.18)', line: { width: 0 }, type: 'scatter', name: 'P10-P90', hoverinfo: 'skip' } as any,
            { x: d.merit_curve.x, y: d.merit_curve.p50, type: 'scatter', mode: 'lines+markers', name: 'Median', line: { color: COLORS.brand } } as any]} /></Card>}
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Price drivers (Spearman correlation)" subtitle="Correlation ≠ causation"><Plot ariaLabel="Driver correlations" height={300} layout={{ margin: { l: 130, r: 16, t: 10, b: 40 }, xaxis: { range: [-1, 1] }, hovermode: 'closest' }}
          data={[{ type: 'bar', orientation: 'h', y: [...d.correlations].reverse().map((c: any) => c.driver), x: [...d.correlations].reverse().map((c: any) => c.spearman), marker: { color: [...d.correlations].reverse().map((c: any) => (c.spearman > 0 ? COLORS.rose : COLORS.emerald)) } } as any]} /></Card>
        {d.renewable_quartiles && <Card title="Renewable share and price" subtitle="Hours grouped by wind+solar share of load">
          <Table head={['Quartile', 'Avg share %', `Avg price (${u})`, 'Price σ']} rows={d.renewable_quartiles.map((r: any) => [r.quartile, fmt(r.avg_share_pct), fmt(r.avg_price), fmt(r.price_std)])} />
          {d.renewables_by_hour && <Plot ariaLabel="Average wind, solar and load by hour" height={220} layout={{ xaxis: { title: { text: 'hour (UTC)' } }, yaxis: { title: { text: 'MW' } } }} data={[
            { y: d.renewables_by_hour.wind_generation, type: 'scatter', name: 'Wind', line: { color: COLORS.brand } } as any, { y: d.renewables_by_hour.solar_generation, type: 'scatter', name: 'Solar', line: { color: COLORS.amber } } as any]} />}
        </Card>}
      </div>
      <Card title="Monthly average price"><Plot ariaLabel="Monthly average price" height={240} data={[{ x: d.monthly.month, y: d.monthly.mean, type: 'bar', marker: { color: COLORS.brand } } as any]} layout={{ yaxis: { title: { text: u } } }} /></Card>
      <Notes tone="slate" items={d.notes} />
    </div>
  );
}

function Regimes({ id }: { id: number }) {
  const q = useAsync((s) => api.get('/intelligence', { dataset_id: id }, s), [id]);
  if (q.loading) return <Skeleton h="h-96" />;
  if (q.error) return <ErrorState message={q.error} onRetry={q.reload} />;
  const r = q.data.regimes; const u = q.data.unit;
  const col: Record<string, string> = { low: COLORS.emerald, normal: COLORS.slate, high: COLORS.rose };
  return (
    <div className="space-y-4">
      <Card title="Daily mean price, volatility regimes and change-points" subtitle="Marker colour = 7-day volatility tercile; dashed lines = detected mean-shift change-points">
        <Plot ariaLabel="Daily price with regimes and change points" height={380} layout={{ yaxis: { title: { text: u } }, shapes: r.change_points.map((c: any) => ({ type: 'line', x0: c.date, x1: c.date, yref: 'paper', y0: 0, y1: 1, line: { color: COLORS.violet, dash: 'dash', width: 1.5 } })) }} data={[
          { x: r.daily.date, y: r.daily.mean, type: 'scatter', mode: 'lines', name: 'Daily mean', line: { color: COLORS.slate, width: 1 } } as any,
          ...(['low', 'normal', 'high'] as const).map((k) => ({ x: r.daily.date.filter((_: any, i: number) => r.daily.regime[i] === k), y: r.daily.mean.filter((_: any, i: number) => r.daily.regime[i] === k), type: 'scatter', mode: 'markers', name: `${k} volatility`, marker: { color: col[k], size: 4 } } as any))]} />
      </Card>
      <Card title="Detected structural shifts" subtitle={r.note}>
        <Table head={['Date', 'Mean before', 'Mean after', 'Change']} empty="No significant mean shifts detected." rows={r.change_points.map((c: any) => [c.date, fmt(c.mean_before), fmt(c.mean_after), `${c.change_pct > 0 ? '+' : ''}${fmt(c.change_pct, 1)}%`])} />
        <p className="mt-2 text-xs text-slate-500">Shifts may reflect fuel prices, market rules, outages or seasonality; the platform cannot attribute a cause.</p>
      </Card>
    </div>
  );
}

function Scenarios({ id }: { id: number }) {
  const [task, setTask] = useState<'price' | 'load'>('price');
  const [horizon, setHorizon] = useState<24 | 48 | 168>(24);
  const [ov, setOv] = useState({ temperature_delta: 0, load_pct: 0, wind_pct: 0, solar_pct: 0 });
  const [res, setRes] = useState<any>(null); const [sens, setSens] = useState<any>(null);
  const [busy, setBusy] = useState(''); const [err, setErr] = useState<{ m: string; code?: string } | null>(null);
  const go = async (kind: 'scn' | 'sens') => { setBusy(kind); setErr(null);
    try { if (kind === 'scn') setRes(await api.post('/scenarios', { dataset_id: id, task, horizon, overrides: ov })); else setSens(await api.post('/sensitivity', { dataset_id: id, task, horizon })); }
    catch (e: any) { setErr({ m: e.message, code: e.code }); } finally { setBusy(''); } };
  const sl = (k: keyof typeof ov, label: string, min: number, max: number, step: number, unit: string) => (
    <div><label className="label flex justify-between" htmlFor={k}><span>{label}</span><span className="tabular-nums normal-case">{ov[k] > 0 ? '+' : ''}{ov[k]}{unit}</span></label>
      <input id={k} type="range" className="w-full accent-cyan-600" min={min} max={max} step={step} value={ov[k]} onChange={(e) => setOv({ ...ov, [k]: Number(e.target.value) })} disabled={task === 'load' && k !== 'temperature_delta'} /></div>);
  const u = res?.unit ?? sens?.unit ?? '';
  return (
    <div className="space-y-4">
      <Card title="What-if simulation" subtitle="Changes target-time inputs, then re-runs the trained model on the next forecast window">
        <div className="mb-3 flex flex-wrap gap-2"><Segmented label="Target" value={task} onChange={setTask} options={[{ value: 'price', label: 'Price' }, { value: 'load', label: 'Demand' }]} />
          <Segmented label="Horizon" value={horizon} onChange={setHorizon} options={[{ value: 24, label: '24 h' }, { value: 48, label: '48 h' }, { value: 168, label: '7 d' }]} /></div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">{sl('temperature_delta', 'Temperature', -10, 10, 0.5, ' °C')}{sl('load_pct', 'Demand', -20, 20, 1, '%')}{sl('wind_pct', 'Wind output', -60, 60, 5, '%')}{sl('solar_pct', 'Solar output', -60, 60, 5, '%')}</div>
        <div className="mt-4 flex flex-wrap gap-2"><button className="btn-primary" onClick={() => go('scn')} disabled={!!busy}>{busy === 'scn' ? 'Running…' : 'Run scenario'}</button>
          <button className="btn-ghost" onClick={() => go('sens')} disabled={!!busy}>{busy === 'sens' ? 'Running…' : 'Run sensitivity analysis'}</button>
          <button className="btn-ghost" onClick={() => setOv({ temperature_delta: 0, load_pct: 0, wind_pct: 0, solar_pct: 0 })}>Reset</button></div>
      </Card>
      {busy && <Spinner label="Running model" />}
      {err && (err.code === 'no_model' ? <NoModel message={err.m} task={task} /> : <ErrorState message={err.m} />)}
      {res && <Card title="Scenario vs baseline forecast" subtitle={res.model.version}>
        <div className="mb-3 grid grid-cols-2 gap-3 lg:grid-cols-4"><Kpi label="Baseline mean" value={fmt(res.summary.mean_baseline)} unit={u} /><Kpi label="Scenario mean" value={fmt(res.summary.mean_scenario)} unit={u} />
          <Kpi label="Mean change" value={`${res.summary.mean_delta > 0 ? '+' : ''}${fmt(res.summary.mean_delta)}`} unit={u} tone={res.summary.mean_delta > 0 ? 'up' : 'down'} sub={res.summary.mean_delta_pct != null ? `${fmt(res.summary.mean_delta_pct)}%` : undefined} />
          <Kpi label="Peak (scenario)" value={fmt(res.summary.peak_scenario)} unit={u} sub={`baseline ${fmt(res.summary.peak_baseline)}`} /></div>
        <Plot ariaLabel="Scenario versus baseline" layout={{ yaxis: { title: { text: u } } }} data={[{ x: res.ts, y: res.baseline, type: 'scatter', name: 'Baseline', line: { color: COLORS.slate } } as any, { x: res.ts, y: res.scenario, type: 'scatter', name: 'Scenario', line: { color: COLORS.brand, width: 2.5 } } as any]} />
        <div className="mt-3 space-y-2"><Notes items={res.ignored} /><Notes tone="slate" items={[res.disclaimer, ...res.warnings]} /></div></Card>}
      {sens && <Card title="Sensitivity analysis" subtitle="Average change in forecast when one driver is shifted and the others are held at baseline">
        <Plot ariaLabel="Sensitivity curves" height={360} layout={{ xaxis: { title: { text: 'shift applied to driver' } }, yaxis: { title: { text: `mean change (${u})` } } }}
          data={sens.drivers.map((d: any, i: number) => ({ x: d.grid, y: d.mean_change, type: 'scatter', mode: 'lines+markers', name: d.label, line: { color: [COLORS.brand, COLORS.rose, COLORS.amber, COLORS.violet][i % 4] } } as any))} />
        <Table head={['Driver', 'Swing across tested range']} rows={sens.drivers.map((d: any) => [d.label, `${fmt(d.swing, 2)} ${u}`])} empty="The model uses none of the tested drivers." />
        <p className="mt-2 text-xs text-slate-500">{sens.disclaimer}</p></Card>}
    </div>
  );
}

export default function MarketIntelligence() {
  const { dataset } = useApp();
  const [tab, setTab] = useState('drivers');
  if (!dataset) return <EmptyState title="No dataset selected" />;
  if (!dataset.columns.includes('price')) return <EmptyState title="Dataset has no price column" />;
  return (
    <>
      <div><h1 className="text-xl font-semibold text-slate-900 dark:text-white">Market intelligence</h1><p className="text-sm text-slate-500">Price structure, renewable effects, regimes and what-if analysis. Associations are descriptive, not causal proof.</p></div>
      <Tabs value={tab} onChange={setTab} tabs={[{ id: 'drivers', label: 'Drivers & structure' }, { id: 'regimes', label: 'Regimes & change-points' }, { id: 'scenarios', label: 'Scenarios & sensitivity' }]} />
      {tab === 'drivers' && <Drivers id={dataset.id} />}{tab === 'regimes' && <Regimes id={dataset.id} />}{tab === 'scenarios' && <Scenarios id={dataset.id} />}
    </>
  );
}
