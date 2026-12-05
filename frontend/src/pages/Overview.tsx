import { Link } from 'react-router-dom';
import { api, Forecast } from '../api';
import { Badge, Card, EmptyState, ErrorState, Kpi, Skeleton, Table, confidenceTone } from '../components/ui';
import { COLORS, Plot } from '../components/Plot';
import { fmt, fmtTs, useAsync } from '../hooks';
import { useApp } from '../store';

/** Cap the y-axis near the 99th percentile so a single spike does not flatten the chart (spikes stay reachable via zoom). */
function capRange(v: (number | null)[] | undefined, f: Forecast | null | undefined): [number, number] | undefined {
  const xs = (v ?? []).filter((x): x is number => x !== null).sort((a, b) => a - b);
  if (xs.length < 50) return undefined;
  const hi = Math.max(xs[Math.floor(xs.length * 0.99)], ...(f?.points.map((p) => p.hi) ?? [0]));
  const lo = Math.min(xs[0], ...(f?.points.map((p) => p.lo) ?? [0]));
  const pad = (hi - lo) * 0.1;
  return [lo - pad, hi + pad];
}

export default function Overview() {
  const { dataset, datasetsLoading, datasetsError, reloadDatasets } = useApp();
  const id = dataset?.id;
  const ov = useAsync((s) => api.get(`/overview`, { dataset_id: id }, s), [id], !!id);
  const hist = useAsync((s) => api.get(`/datasets/${id}/series`, { columns: 'price', start: new Date(new Date(dataset!.end_ts + 'Z').getTime() - 14 * 864e5).toISOString(), resample: 'raw' }, s), [id], !!id && !!dataset?.columns.includes('price'));
  const fc = useAsync((s) => api.get<Forecast>('/forecasts', { dataset_id: id, task: 'price', horizon: 24 }, s), [id], !!id && !!dataset?.columns.includes('price'));

  if (datasetsLoading) return <Skeleton h="h-96" />;
  if (datasetsError) return <ErrorState message={datasetsError} onRetry={reloadDatasets} />;
  if (!dataset) return <EmptyState title="Welcome to ElectricPrice AI" text="No dataset yet. Upload your own market data (CSV/Excel), fetch from ENTSO-E, or create a clearly-labelled synthetic demo dataset to explore the platform."
    action={<Link className="btn-primary" to="/data">Go to Data Management</Link>} />;
  const o = ov.data; const k = o?.kpis ?? {}; const unit = o?.unit ?? '';
  const f = fc.data;
  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div><h1 className="text-xl font-semibold text-slate-900 dark:text-white">Market overview</h1>
          <p className="text-sm text-slate-500">{o?.dataset.market ?? dataset.market_id} · data to {fmtTs(dataset.end_ts)}</p></div>
        {dataset.is_demo && <Badge tone="amber">Synthetic demo dataset</Badge>}
      </div>
      {ov.error && <ErrorState message={ov.error} onRetry={ov.reload} />}
      {ov.loading && !o ? <Skeleton h="h-28" /> : o && (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Kpi label="Latest price" value={fmt(k.latest_price)} unit={unit} sub={fmtTs(k.latest_ts)} tip="Last observed hourly price in the dataset - not necessarily 'now'." />
          <Kpi label="24h average" value={fmt(k.avg_24h)} unit={unit} tone={k.change_24h_pct > 0 ? 'up' : 'down'} sub={k.change_24h_pct != null ? `${k.change_24h_pct > 0 ? '+' : ''}${fmt(k.change_24h_pct)}% vs previous 24h` : undefined} />
          <Kpi label="7d average" value={fmt(k.avg_7d)} unit={unit} sub={`range ${fmt(k.min_7d, 0)} - ${fmt(k.max_7d, 0)}`} />
          <Kpi label="Volatility (7d σ)" value={fmt(k.volatility_7d)} unit={unit} sub={`30d σ ${fmt(k.volatility_30d)}`} />
          <Kpi label="Next-24h forecast" value={o.forecast?.mean != null ? fmt(o.forecast.mean) : 'n/a'} unit={o.forecast?.mean != null ? unit : ''}
            sub={o.forecast?.peak != null ? <>peak {fmt(o.forecast.peak)} at {o.forecast.peak_ts.slice(11, 16)} · <Badge tone={confidenceTone(o.forecast.confidence)}>{o.forecast.confidence} confidence</Badge></> : <Link className="underline" to="/model-lab">Train a price model</Link>} />
          <Kpi label="Next-24h demand" value={o.load_forecast?.peak != null ? fmt(o.load_forecast.peak, 0) : 'n/a'} unit={o.load_forecast?.peak != null ? 'MW peak' : ''}
            sub={o.load_forecast?.peak != null ? `mean ${fmt(o.load_forecast.mean, 0)} MW` : 'no demand model'} />
          <Kpi label="Spike risk (24h)" value={o.spike?.max_prob != null ? `${fmt(o.spike.max_prob * 100, 1)}%` : 'n/a'} tone={o.spike?.n_flagged ? 'warn' : 'default'}
            sub={o.spike?.max_prob != null ? `${o.spike.n_flagged} hour(s) above alert cut-off · base rate ${fmt(o.spike.base_rate * 100, 1)}%` : 'no spike model'} tip="Maximum modelled probability that a price spike (far above its trailing 7-day mean) occurs in any hour of the next 24h." />
          <Kpi label="Anomalies (30d)" value={k.anomalies_30d_available ? k.anomalies_30d : 'n/a'} sub={k.anomalies_30d_available ? 'from last detection run' : <Link className="underline" to="/anomalies">Run detection</Link>} />
        </div>
      )}
      <Card title="Price: last 14 days and next 24 hours" subtitle={f ? `Model ${f.model.version} · ${Math.round(f.interval_level * 100)}% prediction interval` : undefined}>
        {hist.loading || fc.loading ? <Skeleton /> : hist.error ? <ErrorState message={hist.error} onRetry={hist.reload} /> : (
          <Plot ariaLabel="Price history and 24 hour forecast" layout={{ yaxis: { title: { text: unit }, range: capRange(hist.data?.columns.price, f) } }} data={[
            { x: hist.data?.ts, y: hist.data?.columns.price, type: 'scatter', mode: 'lines', name: 'Observed', line: { color: COLORS.slate, width: 1.5 } },
            ...(f ? [
              { x: [...f.points.map((p) => p.ts), ...f.points.map((p) => p.ts).reverse()], y: [...f.points.map((p) => p.hi), ...f.points.map((p) => p.lo).reverse()], type: 'scatter', fill: 'toself', fillcolor: 'rgba(6,182,212,0.18)', line: { width: 0 }, name: 'Interval', hoverinfo: 'skip' } as any,
              { x: f.points.map((p) => p.ts), y: f.points.map((p) => p.yhat), type: 'scatter', mode: 'lines', name: 'Forecast', line: { color: COLORS.brand, width: 2.5 } } as any] : []),
          ]} />
        )}
        {fc.error && <p className="mt-2 text-sm text-slate-500">Forecast unavailable: {fc.error}</p>}
      </Card>
      <Card title="Active models">
        <Table head={['Task', 'Horizon', 'Algorithm', 'Version', 'Trained until']} empty="No active models - train one in Model Lab."
          rows={(o?.models ?? []).map((m: any) => [m.task, `${m.horizon}h`, m.algorithm, m.version, fmtTs(m.trained_until)])} />
      </Card>
    </>
  );
}
