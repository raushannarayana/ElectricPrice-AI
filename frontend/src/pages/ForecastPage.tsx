import { Download, FileText } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { api, download, Forecast, Model } from '../api';
import { Badge, Card, EmptyState, ErrorState, Notes, NoModel, Segmented, Skeleton, Spinner, Table, confidenceTone } from '../components/ui';
import { COLORS, Plot } from '../components/Plot';
import { fmt, fmtTs, useAsync } from '../hooks';
import { useApp } from '../store';

export default function ForecastPage({ task }: { task: 'price' | 'load' }) {
  const { dataset, prefs } = useApp();
  const id = dataset?.id;
  const name = task === 'price' ? 'Price' : 'Demand';
  const [horizon, setHorizon] = useState<number>(prefs.default_horizon);
  const [mode, setMode] = useState<'live' | 'backtest'>('live');
  const [origin, setOrigin] = useState('');
  const [report, setReport] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const has = !!dataset?.columns.includes(task === 'price' ? 'price' : 'load');

  const models = useAsync((s) => api.get<Model[]>('/models', { dataset_id: id, task, active_only: true }, s), [id, task], !!id);
  const bucket = (h: number) => (models.data ?? []).some((m) => m.horizon >= h);
  const opts = [24, 48, 168].map((h) => ({ value: h, label: h === 168 ? '7 days' : `${h} h`, disabled: !!models.data && !bucket(h), title: !bucket(h) ? `Train a ${h}h ${task} model in Model Lab to enable this horizon` : undefined }));
  useEffect(() => { if (models.data && !bucket(horizon)) { const first = [24, 48, 168].find(bucket); if (first) setHorizon(first); } /* eslint-disable-next-line */ }, [models.data]);

  const fc = useAsync((s) => api.get<Forecast>('/forecasts', { dataset_id: id, task, horizon, origin: mode === 'backtest' && origin ? origin : undefined }, s), [id, task, horizon, mode, origin], !!id && has && !!models.data?.length && (mode === 'live' || !!origin));
  const spike = useAsync((s) => api.get('/forecasts/spike-risk', { dataset_id: id, horizon }, s), [id, horizon, task], !!id && task === 'price' && mode === 'live' && !!fc.data);
  const f = fc.data;
  const unit = f?.unit ?? '';
  const lastTs = dataset?.end_ts ? dataset.end_ts.slice(0, 16) : '';

  const traces = useMemo(() => {
    if (!f) return [];
    const h = f.history.slice(-24 * 5);
    return [
      { x: h.map((p) => p.ts), y: h.map((p) => p.value), type: 'scatter', mode: 'lines', name: 'History', line: { color: COLORS.slate, width: 1.5 } },
      { x: [...f.points.map((p) => p.ts), ...f.points.map((p) => p.ts).reverse()], y: [...f.points.map((p) => p.hi), ...f.points.map((p) => p.lo).reverse()], type: 'scatter', fill: 'toself', fillcolor: 'rgba(6,182,212,0.18)', line: { width: 0 }, name: `${Math.round((f.interval_level ?? 0.9) * 100)}% interval`, hoverinfo: 'skip' },
      { x: f.points.map((p) => p.ts), y: f.points.map((p) => p.yhat), type: 'scatter', mode: 'lines', name: 'Forecast', line: { color: COLORS.brand, width: 2.5 } },
      ...(f.backtest ? [{ x: f.points.map((p) => p.ts), y: f.points.map((p) => p.actual), type: 'scatter', mode: 'lines', name: 'Actual', line: { color: COLORS.amber, width: 1.8, dash: 'dot' } }] : []),
    ] as any[];
  }, [f]);

  const csv = () => {
    if (!f) return;
    const rows = ['timestamp_utc,forecast,lower,upper' + (f.backtest ? ',actual' : ''), ...f.points.map((p) => [p.ts, p.yhat, p.lo, p.hi, ...(f.backtest ? [p.actual ?? ''] : [])].join(','))];
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([rows.join('\n')], { type: 'text/csv' })); a.download = `${task}_forecast_${horizon}h${dataset?.is_demo ? '_DEMO' : ''}.csv`; a.click();
  };
  const makeReport = async () => {
    setBusy(true); setReport(null);
    try { const r = await api.post('/reports', { dataset_id: id, task, horizon }); setReport(`Report #${r.id} created - download it from Reports.`); } catch (e) { setReport((e as Error).message); } finally { setBusy(false); }
  };

  if (!dataset) return <EmptyState title="No dataset selected" text="Create or upload a dataset first." />;
  if (!has) return <EmptyState title={`This dataset has no ${task === 'price' ? 'price' : 'load'} column`} text="Choose another dataset or upload data containing it." />;
  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div><h1 className="text-xl font-semibold text-slate-900 dark:text-white">{name} forecast</h1>
          <p className="text-sm text-slate-500">Direct multi-horizon model with empirical prediction intervals. Horizons are enabled only where a validated model exists.</p></div>
        <div className="flex flex-wrap items-center gap-2">
          <Segmented label="Forecast horizon" value={horizon} options={opts} onChange={setHorizon} />
          <Segmented label="Mode" value={mode} options={[{ value: 'live', label: 'Latest' }, { value: 'backtest', label: 'Backtest' }]} onChange={setMode} />
        </div>
      </div>
      {mode === 'backtest' && (
        <Card><div className="flex flex-wrap items-end gap-3">
          <div><label className="label" htmlFor="origin">Forecast origin (UTC)</label><input id="origin" className="input" type="datetime-local" max={lastTs} value={origin} onChange={(e) => setOrigin(e.target.value)} /></div>
          <p className="max-w-xl text-xs text-slate-500">Backtest replays a forecast issued at a past time and overlays what actually happened. The production model is refit on all data, so windows inside its training period look better than genuine out-of-sample accuracy - see hold-out metrics in Model Lab.</p>
        </div></Card>
      )}
      {models.loading ? <Skeleton /> : models.error ? <ErrorState message={models.error} onRetry={models.reload} /> : !models.data?.length ? (
        <NoModel task={task} message={`No active ${name.toLowerCase()} model for this dataset. Train one in Model Lab to see forecasts.`} />
      ) : mode === 'backtest' && !origin ? <EmptyState title="Pick a forecast origin" text="Choose a past date and time to backtest the model." />
        : fc.loading ? <Spinner label="Computing forecast" /> : fc.error ? <ErrorState message={fc.error} onRetry={fc.reload} /> : f && (
          <>
            <div className="grid gap-4 xl:grid-cols-3">
              <Card className="xl:col-span-2" title={`${horizon === 168 ? '7-day' : horizon + '-hour'} ${name.toLowerCase()} forecast`} subtitle={`Origin ${fmtTs(f.origin)}${f.backtest ? ' (backtest)' : ''}`}
                actions={<><button className="btn-ghost" onClick={csv}><Download size={15} />CSV</button><button className="btn-ghost" onClick={makeReport} disabled={busy || mode !== 'live'}><FileText size={15} />{busy ? 'Building…' : 'Report'}</button></>}>
                <Plot ariaLabel={`${name} forecast chart`} height={380} layout={{ yaxis: { title: { text: unit } } }} data={traces} />
                {report && <p role="status" className="mt-2 text-sm text-brand-700 dark:text-brand-400">{report}</p>}
              </Card>
              <div className="space-y-4">
                <Card title="Confidence indicator" subtitle="Rule-based from validation results - not a guarantee">
                  <Badge tone={confidenceTone(f.confidence.level)}>{f.confidence.level.toUpperCase()}</Badge>
                  <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-600 dark:text-slate-300">{f.confidence.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
                </Card>
                <Card title="Model">
                  <dl className="grid grid-cols-2 gap-y-1 text-sm">
                    <dt className="text-slate-500">Version</dt><dd className="text-right">{f.model.version}</dd>
                    <dt className="text-slate-500">Algorithm</dt><dd className="text-right">{f.model.algorithm}</dd>
                    <dt className="text-slate-500">Hold-out MAE</dt><dd className="text-right">{fmt(f.model.test_mae, 2)} {unit}</dd>
                    <dt className="text-slate-500">Skill vs naive (test)</dt><dd className="text-right">{f.model.skill_test != null ? `${fmt(f.model.skill_test * 100, 0)}%` : '-'}</dd>
                    <dt className="text-slate-500">Trained until</dt><dd className="text-right">{fmtTs(f.model.trained_until)}</dd>
                  </dl>
                </Card>
                <Notes items={f.warnings} />
              </div>
            </div>
            {task === 'price' && mode === 'live' && (
              <Card title="Price-spike risk" subtitle={spike.data?.definition}>
                {spike.loading ? <Spinner /> : spike.error ? <p className="text-sm text-slate-500">Spike model unavailable: {spike.error}</p> : spike.data && (
                  <>
                    <Plot ariaLabel="Spike probability by hour" height={220} layout={{ yaxis: { title: { text: 'probability' }, tickformat: '.0%', rangemode: 'tozero' }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: spike.data.cutoff_prob, y1: spike.data.cutoff_prob, line: { color: COLORS.rose, dash: 'dash', width: 1 } }] }}
                      data={[{ x: spike.data.points.map((p: any) => p.ts), y: spike.data.points.map((p: any) => p.prob), type: 'bar', marker: { color: spike.data.points.map((p: any) => (p.flag ? COLORS.rose : COLORS.brand)) }, name: 'P(spike)' } as any]} />
                    <p className="text-xs text-slate-500">Dashed line = alert cut-off ({fmt(spike.data.cutoff_prob * 100, 0)}%) chosen on validation data. Hold-out PR-AUC {fmt(spike.data.pr_auc, 3)} vs base rate {fmt(spike.data.base_rate_test, 3)}. {spike.data.reliability_note}</p>
                  </>
                )}
              </Card>
            )}
            <div className="grid gap-4 lg:grid-cols-2">
              <Card title="Forecast values"><div className="max-h-80 overflow-y-auto">
                <Table head={['Time (UTC)', `Forecast (${unit})`, 'Lower', 'Upper', ...(f.backtest ? ['Actual'] : [])]}
                  rows={f.points.map((p) => [p.ts.replace('T', ' ').slice(0, 16), fmt(p.yhat, 2), fmt(p.lo, 2), fmt(p.hi, 2), ...(f.backtest ? [fmt(p.actual, 2)] : [])])} />
              </div></Card>
              <Card title="Where do target-time inputs come from?" subtitle="Weather, demand and generation inputs for future hours">
                <Table head={['Input', 'Source']} rows={Object.entries(f.covariate_sources).map(([k, v]) => [k, v.startsWith('climatology') ? <Badge tone="amber">seasonal average</Badge> : v.startsWith('demand_model') ? <Badge tone="cyan">{v}</Badge> : <Badge tone="green">{v.replace(/_/g, ' ')}</Badge>])} empty="Model uses no external inputs" />
              </Card>
            </div>
          </>
        )}
    </>
  );
}
