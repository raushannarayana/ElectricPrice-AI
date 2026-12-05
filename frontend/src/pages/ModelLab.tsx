import { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { api, Job, Model } from '../api';
import { Badge, Card, EmptyState, ErrorState, Field, Kpi, Notes, Progress, Segmented, Skeleton, Table } from '../components/ui';
import { COLORS, Plot } from '../components/Plot';
import { fmt, fmtTs, useAsync } from '../hooks';
import { useApp } from '../store';

const ALGOS = [['random_forest', 'Random Forest'], ['xgboost', 'XGBoost'], ['lightgbm', 'LightGBM'], ['lstm', 'LSTM (PyTorch)']] as const;

function TrainForm({ dsId, onStarted }: { dsId: number; onStarted: () => void }) {
  const { health, prefs } = useApp();
  const [sp] = useSearchParams();
  const [task, setTask] = useState<'price' | 'load' | 'spike'>((sp.get('task') as any) || 'price');
  const [horizons, setHorizons] = useState<number[]>([24]);
  const [algos, setAlgos] = useState<string[]>(['random_forest', 'xgboost', 'lightgbm']);
  const [nIter, setNIter] = useState(4); const [seed, setSeed] = useState(42); const [cov, setCov] = useState('full'); const [lvl, setLvl] = useState(prefs.interval_level);
  const [err, setErr] = useState<string | null>(null); const [busy, setBusy] = useState(false);
  const tog = (arr: string[] | number[], v: any, set: (x: any) => void) => set((arr as any[]).includes(v) ? (arr as any[]).filter((x) => x !== v) : [...arr, v]);
  const submit = async () => { setBusy(true); setErr(null);
    try { await api.post('/training/jobs', { dataset_id: dsId, task, horizons, algorithms: algos, n_iter: nIter, seed, covariate_mode: cov, interval_level: lvl }); onStarted(); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); } };
  return (
    <Card title="Train models" subtitle="Time-series CV (expanding window, purge gap) selects the winner; a chronological hold-out reports honest accuracy.">
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        <div><span className="label">Target</span><Segmented label="Target" value={task} onChange={setTask} options={[{ value: 'price', label: 'Price' }, { value: 'load', label: 'Demand' }, { value: 'spike', label: 'Spike risk' }]} /></div>
        <fieldset><legend className="label">Horizon buckets</legend><div className="flex gap-3">{[24, 48, 168].map((h) => <label key={h} className="flex items-center gap-1.5 text-sm"><input type="checkbox" checked={horizons.includes(h)} onChange={() => tog(horizons, h, setHorizons)} />{h === 168 ? '7 d' : `${h} h`}</label>)}</div></fieldset>
        {task !== 'spike' && <fieldset className="md:col-span-2"><legend className="label">Algorithms</legend><div className="flex flex-wrap gap-x-4 gap-y-1">{ALGOS.map(([k, l]) => { const a = health?.algorithms?.[k]; const dis = a && !a.available;
          return <label key={k} title={dis ? a?.reason ?? '' : ''} className={`flex items-center gap-1.5 text-sm ${dis ? 'opacity-50' : ''}`}><input type="checkbox" disabled={!!dis} checked={algos.includes(k)} onChange={() => tog(algos, k, setAlgos)} />{l}{dis && <Badge tone="amber">not installed</Badge>}</label>; })}</div></fieldset>}
      </div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Field label={`Tuning candidates / algorithm: ${nIter}`} tip="Random-search candidates scored by cross-validation. More = slower, usually better.">{(i) => <input id={i} type="range" min={1} max={12} value={nIter} onChange={(e) => setNIter(Number(e.target.value))} className="w-full accent-cyan-600" />}</Field>
        <Field label="Random seed">{(i) => <input id={i} type="number" className="input" value={seed} min={0} onChange={(e) => setSeed(Number(e.target.value))} />}</Field>
        <Field label="Target-time inputs" tip="'Full' uses weather, demand and generation at the target hour (must be forecasts in production). 'Weather only' / 'none' are more conservative.">{(i) => <select id={i} className="input" value={cov} onChange={(e) => setCov(e.target.value)}><option value="full">Full (weather + load + generation)</option><option value="weather_only">Weather only</option><option value="none">None (history + calendar only)</option></select>}</Field>
        <Field label={`Prediction interval level: ${Math.round(lvl * 100)}%`}>{(i) => <input id={i} type="range" min={0.5} max={0.99} step={0.01} value={lvl} onChange={(e) => setLvl(Number(e.target.value))} className="w-full accent-cyan-600" />}</Field>
      </div>
      {err && <p role="alert" className="mt-3 text-sm text-red-600">{err}</p>}
      <button className="btn-primary mt-4" disabled={busy || !horizons.length || (task !== 'spike' && !algos.length)} onClick={submit}>{busy ? 'Queuing…' : 'Start training'}</button>
    </Card>
  );
}

function Jobs({ dsId, refreshKey, onDone }: { dsId: number; refreshKey: number; onDone: () => void }) {
  const jobs = useAsync((s) => api.get<Job[]>('/training/jobs', { dataset_id: dsId, limit: 8 }, s), [dsId, refreshKey]);
  const active = jobs.data?.some((j) => j.status === 'running' || j.status === 'queued');
  useEffect(() => { if (!active) return; const t = setInterval(jobs.reload, 2500); return () => clearInterval(t); }, [active]); // eslint-disable-line
  const prev = useState({ v: false })[0];
  useEffect(() => { if (prev.v && !active) onDone(); prev.v = !!active; }, [active]); // eslint-disable-line
  if (jobs.loading && !jobs.data) return <Skeleton h="h-24" />;
  if (jobs.error) return <ErrorState message={jobs.error} onRetry={jobs.reload} />;
  return (
    <Card title="Training jobs" subtitle={active ? 'Running - this page updates automatically' : undefined}>
      {!jobs.data?.length ? <p className="text-sm text-slate-500">No jobs yet.</p> : <div className="space-y-3">{jobs.data.map((j) => (
        <details key={j.id} className="rounded-lg border border-slate-200 p-3 dark:border-slate-800" open={j.status === 'running'}>
          <summary className="flex cursor-pointer flex-wrap items-center gap-2 text-sm"><span className="font-medium">#{j.id} {j.task} · {j.horizon}h</span>
            <Badge tone={j.status === 'completed' ? 'green' : j.status === 'failed' ? 'red' : j.status === 'running' ? 'cyan' : 'slate'}>{j.status}</Badge><span className="text-slate-500">{j.message}</span>
            {j.result?.seconds && <span className="ml-auto text-xs text-slate-500">{fmt(j.result.seconds, 0)} s</span>}</summary>
          {(j.status === 'running' || j.status === 'queued') && <div className="mt-2"><Progress value={j.progress} /></div>}
          <pre className="mt-2 max-h-32 overflow-auto rounded bg-slate-100 p-2 text-xs dark:bg-slate-800">{j.log.join('\n') || '(no log yet)'}</pre></details>))}</div>}
    </Card>
  );
}

function Comparison({ dsId, refreshKey }: { dsId: number; refreshKey: number }) {
  const [task, setTask] = useState<'price' | 'load' | 'spike'>('price'); const [horizon, setHorizon] = useState(24); const [run, setRun] = useState<number | undefined>();
  const [msg, setMsg] = useState<string | null>(null);
  const q = useAsync((s) => api.get('/models/compare', { dataset_id: dsId, task, horizon, run }, s), [dsId, task, horizon, run, refreshKey]);
  const best = (q.data?.candidates ?? []).find((c: Model) => c.is_best) ?? q.data?.candidates?.[0];
  const detail = useAsync((s) => api.get(`/models/${best.id}`, undefined, s), [best?.id], !!best && task !== 'spike');
  const drift = useAsync((s) => api.get(`/models/${best.id}/drift`, undefined, s), [best?.id, refreshKey], !!best && task !== 'spike');
  const act = async (id: number) => { await api.post(`/models/${id}/activate`); q.reload(); setMsg('Model activated for serving.'); };
  const retrain = async (id: number) => { try { await api.post(`/models/${id}/retrain`); setMsg('Retraining job queued - see Training jobs above.'); } catch (e) { setMsg((e as Error).message); } };
  const base = q.data?.baselines ?? {};
  const cands: Model[] = q.data?.candidates ?? [];
  const d = detail.data?.diagnostics; const hold = d?.holdout_series; const r = d?.residual;
  return (
    <>
      <Card title="Model comparison" subtitle="Winner = lowest cross-validated MAE (never chosen on the test block). Baselines are naive forecasts evaluated on the same rows."
        actions={<><Segmented label="Task" value={task} onChange={(v) => { setTask(v); setRun(undefined); }} options={[{ value: 'price', label: 'Price' }, { value: 'load', label: 'Demand' }, { value: 'spike', label: 'Spike' }]} />
          <Segmented label="Horizon" value={horizon} onChange={(v) => { setHorizon(v); setRun(undefined); }} options={[{ value: 24, label: '24h' }, { value: 48, label: '48h' }, { value: 168, label: '7d' }]} /></>}>
        {msg && <p role="status" className="mb-2 text-sm text-brand-700 dark:text-brand-400">{msg}</p>}
        {q.loading ? <Skeleton h="h-40" /> : q.error ? <ErrorState message={q.error} onRetry={q.reload} /> : !cands.length ? <EmptyState title="No trained models for this selection" text="Start a training job above." /> : (
          <div className="space-y-3">
            {q.data.runs.length > 1 && <label className="text-sm">Training run: <select className="input inline-block w-auto py-1" value={q.data.run} onChange={(e) => setRun(Number(e.target.value))}>{q.data.runs.map((r: number) => <option key={r} value={r}>v{r}</option>)}</select></label>}
            {q.data.split && <p className="text-xs text-slate-500">Chronological split: {q.data.split.n_train.toLocaleString()} train/validation rows → hold-out of {q.data.split.n_test.toLocaleString()} rows starting {fmtTs(q.data.split.test_start)}. Final model is refit on all data.</p>}
            {task === 'spike' ? (
              <Table head={['Model', 'Active', 'Spike threshold (dev. above 7d mean)', 'PR-AUC', 'Base rate', 'ROC-AUC', 'Precision', 'Recall', 'Brier', 'Test spikes', '']}
                rows={cands.map((m) => { const t = m.metrics.test; return [m.version, m.is_active ? <Badge tone="green">active</Badge> : '', fmt(t.threshold_deviation, 1), fmt(t.pr_auc, 3), fmt(t.base_rate_test, 3), fmt(t.roc_auc, 3), fmt(t.precision, 2), fmt(t.recall, 2), fmt(t.brier, 4), t.n_test_spikes, <button key="a" className="btn-ghost px-2 py-1" onClick={() => retrain(m.id)}>Retrain</button>]; })} />
            ) : (
              <Table head={['Model', 'CV MAE', 'Test MAE', 'RMSE', 'sMAPE %', 'MAPE %', 'R²', 'Skill vs naive (CV / test)', 'Interval coverage', '']}
                rows={[...cands.map((m) => { const t = m.metrics.test; return [<span key="n" className="flex items-center gap-2">{m.algorithm}{m.is_best && <Badge tone="cyan">selected</Badge>}{m.is_active && <Badge tone="green">active</Badge>}</span>,
                  fmt(m.metrics.cv.mae_mean, 2), fmt(t.mae, 2), fmt(t.rmse, 2), fmt(t.smape, 1), t.mape != null ? fmt(t.mape, 1) : <span title={t.mape_note ?? ''}>n/a</span>, fmt(t.r2, 3),
                  <span key="s" className={m.metrics.skill_cv > 0 && m.metrics.skill_test > 0 ? 'text-emerald-600' : 'text-rose-600'}>{fmt(m.metrics.skill_cv * 100, 0)}% / {fmt(m.metrics.skill_test * 100, 0)}%</span>, m.interval.test_coverage != null ? `${fmt(m.interval.test_coverage * 100, 0)}% (nom. ${fmt(m.interval.level * 100, 0)}%)` : '-',
                  <span key="a" className="flex gap-1">{!m.is_active && <button className="btn-ghost px-2 py-1" onClick={() => act(m.id)}>Activate</button>}<button className="btn-ghost px-2 py-1" onClick={() => retrain(m.id)}>Retrain</button></span>]; }),
                  ...Object.entries(base).filter(([, v]: any) => v?.test).map(([k, v]: any) => [<span key={k} className="text-slate-500">baseline: {k.replace(/_/g, ' ')}{q.data.best_baseline === k && ' (best)'}</span>, fmt(v.cv.mae, 2), fmt(v.test.mae, 2), fmt(v.test.rmse, 2), fmt(v.test.smape, 1), v.test.mape != null ? fmt(v.test.mape, 1) : 'n/a', fmt(v.test.r2, 3), '-', '-', ''])]} />
            )}
            {Object.keys(q.data.skipped ?? {}).length > 0 && <Notes tone="slate" items={Object.entries(q.data.skipped).map(([k, v]) => `${k} skipped: ${v}`)} />}
            {task !== 'spike' && cands.some((m) => !(m.metrics.skill_cv > 0 && m.metrics.skill_test > 0)) && <Notes items={['Some models do not beat the best naive baseline in both validation and hold-out (red skill). Do not rely on them; try more history or more tuning candidates.']} />}
            <details className="text-xs text-slate-500"><summary className="cursor-pointer">Reproducibility</summary>{best && <p className="mt-1">Seed {best.seed} · data hash {best.data_hash.slice(0, 16)}… · params {JSON.stringify(best.params)} · trained until {fmtTs(best.trained_until)} · {best.train_rows.toLocaleString()} rows</p>}</details>
          </div>)}
      </Card>
      {best && task !== 'spike' && (<>
        <Card title="Hold-out diagnostics" subtitle={`Selected model ${best.version} (last ${hold?.ts?.length ?? '…'} hold-out hours shown)`}>
          {detail.loading ? <Skeleton /> : detail.error ? <ErrorState message={detail.error} /> : hold && (<div className="space-y-4">
            <Plot ariaLabel="Hold-out actual versus predicted" height={320} data={[
              { x: [...hold.ts, ...[...hold.ts].reverse()], y: [...hold.hi, ...[...hold.lo].reverse()], fill: 'toself', fillcolor: 'rgba(6,182,212,0.15)', line: { width: 0 }, type: 'scatter', name: 'Interval', hoverinfo: 'skip' } as any,
              { x: hold.ts, y: hold.actual, type: 'scatter', mode: 'lines', name: 'Actual', line: { color: COLORS.slate, width: 1.2 } } as any, { x: hold.ts, y: hold.pred, type: 'scatter', mode: 'lines', name: 'Predicted', line: { color: COLORS.brand, width: 1.4 } } as any]} />
            <div className="grid gap-4 lg:grid-cols-3">
              <div><div className="label">Residual distribution</div><Plot ariaLabel="Residual histogram" height={230} data={[{ type: 'bar', x: r.hist_edges.slice(0, -1), y: r.hist_counts, marker: { color: COLORS.brand } } as any]} layout={{ margin: { l: 40, r: 8, t: 8, b: 30 } }} />
                <p className="text-xs text-slate-500">mean {fmt(r.mean, 2)} · σ {fmt(r.std, 2)} · skew {fmt(r.skew, 2)} · kurtosis {fmt(r.kurtosis, 1)} · Durbin-Watson {fmt(r.durbin_watson, 2)}</p></div>
              <div><div className="label">Residual autocorrelation (lags 1-48 h)</div><Plot ariaLabel="Residual autocorrelation" height={230} data={[{ type: 'bar', x: r.acf_1_48.map((_: number, i: number) => i + 1), y: r.acf_1_48, marker: { color: COLORS.violet } } as any]} layout={{ margin: { l: 40, r: 8, t: 8, b: 30 }, yaxis: { range: [-1, 1] } }} />
                <p className="text-xs text-slate-500">Strong autocorrelation means information remains unexploited.</p></div>
              <div><div className="label">MAE by hour of day</div><Plot ariaLabel="MAE by hour" height={230} data={[{ type: 'bar', x: Object.keys(d.mae_by_hour), y: Object.values(d.mae_by_hour), marker: { color: COLORS.amber } } as any]} layout={{ margin: { l: 40, r: 8, t: 8, b: 30 } }} /></div></div></div>)}
        </Card>
        <Card title="Model drift monitoring" subtitle="Input stability (PSI) and out-of-sample error vs hold-out error">
          {drift.loading ? <Skeleton h="h-32" /> : drift.error ? <ErrorState message={drift.error} onRetry={drift.reload} /> : drift.data && (<div className="space-y-3">
            <div className={`rounded-lg p-3 text-sm ${drift.data.retrain_recommended ? 'bg-amber-50 text-amber-900 dark:bg-amber-950/30 dark:text-amber-200' : 'bg-emerald-50 text-emerald-900 dark:bg-emerald-950/30 dark:text-emerald-200'}`}>{drift.data.recommendation}</div>
            {drift.data.error_drift.available && <div className="grid gap-3 sm:grid-cols-3"><Kpi label="Hold-out MAE (reference)" value={fmt(drift.data.error_drift.reference_test_mae, 2)} /><Kpi label={drift.data.error_drift.out_of_sample ? 'Out-of-sample MAE' : 'Recent MAE (in-sample)'} value={fmt(drift.data.error_drift.current_mae, 2)} sub={drift.data.error_drift.ratio ? `${fmt(drift.data.error_drift.ratio, 2)}× reference` : undefined} /><Kpi label="Hours evaluated" value={drift.data.error_drift.n_hours} /></div>}
            {drift.data.error_drift.note && <Notes tone="slate" items={[drift.data.error_drift.note]} />}
            {drift.data.error_drift.weekly?.length > 0 && <Plot ariaLabel="Weekly MAE" height={220} data={[{ type: 'bar', x: drift.data.error_drift.weekly.map((w: any) => w.week_end.slice(0, 10)), y: drift.data.error_drift.weekly.map((w: any) => w.mae), marker: { color: drift.data.error_drift.weekly.map((w: any) => (w.out_of_sample ? COLORS.rose : COLORS.slate)) } } as any]} layout={{ yaxis: { title: { text: 'weekly MAE' } } }} />}
            <Table head={['Input', 'PSI', 'Status', 'Reference mean', 'Recent mean', 'Seasonal input']} rows={drift.data.feature_drift.map((f: any) => [f.feature, fmt(f.psi, 3), <Badge key="s" tone={f.status === 'significant' ? 'red' : f.status === 'moderate' ? 'amber' : 'green'}>{f.status}</Badge>, fmt(f.ref_mean, 1), fmt(f.recent_mean, 1), f.seasonal_input ? 'yes' : 'no'])} />
            <p className="text-xs text-slate-500">{drift.data.drift_note}</p></div>)}
        </Card></>)}
    </>
  );
}

export default function ModelLab() {
  const { dataset } = useApp();
  const [key, setKey] = useState(0);
  if (!dataset) return <EmptyState title="No dataset selected" text="Create or upload a dataset in Data Management first." />;
  return (<>
    <div><h1 className="text-xl font-semibold text-slate-900 dark:text-white">Model Lab</h1><p className="text-sm text-slate-500">Baselines, Random Forest, XGBoost, LightGBM and (optionally) LSTM under identical chronological validation.</p></div>
    <TrainForm dsId={dataset.id} onStarted={() => setKey((k) => k + 1)} />
    <Jobs dsId={dataset.id} refreshKey={key} onDone={() => setKey((k) => k + 1)} />
    <Comparison dsId={dataset.id} refreshKey={key} />
  </>);
}
