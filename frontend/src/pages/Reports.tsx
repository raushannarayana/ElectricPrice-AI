import { FileText } from 'lucide-react';
import { useState } from 'react';
import { api, download } from '../api';
import { Badge, Card, EmptyState, ErrorState, Field, Skeleton, Spinner, Table } from '../components/ui';
import { fmtTs, useAsync } from '../hooks';
import { useApp } from '../store';

export default function Reports() {
  const { dataset, prefs } = useApp();
  const id = dataset?.id;
  const list = useAsync((s) => api.get<any[]>('/reports', { dataset_id: id }, s), [id], !!id);
  const [task, setTask] = useState('price'); const [horizon, setHorizon] = useState(prefs.default_horizon); const [anom, setAnom] = useState(true); const [shap, setShap] = useState(true); const [title, setTitle] = useState('');
  const [busy, setBusy] = useState(false); const [err, setErr] = useState<string | null>(null);
  if (!dataset) return <EmptyState title="No dataset selected" />;
  const make = async () => { setBusy(true); setErr(null); try { await api.post('/reports', { dataset_id: id, task, horizon, include_anomalies: anom, include_shap: shap, title: title || undefined }); list.reload(); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); } };
  return (<>
    <div><h1 className="text-xl font-semibold text-slate-900 dark:text-white">Reports</h1><p className="text-sm text-slate-500">PDF (forecast, model version, metrics, charts, anomalies, SHAP) and CSV (forecast with metadata).</p></div>
    <Card title="Generate report">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Field label="Target">{(i) => <select id={i} className="input" value={task} onChange={(e) => setTask(e.target.value)}><option value="price">Price</option><option value="load">Demand</option></select>}</Field>
        <Field label="Horizon">{(i) => <select id={i} className="input" value={horizon} onChange={(e) => setHorizon(Number(e.target.value) as any)}><option value={24}>24 hours</option><option value={48}>48 hours</option><option value={168}>7 days</option></select>}</Field>
        <Field label="Title (optional)">{(i) => <input id={i} className="input" maxLength={200} value={title} onChange={(e) => setTitle(e.target.value)} />}</Field>
        <div className="flex flex-col justify-end gap-1 text-sm"><label className="flex items-center gap-2"><input type="checkbox" checked={anom} onChange={(e) => setAnom(e.target.checked)} />Include anomaly summary</label><label className="flex items-center gap-2"><input type="checkbox" checked={shap} onChange={(e) => setShap(e.target.checked)} />Include SHAP explanations</label></div>
      </div>
      {err && <p role="alert" className="mt-3 text-sm text-red-600">{err}</p>}
      <button className="btn-primary mt-4" disabled={busy} onClick={make}><FileText size={16} />{busy ? 'Generating…' : 'Generate PDF + CSV'}</button>
      {busy && <Spinner label="Building report (charts, SHAP)" />}
    </Card>
    <Card title="Generated reports">
      {list.loading ? <Skeleton h="h-24" /> : list.error ? <ErrorState message={list.error} onRetry={list.reload} /> : (
        <Table head={['#', 'Title', 'Task', 'Horizon', 'Model', 'Confidence', 'Created', 'Download']} empty="No reports yet." rows={(list.data ?? []).map((r) => [r.id, <span key="t">{r.title} {r.summary.is_demo && <Badge tone="amber">DEMO</Badge>}</span>, r.task, `${r.horizon}h`, r.summary.model, r.summary.confidence, fmtTs(r.created_at),
          <span key="d" className="flex gap-1"><button className="btn-ghost px-2 py-1" onClick={() => download(`/reports/${r.id}/pdf`, `report_${r.id}.pdf`)}>PDF</button><button className="btn-ghost px-2 py-1" onClick={() => download(`/reports/${r.id}/csv`, `report_${r.id}.csv`)}>CSV</button></span>])} />)}
    </Card>
  </>);
}
