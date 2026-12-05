import { useEffect, useState } from 'react';
import { getApiKey, Prefs, setApiKey } from '../api';
import { Badge, Card, Field, Table } from '../components/ui';
import { useApp } from '../store';

export default function SettingsPage() {
  const { prefs, savePrefs, markets, health } = useApp();
  const [p, setP] = useState<Prefs>(prefs); const [key, setKey] = useState(getApiKey()); const [msg, setMsg] = useState<string | null>(null);
  useEffect(() => setP(prefs), [prefs]);
  const save = async () => { try { await savePrefs(p); setApiKey(key.trim()); setMsg('Settings saved.'); } catch (e) { setMsg((e as Error).message); } };
  return (<>
    <div><h1 className="text-xl font-semibold text-slate-900 dark:text-white">Settings</h1><p className="text-sm text-slate-500">Preferences are stored in the database. The API key is kept only in this browser.</p></div>
    <Card title="Preferences"><div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      <Field label="Theme">{(i) => <select id={i} className="input" value={p.theme} onChange={(e) => setP({ ...p, theme: e.target.value as Prefs['theme'] })}><option value="system">System</option><option value="light">Light</option><option value="dark">Dark</option></select>}</Field>
      <Field label="Default market">{(i) => <select id={i} className="input" value={p.default_market} onChange={(e) => setP({ ...p, default_market: e.target.value })}>{markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select>}</Field>
      <Field label="Default forecast horizon">{(i) => <select id={i} className="input" value={p.default_horizon} onChange={(e) => setP({ ...p, default_horizon: Number(e.target.value) as Prefs['default_horizon'] })}><option value={24}>24 hours</option><option value={48}>48 hours</option><option value={168}>7 days</option></select>}</Field>
      <Field label={`Anomaly outlier share: ${(p.anomaly_contamination * 100).toFixed(1)}%`}>{(i) => <input id={i} type="range" min={0.001} max={0.1} step={0.001} className="w-full accent-cyan-600" value={p.anomaly_contamination} onChange={(e) => setP({ ...p, anomaly_contamination: Number(e.target.value) })} />}</Field>
      <Field label={`Anomaly z threshold: ${p.anomaly_z_threshold}`}>{(i) => <input id={i} type="range" min={2} max={10} step={0.5} className="w-full accent-cyan-600" value={p.anomaly_z_threshold} onChange={(e) => setP({ ...p, anomaly_z_threshold: Number(e.target.value) })} />}</Field>
      <Field label={`Default interval level (new training runs): ${Math.round(p.interval_level * 100)}%`}>{(i) => <input id={i} type="range" min={0.5} max={0.99} step={0.01} className="w-full accent-cyan-600" value={p.interval_level} onChange={(e) => setP({ ...p, interval_level: Number(e.target.value) })} />}</Field>
      <Field label="API key (if the server requires one)" tip="Sent as X-API-Key. Stored in this browser's localStorage only.">{(i) => <input id={i} type="password" autoComplete="off" className="input" value={key} onChange={(e) => setKey(e.target.value)} />}</Field>
    </div>
      <div className="mt-4 flex items-center gap-3"><button className="btn-primary" onClick={save}>Save settings</button>{msg && <span role="status" className="text-sm text-brand-700 dark:text-brand-400">{msg}</span>}</div></Card>
    <Card title="System status">{health ? <Table head={['Item', 'Status']} rows={[['API', <Badge key="a" tone="green">{health.status}</Badge>], ['Database', health.database], ['API key required', health.api_key_required ? 'yes' : 'no'],
      ['ENTSO-E token', health.entsoe_configured ? <Badge key="e" tone="green">configured</Badge> : <Badge key="e" tone="amber">not configured</Badge>],
      ...Object.entries(health.algorithms).map(([k, v]) => [`Algorithm: ${k}`, v.available ? <Badge key={k} tone="green">available</Badge> : <Badge key={k} tone="amber">{v.reason}</Badge>]),
      ['Library versions', Object.entries(health.versions).map(([k, v]) => `${k} ${v}`).join(' · ')]]} /> : <p className="text-sm text-slate-500">Health information unavailable.</p>}</Card>
  </>);
}
