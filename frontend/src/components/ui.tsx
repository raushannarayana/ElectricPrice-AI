import { AlertTriangle, Database, Info, Loader2 } from 'lucide-react';
import { ReactNode, useId } from 'react';
import { Link } from 'react-router-dom';

export const Card = ({ title, subtitle, actions, children, className = '' }: { title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) => (
  <section className={`card p-4 sm:p-5 ${className}`}>
    {(title || actions) && (
      <header className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          {title && <h2 className="text-sm font-semibold tracking-tight text-slate-900 dark:text-white">{title}</h2>}
          {subtitle && <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </header>
    )}
    {children}
  </section>
);

export const Tip = ({ text }: { text: string }) => (
  <span className="group relative inline-flex align-middle">
    <button type="button" aria-label={text} className="rounded text-slate-400 hover:text-brand-500"><Info size={13} /></button>
    <span role="tooltip" className="pointer-events-none absolute left-1/2 top-full z-30 mt-1 hidden w-56 -translate-x-1/2 rounded-lg bg-slate-900 p-2 text-xs font-normal normal-case tracking-normal text-slate-100 shadow-lg group-focus-within:block group-hover:block">{text}</span>
  </span>
);

export const Kpi = ({ label, value, unit, sub, tone = 'default', tip }: { label: string; value: ReactNode; unit?: string; sub?: ReactNode; tone?: 'default' | 'up' | 'down' | 'warn'; tip?: string }) => (
  <div className="card p-4">
    <div className="flex items-center gap-1 text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">{label}{tip && <Tip text={tip} />}</div>
    <div className="mt-1.5 flex items-baseline gap-1.5">
      <span className="text-2xl font-semibold tabular-nums text-slate-900 dark:text-white">{value}</span>
      {unit && <span className="text-xs text-slate-500">{unit}</span>}
    </div>
    {sub && <div className={`mt-1 text-xs ${tone === 'up' ? 'text-rose-600 dark:text-rose-400' : tone === 'down' ? 'text-emerald-600 dark:text-emerald-400' : tone === 'warn' ? 'text-amber-600 dark:text-amber-400' : 'text-slate-500 dark:text-slate-400'}`}>{sub}</div>}
  </div>
);

export const Spinner = ({ label = 'Loading' }: { label?: string }) => (
  <div role="status" aria-live="polite" className="flex items-center justify-center gap-2 py-10 text-sm text-slate-500"><Loader2 className="animate-spin" size={18} />{label}…</div>
);

export const Skeleton = ({ h = 'h-64' }: { h?: string }) => <div role="status" aria-label="Loading" className={`${h} animate-pulse rounded-xl bg-slate-200/70 dark:bg-slate-800`} />;

export const ErrorState = ({ message, onRetry }: { message: string; onRetry?: () => void }) => (
  <div role="alert" className="flex flex-col items-center gap-2 rounded-xl border border-red-200 bg-red-50 p-6 text-center text-sm text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300">
    <AlertTriangle size={20} /><p className="max-w-xl">{message}</p>
    {onRetry && <button className="btn-ghost" onClick={onRetry}>Try again</button>}
  </div>
);

export const EmptyState = ({ title, text, action, icon }: { title: string; text?: ReactNode; action?: ReactNode; icon?: ReactNode }) => (
  <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed border-slate-300 p-8 text-center dark:border-slate-700">
    <div className="text-slate-400">{icon ?? <Database size={28} />}</div>
    <h3 className="text-sm font-semibold text-slate-900 dark:text-white">{title}</h3>
    {text && <p className="max-w-md text-sm text-slate-500 dark:text-slate-400">{text}</p>}
    {action}
  </div>
);

export const NoModel = ({ message, task }: { message: string; task?: string }) => (
  <EmptyState title="No trained model yet" icon={<AlertTriangle size={28} />} text={message}
    action={<Link className="btn-primary" to={`/model-lab${task ? `?task=${task}` : ''}`}>Open Model Lab</Link>} />
);

export const Badge = ({ children, tone = 'slate' }: { children: ReactNode; tone?: 'slate' | 'green' | 'amber' | 'red' | 'cyan' }) => {
  const c = { slate: 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300', green: 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300',
    amber: 'bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300', red: 'bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300', cyan: 'bg-cyan-100 text-cyan-800 dark:bg-cyan-950 dark:text-cyan-300' }[tone];
  return <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ${c}`}>{children}</span>;
};

export const Segmented = <T extends string | number>({ value, options, onChange, label }: { value: T; options: { value: T; label: string; disabled?: boolean; title?: string }[]; onChange: (v: T) => void; label: string }) => (
  <div role="group" aria-label={label} className="inline-flex rounded-lg border border-slate-300 p-0.5 dark:border-slate-700">
    {options.map((o) => (
      <button key={String(o.value)} type="button" aria-pressed={o.value === value} disabled={o.disabled} title={o.title} onClick={() => onChange(o.value)}
        className={`rounded-md px-3 py-1.5 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${o.value === value ? 'bg-brand-600 text-white' : 'text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800'}`}>{o.label}</button>
    ))}
  </div>
);

export const Tabs = ({ tabs, value, onChange }: { tabs: { id: string; label: string }[]; value: string; onChange: (id: string) => void }) => (
  <div role="tablist" className="flex gap-1 overflow-x-auto border-b border-slate-200 dark:border-slate-800">
    {tabs.map((t) => (
      <button key={t.id} role="tab" aria-selected={t.id === value} onClick={() => onChange(t.id)}
        className={`whitespace-nowrap border-b-2 px-4 py-2 text-sm font-medium ${t.id === value ? 'border-brand-500 text-brand-600 dark:text-brand-400' : 'border-transparent text-slate-500 hover:text-slate-800 dark:hover:text-slate-200'}`}>{t.label}</button>
    ))}
  </div>
);

export const Field = ({ label, children, tip }: { label: string; children: (id: string) => ReactNode; tip?: string }) => {
  const id = useId();
  return <div><label htmlFor={id} className="label">{label}{tip && <> <Tip text={tip} /></>}</label>{children(id)}</div>;
};

export const Progress = ({ value }: { value: number }) => (
  <div role="progressbar" aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100} className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
    <div className="h-full rounded-full bg-brand-500 transition-all" style={{ width: `${Math.max(2, value * 100)}%` }} />
  </div>
);

export const Notes = ({ items, tone = 'amber' }: { items: string[]; tone?: 'amber' | 'slate' }) =>
  items.length ? (
    <ul className={`space-y-1 rounded-lg p-3 text-xs ${tone === 'amber' ? 'bg-amber-50 text-amber-900 dark:bg-amber-950/30 dark:text-amber-200' : 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300'}`}>
      {items.map((w, i) => <li key={i} className="flex gap-1.5"><AlertTriangle size={13} className="mt-0.5 shrink-0" />{w}</li>)}
    </ul>
  ) : null;

export const Table = ({ head, rows, empty = 'No rows' }: { head: string[]; rows: ReactNode[][]; empty?: string }) => (
  <div className="overflow-x-auto">
    <table className="min-w-full divide-y divide-slate-200 dark:divide-slate-800">
      <thead><tr>{head.map((h) => <th key={h} className="th" scope="col">{h}</th>)}</tr></thead>
      <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
        {rows.length ? rows.map((r, i) => <tr key={i} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">{r.map((c, j) => <td key={j} className="td whitespace-nowrap">{c}</td>)}</tr>)
          : <tr><td className="td text-slate-500" colSpan={head.length}>{empty}</td></tr>}
      </tbody>
    </table>
  </div>
);

export const confidenceTone = (l: string) => (l === 'high' ? 'green' : l === 'medium' ? 'amber' : 'red') as 'green' | 'amber' | 'red';
