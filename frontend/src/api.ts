export class ApiError extends Error {
  constructor(message: string, public status: number, public code: string) { super(message); }
}

export const getApiKey = () => localStorage.getItem('epai-api-key') || '';
export const setApiKey = (k: string) => (k ? localStorage.setItem('epai-api-key', k) : localStorage.removeItem('epai-api-key'));

type Params = Record<string, string | number | boolean | undefined | null>;
const qs = (p?: Params) => {
  if (!p) return '';
  const s = new URLSearchParams();
  Object.entries(p).forEach(([k, v]) => v !== undefined && v !== null && v !== '' && s.set(k, String(v)));
  const t = s.toString();
  return t ? `?${t}` : '';
};

async function request<T>(method: string, path: string, opts: { params?: Params; body?: unknown; form?: FormData; signal?: AbortSignal } = {}): Promise<T> {
  const headers: Record<string, string> = {};
  const key = getApiKey();
  if (key) headers['X-API-Key'] = key;
  let body: BodyInit | undefined;
  if (opts.form) body = opts.form;
  else if (opts.body !== undefined) { headers['Content-Type'] = 'application/json'; body = JSON.stringify(opts.body); }
  let res: Response;
  try {
    res = await fetch(`/api${path}${qs(opts.params)}`, { method, headers, body, signal: opts.signal });
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e;
    throw new ApiError('Cannot reach the API server. Is the backend running on port 8000?', 0, 'network');
  }
  if (res.status === 204) return undefined as T;
  const text = await res.text();
  let json: any = null;
  try { json = text ? JSON.parse(text) : null; } catch { /* non-JSON */ }
  if (!res.ok) {
    const msg = json?.error?.message || json?.detail || `Request failed (${res.status})`;
    throw new ApiError(typeof msg === 'string' ? msg : JSON.stringify(msg), res.status, json?.error?.code || 'error');
  }
  return json as T;
}

export const api = {
  get: <T = any>(path: string, params?: Params, signal?: AbortSignal) => request<T>('GET', path, { params, signal }),
  post: <T = any>(path: string, body?: unknown) => request<T>('POST', path, { body }),
  put: <T = any>(path: string, body?: unknown) => request<T>('PUT', path, { body }),
  del: (path: string) => request<void>('DELETE', path),
  upload: <T = any>(path: string, form: FormData) => request<T>('POST', path, { form }),
};

/** Download a protected file (adds the API key header, which a plain <a href> cannot). */
export async function download(path: string, filename: string) {
  const key = getApiKey();
  const res = await fetch(`/api${path}`, { headers: key ? { 'X-API-Key': key } : {} });
  if (!res.ok) throw new ApiError(`Download failed (${res.status})`, res.status, 'download');
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement('a');
  a.href = url; a.download = filename; a.style.display = 'none';
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30_000); // revoking immediately can cancel the download
}

export interface Dataset {
  id: number; name: string; market_id: string; source: string; is_demo: boolean; start_ts: string | null; end_ts: string | null;
  n_rows: number; columns: string[]; units: Record<string, any>; quality: Record<string, any>; created_at: string;
}
export interface Job { id: number; dataset_id: number; task: string; horizon: number; status: string; progress: number; message: string; config: any; result: any; log: string[]; created_at: string; finished_at: string | null }
export interface Model {
  id: number; dataset_id: number; task: string; horizon: number; algorithm: string; version: string; run_number: number; is_best: boolean; is_active: boolean;
  params: any; metrics: any; interval: any; trained_until: string | null; train_rows: number; data_hash: string; seed: number; created_at: string;
}
export interface ForecastPoint { ts: string; yhat: number; lo: number; hi: number; actual: number | null }
export interface Forecast {
  dataset_id: number; task: string; unit: string; horizon: number; origin: string; backtest: boolean; is_demo: boolean;
  model: { id: number; version: string; algorithm: string; bucket_horizon: number; trained_until: string | null; test_mae: number | null; skill_test: number | null; skill_cv: number | null };
  interval_level: number; points: ForecastPoint[]; history: { ts: string; value: number }[];
  confidence: { level: 'low' | 'medium' | 'high'; score: number; reasons: string[] }; covariate_sources: Record<string, string>; warnings: string[];
}
export interface Health { status: string; database: string; api_key_required: boolean; entsoe_configured: boolean; torch_available: boolean; algorithms: Record<string, { available: boolean; reason: string | null }>; versions: Record<string, string> }
export interface Market { id: string; name: string; currency: string; price_unit: string; tz: string; live_adapter: boolean; live_adapter_ready: boolean; source: string }
export interface Prefs { theme: 'light' | 'dark' | 'system'; default_market: string; default_horizon: 24 | 48 | 168; anomaly_contamination: number; anomaly_z_threshold: number; interval_level: number }
