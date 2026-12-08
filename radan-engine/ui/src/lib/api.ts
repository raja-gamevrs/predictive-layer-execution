import type {
  BenchmarkResult,
  ModelEntry,
  PlanConfig,
  PlanResponse,
  PresetProfile,
  RequestRow,
  ServerStatus,
} from "../types";

export function authHeaders(apiKey: string, extra?: Record<string, string>): Record<string, string> {
  const h: Record<string, string> = { "Content-Type": "application/json", ...(extra || {}) };
  if (apiKey) h["Authorization"] = `Bearer ${apiKey}`;
  return h;
}

async function reqJson<T>(url: string, apiKey: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    ...init,
    headers: authHeaders(apiKey, init?.headers as Record<string, string> | undefined),
  });
  const text = await resp.text();
  const data = text ? JSON.parse(text) : {};
  if (!resp.ok) {
    throw new Error(data?.error?.message || `HTTP ${resp.status}`);
  }
  return data as T;
}

export const fetchStatus = (apiKey: string) => reqJson<ServerStatus>("/api/status", apiKey);

export const fetchModels = (apiKey: string, refresh = false) =>
  reqJson<{ models_dir: string; models: ModelEntry[] }>(`/api/models${refresh ? "?refresh=1" : ""}`, apiKey);

export const fetchPlan = (
  apiKey: string,
  payload: { model: string; goal: string; context?: number | null; headroom: string; config?: Partial<PlanConfig> }
) => reqJson<PlanResponse>("/api/plan", apiKey, { method: "POST", body: JSON.stringify(payload) });

export const loadModel = (apiKey: string, payload: Record<string, unknown>) =>
  reqJson<ServerStatus>("/api/models/load", apiKey, { method: "POST", body: JSON.stringify(payload) });

export const unloadModel = (apiKey: string) =>
  reqJson<ServerStatus>("/api/models/unload", apiKey, { method: "POST", body: "{}" });

export const runQuickBenchmark = (apiKey: string, maxTokens = 24) =>
  reqJson<BenchmarkResult>("/api/benchmark", apiKey, {
    method: "POST",
    body: JSON.stringify({ max_tokens: maxTokens }),
  });

export const fetchPresets = (apiKey: string) =>
  reqJson<{ profiles: PresetProfile[]; last_run: unknown }>("/api/presets", apiKey);

export const savePreset = (
  apiKey: string,
  payload: { name: string; model_id: string; goal: string; config: PlanConfig; measured?: BenchmarkResult | null }
) => reqJson<{ profile: PresetProfile; profiles: PresetProfile[] }>("/api/presets", apiKey, { method: "POST", body: JSON.stringify(payload) });

export const deletePreset = (apiKey: string, id: string) =>
  reqJson<{ deleted: boolean }>(`/api/presets/${encodeURIComponent(id)}`, apiKey, { method: "DELETE" });

export const fetchRequests = (apiKey: string) =>
  reqJson<{ requests: RequestRow[] }>("/api/requests", apiKey);

export const cancelRequest = (apiKey: string, id: string) =>
  reqJson<{ cancelled: boolean }>(`/api/cancel/${encodeURIComponent(id)}`, apiKey, { method: "POST", body: "{}" });
