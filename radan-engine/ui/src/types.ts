export type ServingMode = "single" | "tri" | "boxed";
export type GoalId = "speed" | "balanced" | "throughput" | "lossless";
export type ScreenId = "chat" | "models" | "serving" | "monitor" | "batch";

export interface HardwareInfo {
  has_cuda: boolean;
  gpu_name: string;
  compute_cap?: string | null;
  cuda_version?: string | null;
  vram_total_gb: number;
  vram_used_gb: number;
  vram_free_gb: number;
  ram_total_gb: number;
  ram_available_gb: number;
  cpu_cores: number;
  platform: string;
  vram_torch_reserved_gb?: number;
  vram_other_gb?: number;
}

export interface LoadStageStep {
  key: string;
  label: string;
  status: "done" | "active" | "error" | "pending";
}

export interface LoadProgress {
  active: boolean;
  target_model: string | null;
  failed_model: string | null;
  stage: string;
  stage_label: string;
  percent: number;
  detail: string;
  elapsed_s: number;
  stages: LoadStageStep[];
}

export interface SlotStatus {
  slot: number;
  state: string;
  request_id: string | null;
  pos: number;
  generated: number;
}

export interface BenchmarkResult {
  model_id: string | null;
  mode: string;
  batch_size: number;
  streams_tested: number;
  tokens_generated: number;
  wall_s: number;
  measured_agg_tps: number;
  measured_stream_tps: number;
  ttft_s: number;
  accept_rate: number | null;
  vram_used_gb: number;
  timestamp: number;
}

export interface ServerStatus {
  state: "idle" | "loading" | "ready" | "error";
  error: string | null;
  failed_model_id?: string | null;
  mode: ServingMode;
  model_id: string | null;
  model_path: string | null;
  family: string | null;
  kv_mode: string;
  max_context: number;
  batch_size: number;
  tri_budget: number;
  levers?: Partial<PlanConfig>;
  load_elapsed_s: number;
  load_progress?: LoadProgress;
  gpu_name: string;
  vram: {
    used_gb: number;
    total_gb: number;
    free_gb: number;
    ceiling_gb: number;
    headroom_gb: number;
    other_gb?: number;
    radan_gb?: number;
  };
  queue_depth: number;
  active_slots: number;
  slots: SlotStatus[];
  total_requests: number;
  total_tokens: number;
  live_agg_tps: number;
  live_stream_tps: number;
  peak_agg_tps: number;
  peak_stream_tps: number;
  history: Array<{ t: number; agg_tps: number; stream_tps: number; active_slots: number }>;
  models_dir: string;
  urls: string[];
  auth_required: boolean;
  hardware?: HardwareInfo;
  last_benchmark?: BenchmarkResult | null;
}

export interface ModelEntry {
  id: string;
  name: string;
  path: string;
  family: string;
  format: string;
  size_gb: number;
  has_mtp: boolean;
  supports_batched: boolean;
  assistant_path: string | null;
  recommended_modes: string[];
  shards?: number;
  missing_shards?: number;
  has_tokenizer?: boolean;
  scan_notes?: string[];
}

export interface PlanConfig {
  mode: ServingMode;
  batch_size: number;
  tri_budget: number;
  kv_mode: string;
  max_context: number;
  draft: string;
  k: number;
  weights: string;
  draft_window: number | null;
  vram_ceiling_gb: number;
  cuda_graphs: boolean;
  warmup: boolean;
  prefix_cache: boolean;
  prompt_lookup: boolean;
  adaptive_k: boolean;
}

export interface SupportedLevers {
  modes: ServingMode[];
  draft_options: string[];
  weight_options: string[];
  kv_options: string[];
  k_max: number;
  supports_cuda_graphs: boolean;
  supports_warmup: boolean;
  supports_prefix_cache: boolean;
  supports_prompt_lookup: boolean;
  supports_adaptive_k: boolean;
  supports_draft_window: boolean;
  supports_batched: boolean;
}

export interface OptimalProfile {
  title: string;
  rationale: string;
  philosophy_tags: string[];
  benchmark_range: string;
  config: PlanConfig;
}

export interface PlanResponse {
  model: ModelEntry;
  recommended: {
    goal: string;
    effective_goal: string;
    headroom: string;
    config: PlanConfig;
    reasons: string[];
    optimal_profile?: OptimalProfile;
  };
  config: PlanConfig;
  plan: {
    effective_kv_mode: string;
    supported_levers?: SupportedLevers;
    optimal_profile?: OptimalProfile;
    memory: {
      weights_vram_gb: number;
      drafter_vram_gb: number;
      kv_vram_gb: number;
      overhead_vram_gb: number;
      other_vram_gb?: number;
      total_vram_gb: number;
      vram_ceiling_gb: number;
      vram_total_gb: number;
      vram_headroom_gb: number;
      weights_ram_gb: number;
      kv_ram_gb: number;
      total_ram_gb: number;
      ram_total_gb: number;
      ram_headroom_gb: number;
    };
    fit: {
      level: "fits" | "tight" | "exceeds";
      summary: string;
      warnings: string[];
      recommended_fix: Partial<PlanConfig> | null;
    };
    estimate: {
      aggregate_tps: number;
      per_stream_tps: number;
      note: string;
    };
  };
  hardware: HardwareInfo;
}

export interface PresetProfile {
  id: string;
  name: string;
  model_id: string;
  goal: string;
  config: PlanConfig;
  measured?: BenchmarkResult | null;
  updated_at: number;
}

export interface RequestRow {
  id: string;
  endpoint: string;
  model: string;
  state: string;
  slot: number | null;
  prompt_tokens: number;
  completion_tokens: number;
  ttft_s: number;
  tokens_per_s: number;
  duration_s: number;
  finish_reason: string | null;
  created_at: number;
}

export interface ChatTelemetry {
  tokens_per_s?: number;
  live_tps?: number;
  ttft_s?: number;
  decode_s?: number;
  elapsed_s?: number;
  accept_rate?: number | null;
  prefix_hit_tokens?: number;
  lookup_drafted?: number;
  lookup_accepted?: number;
  recovery_action?: string | null;
  context_trimmed_turns?: number;
  finish_reason?: string;
  prompt_tokens?: number;
  completion_tokens?: number;
  mode?: string;
  slot?: number | null;
  vram_used_gb?: number;
}

export interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  model?: string;
  streaming?: boolean;
  telemetry?: ChatTelemetry;
  createdAt?: string;
}

export interface ChatThread {
  id: string;
  title: string;
  messages: ChatMessageItem[];
}

export type MaxTokensPreset = "4k" | "32k" | "128k" | "unlimited";
export type UnlimitedCeiling = 262144 | 1048576;

export interface GlobalSettings {
  defaultMaxTokensPreset: MaxTokensPreset;
  unlimitedCeiling: UnlimitedCeiling;
  defaultContextPreset: MaxTokensPreset;
  defaultReasoningEffort: "off" | "low" | "medium" | "high";
  defaultTemperature: string;
  turnsPerPage: number;
}

export interface PreviewArtifact {
  id: string;
  title: string;
  language: string;
  code: string;
  messageId: string;
}

export function resolveTokenPreset(preset: MaxTokensPreset, ceiling: UnlimitedCeiling): number {
  switch (preset) {
    case "4k":
      return 4096;
    case "32k":
      return 32768;
    case "128k":
      return 131072;
    case "unlimited":
      return ceiling;
  }
}

export function formatTokenPresetLabel(preset: MaxTokensPreset, ceiling: UnlimitedCeiling): string {
  switch (preset) {
    case "4k":
      return "4K";
    case "32k":
      return "32K";
    case "128k":
      return "128K";
    case "unlimited":
      return ceiling >= 1048576 ? "Unlimited (1M)" : "Unlimited (256K)";
  }
}

