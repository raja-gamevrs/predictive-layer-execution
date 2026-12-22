import { useEffect, useMemo, useState } from "react";
import {
  Bookmark,
  CheckCircle2,
  Cpu,
  Gauge,
  HardDrive,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Zap,
} from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Banner } from "@astryxdesign/core/Banner";
import { Button } from "@astryxdesign/core/Button";
import { Card } from "@astryxdesign/core/Card";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { SelectableCard } from "@astryxdesign/core/SelectableCard";
import { Selector } from "@astryxdesign/core/Selector";
import { StatusDot } from "@astryxdesign/core/StatusDot";
import { Switch } from "@astryxdesign/core/Switch";
import { Text, Heading } from "@astryxdesign/core/Text";
import { TextInput } from "@astryxdesign/core/TextInput";
import type { GlobalSettings, GoalId, ModelEntry, PlanConfig, PlanResponse, PresetProfile, ServerStatus, ServingMode } from "../types";
import { resolveTokenPreset } from "../types";
import * as api from "../lib/api";
import { LoadProgressCard } from "../components/LoadProgressCard";

interface ModelsViewProps {
  apiKey: string;
  status: ServerStatus | null;
  models: ModelEntry[];
  presets: PresetProfile[];
  globalSettings: GlobalSettings;
  onRefreshStatus: () => Promise<void>;
  onRefreshModels: (refresh?: boolean) => Promise<void>;
  onRefreshPresets: () => Promise<void>;
  onOpenChat: () => void;
}

const GOALS: Array<{ id: GoalId; title: string; subtitle: string; hint: string }> = [
  { id: "speed", title: "Max Single-User Speed", subtitle: "Fastest 1-stream latency (MTP + CUDA graphs + Prefix)", hint: "mode: single · b=1 · all speed levers" },
  { id: "balanced", title: "Multi-User Balanced", subtitle: "Concurrent coding + API clients with TriKV", hint: "mode: tri · b=16 · budget 4096" },
  { id: "throughput", title: "Max Batch Throughput", subtitle: "High aggregate tok/s across concurrent slots", hint: "mode: tri · b=16..64" },
  { id: "lossless", title: "Lossless Exact Batch", subtitle: "Boxed INT4/INT8 paged KV without eviction", hint: "mode: boxed · exact CPU/GPU KV" },
];

const DRAFT_LABELS: Record<string, string> = {
  auto: "auto (Model Best)",
  adaptive: "adaptive (EMA Hysteresis)",
  mtp: "mtp (Fixed Depth MTP)",
  dspark: "dspark (1-Layer Fixed)",
  assistant: "assistant (Q8 Assistant)",
  tree: "tree (Tree Verification)",
  int4: "int4 (Self-Spec <=8K)",
  none: "none (Target Only / Lookup)",
};

const WEIGHT_LABELS: Record<string, string> = {
  auto: "auto (Recommended)",
  nvfp4_fp8: "nvfp4_fp8 (NVFP4 Experts + FP8 Dense · Fastest)",
  nvfp4_bf16: "nvfp4_bf16 (NVFP4 Experts + BF16 Dense · Max Precision)",
  nvfp4_mxfp8: "nvfp4_mxfp8 (Native Blackwell NVFP4/MXFP8)",
  q4_0: "q4_0 (GGUF Q4_0 MoE)",
  q2_0: "q2_0 (GGUF Q2_0/PTQ1_0 Ternary)",
  q8: "q8 (On-the-Fly W8A16 Quantization)",
  native: "native (Original Checkpoint Dtype)",
};

export function ModelsView({
  apiKey,
  status,
  models,
  presets,
  globalSettings,
  onRefreshStatus,
  onRefreshModels,
  onRefreshPresets,
  onOpenChat,
}: ModelsViewProps) {
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [goal, setGoal] = useState<GoalId>("speed");
  const [contextLen, setContextLen] = useState<number>(() =>
    resolveTokenPreset(globalSettings.defaultContextPreset, globalSettings.unlimitedCeiling)
  );
  const [headroom, setHeadroom] = useState<string>("comfortable");
  const [leverOverrides, setLeverOverrides] = useState<Partial<PlanConfig>>({});
  const [planData, setPlanData] = useState<PlanResponse | null>(null);
  const [planError, setPlanError] = useState<string | null>(null);
  const [actionBusy, setActionBusy] = useState<string | null>(null);
  const [presetName, setPresetName] = useState<string>("");
  const [bannerNote, setBannerNote] = useState<string | null>(null);

  useEffect(() => {
    if (status?.state === "ready" || status?.state === "error" || status?.state === "idle") {
      setBannerNote(null);
    }
  }, [status?.state]);

  useEffect(() => {
    if (!selectedModel) {
      if (status?.model_id) {
        setSelectedModel(status.model_id);
      } else if (models.length > 0) {
        setSelectedModel(models[0].id);
      }
    }
  }, [models, status?.model_id, selectedModel]);

  const overridesKey = JSON.stringify(leverOverrides);
  const hasOverrides = Object.keys(leverOverrides).length > 0;

  useEffect(() => {
    if (!selectedModel) return;
    let cancelled = false;
    const reqPayload: {
      model: string;
      goal: string;
      context: number;
      headroom: string;
      config?: Partial<PlanConfig>;
    } = {
      model: selectedModel,
      goal,
      context: contextLen,
      headroom,
    };
    if (Object.keys(leverOverrides).length > 0) {
      reqPayload.config = leverOverrides;
    }
    api
      .fetchPlan(apiKey, reqPayload)
      .then((res) => {
        if (!cancelled) {
          setPlanData(res);
          setPlanError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setPlanError(err instanceof Error ? err.message : String(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [apiKey, selectedModel, goal, contextLen, headroom, overridesKey]);

  const effectiveCfg = useMemo<PlanConfig | null>(() => {
    if (!planData) return null;
    return { ...planData.config, ...leverOverrides };
  }, [planData, leverOverrides]);

  const setLever = <K extends keyof PlanConfig>(key: K, val: PlanConfig[K]) => {
    setLeverOverrides((prev) => ({ ...prev, [key]: val }));
  };

  const handleApplyOptimal = () => {
    const opt = planData?.plan.optimal_profile ?? planData?.recommended.optimal_profile;
    setGoal("speed");
    setLeverOverrides({});
    if (opt?.config?.max_context) {
      setContextLen(opt.config.max_context);
    }
  };

  const handleLoadModel = async () => {
    if (!selectedModel || !effectiveCfg) return;
    setActionBusy("Starting model & compiling CUDA warmup graphs...");
    setBannerNote(null);
    try {
      await api.loadModel(apiKey, {
        model: selectedModel,
        mode: effectiveCfg.mode,
        batch_size: effectiveCfg.batch_size,
        tri_budget: effectiveCfg.tri_budget,
        kv_mode: effectiveCfg.kv_mode,
        max_context: effectiveCfg.max_context,
        weights: effectiveCfg.weights,
        draft: effectiveCfg.draft,
        k: effectiveCfg.k,
        draft_window: effectiveCfg.draft_window,
        vram_ceiling_gb: effectiveCfg.vram_ceiling_gb,
        cuda_graphs: effectiveCfg.cuda_graphs,
        warmup: effectiveCfg.warmup,
        prefix_cache: effectiveCfg.prefix_cache,
        prompt_lookup: effectiveCfg.prompt_lookup,
        adaptive_k: effectiveCfg.adaptive_k,
      });
      await onRefreshStatus();
      setBannerNote(
        `Started loading ${selectedModel} (${effectiveCfg.mode}) in background. You can switch to Chat and draft while it loads.`
      );
    } catch (err) {
      setPlanError(err instanceof Error ? err.message : String(err));
    } finally {
      setActionBusy(null);
    }
  };

  const handleUnload = async () => {
    setActionBusy("Unloading active model...");
    try {
      await api.unloadModel(apiKey);
      await onRefreshStatus();
    } catch (err) {
      setPlanError(err instanceof Error ? err.message : String(err));
    } finally {
      setActionBusy(null);
    }
  };

  const handleQuickBench = async () => {
    setActionBusy("Running quick benchmark...");
    try {
      const b = await api.runQuickBenchmark(apiKey, 24);
      await onRefreshStatus();
      setBannerNote(
        `Benchmark complete: ${b.measured_stream_tps.toFixed(1)} tok/s per stream · ${b.measured_agg_tps.toFixed(
          1
        )} agg tok/s · TTFT ${b.ttft_s.toFixed(3)}s`
      );
    } catch (err) {
      setPlanError(err instanceof Error ? err.message : String(err));
    } finally {
      setActionBusy(null);
    }
  };

  const handleSavePreset = async () => {
    if (!selectedModel || !effectiveCfg || !presetName.trim()) return;
    try {
      await api.savePreset(apiKey, {
        name: presetName.trim(),
        model_id: selectedModel,
        goal,
        config: effectiveCfg,
        measured: status?.last_benchmark ?? null,
      });
      setPresetName("");
      await onRefreshPresets();
    } catch (err) {
      setPlanError(err instanceof Error ? err.message : String(err));
    }
  };

  const hw = planData?.hardware ?? status?.hardware;
  const mem = planData?.plan.memory;
  const optimalProfile = planData?.plan.optimal_profile ?? planData?.recommended.optimal_profile;
  const supported = planData?.plan.supported_levers;
  const modelFamily = planData?.model.family || "model";
  const totalVram = mem?.vram_total_gb || hw?.vram_total_gb || 32;
  const otherVram = mem?.other_vram_gb ?? 0;
  const xPct = mem ? Math.min(100, (otherVram / totalVram) * 100) : 0;
  const wPct = mem ? Math.min(100 - xPct, (mem.weights_vram_gb / totalVram) * 100) : 0;
  const dPct = mem ? Math.min(100 - xPct - wPct, (mem.drafter_vram_gb / totalVram) * 100) : 0;
  const kPct = mem ? Math.min(100 - xPct - wPct - dPct, (mem.kv_vram_gb / totalVram) * 100) : 0;
  const oPct = mem ? Math.min(100 - xPct - wPct - dPct - kPct, (mem.overhead_vram_gb / totalVram) * 100) : 0;
  const ceilPct = mem ? Math.min(99, (mem.vram_ceiling_gb / totalVram) * 100) : 90;
  const liveOtherVram = hw?.vram_other_gb ?? status?.vram?.other_gb ?? 0;
  const liveFreeVram = hw?.vram_free_gb ?? status?.vram?.free_gb;

  const kMax = supported?.k_max ?? 4;
  const kOptions = Array.from({ length: kMax + 1 }, (_, i) => ({
    value: String(i),
    label: i === 0 ? "0 (Off · Target Only)" : `k = ${i}${i === (optimalProfile?.config?.k ?? -1) ? " (Optimal)" : ""}`,
  }));

  return (
    <VStack gap={8}>
      <div className="radan-page-header">
        <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 16 }}>
          <VStack gap={2}>
            <Heading level={2}>Models & Intelligent Setup</Heading>
            <Text color="secondary">
              Basalt hardware-native kernels + Strata tiered caching — apply each model&apos;s optimal recipe or dial every engine lever individually.
            </Text>
          </VStack>
          <HStack gap={3}>
            <Button
              label="Rescan Models"
              variant="secondary"
              size="sm"
              icon={<RefreshCw size={14} />}
              onClick={() => void onRefreshModels(true)}
            />
            {status?.state === "ready" ? (
              <Button label="Open Chat" variant="primary" size="sm" onClick={onOpenChat} />
            ) : null}
          </HStack>
        </HStack>
      </div>

      {bannerNote && status?.state === "loading" ? <Banner status="success" title={bannerNote} /> : null}
      {status?.state === "error" && status?.error ? (
        <Banner
          status="error"
          title={`Model load failed (${status.failed_model_id || status.load_progress?.failed_model || status.model_id || "unknown"})`}
          description={status.error}
          endContent={
            <Button label="Dismiss" size="sm" variant="secondary" onClick={() => void handleUnload()} />
          }
        />
      ) : null}
      {status?.state === "loading" && status ? (
        <LoadProgressCard
          status={status}
          compact
          busy={Boolean(actionBusy)}
          onOpenChat={onOpenChat}
          onCancelLoad={() => void handleUnload()}
        />
      ) : null}
      {planError ? <Banner status="error" title="Planner / Runtime Notice" description={planError} /> : null}

      {/* Hardware Strip */}
      <Card padding={5} variant="muted">
        <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 16 }}>
          <HStack gap={3} align="center" style={{ flexWrap: "wrap" }}>
            <Cpu size={18} />
            <Text weight="semibold">{hw?.gpu_name || status?.gpu_name || "CUDA GPU"}</Text>
            <Badge
              variant={liveFreeVram !== undefined && liveFreeVram < 4 ? "warning" : "neutral"}
              label={`VRAM ${liveFreeVram !== undefined ? `${liveFreeVram.toFixed(1)} free / ` : ""}${hw ? hw.vram_total_gb.toFixed(1) : "?"} GB`}
            />
            {liveOtherVram >= 1.5 ? (
              <Badge variant="warning" label={`Other GPU Apps: ${liveOtherVram.toFixed(1)} GB`} />
            ) : null}
            <Badge variant="neutral" label={`System RAM ${hw ? hw.ram_available_gb.toFixed(1) : "?"} / ${hw ? hw.ram_total_gb.toFixed(0) : "?"} GB free`} />
            <Badge variant="neutral" label={`${hw?.cpu_cores ?? "?"} CPU cores`} />
          </HStack>
          <HStack gap={3} align="center" style={{ flexWrap: "wrap" }}>
            <StatusDot
              variant={status?.state === "ready" ? "success" : status?.state === "loading" ? "warning" : status?.state === "error" ? "error" : "neutral"}
              label={status?.state || "idle"}
              isPulsing={status?.state === "loading"}
            />
            <Text type="label" style={{ wordBreak: "break-word" }}>
              {status?.state === "ready" && status?.model_id
                ? `Loaded: ${status.model_id} (${status.mode})`
                : status?.state === "loading"
                ? `Loading: ${status.load_progress?.target_model || status.model_id || "model"} (${status.load_progress?.percent ?? 0}%)`
                : status?.state === "error"
                ? "Load failed · GPU idle"
                : "No model loaded"}
            </Text>
          </HStack>
        </HStack>
      </Card>

      {/* Local Models Grid */}
      <VStack gap={4}>
        <VStack gap={1}>
          <span className="radan-step-label">Step 1 · Checkpoint</span>
          <Heading level={4}>Local Checkpoints ({models.length})</Heading>
        </VStack>
        <div className="radan-card-grid">
          {models.map((m) => {
            const isLoaded = status?.model_id === m.id && status?.state === "ready";
            return (
              <SelectableCard
                key={m.id}
                label={m.id}
                isSelected={selectedModel === m.id}
                onChange={(sel) => {
                  if (sel) {
                    setSelectedModel(m.id);
                    setLeverOverrides({});
                    setBannerNote(null);
                    setPlanError(null);
                  }
                }}
                padding={5}
              >
                <VStack gap={3}>
                  <HStack justify="between" align="center" gap={2}>
                    <Text weight="semibold" style={{ wordBreak: "break-word" }}>
                      {m.id}
                    </Text>
                    {isLoaded ? <Badge variant="green" label="Loaded" /> : null}
                  </HStack>
                  <HStack gap={2} style={{ flexWrap: "wrap" }}>
                    <Badge variant="neutral" label={`${m.size_gb.toFixed(1)} GB`} />
                    <Badge variant="info" label={m.format.toUpperCase()} />
                    <Badge variant="neutral" label={m.family} />
                    {(m.shards ?? 1) > 1 ? <Badge variant="neutral" label={`${m.shards} shards`} /> : null}
                    {(m.missing_shards ?? 0) > 0 ? <Badge variant="error" label={`Missing ${m.missing_shards} shard(s)`} /> : null}
                    {m.size_gb > 45 ? <Badge variant="warning" label="Needs >32 GB" /> : null}
                    {m.has_mtp ? <Badge variant="purple" label="MTP" /> : null}
                    {m.supports_batched && m.size_gb <= 45 ? <Badge variant="teal" label="Batched" /> : null}
                  </HStack>
                </VStack>
              </SelectableCard>
            );
          })}
        </div>
      </VStack>

      {/* Per-Model Independent Optimal Profile Card */}
      {optimalProfile ? (
        <Card padding={6} elevation="low">
          <VStack gap={4}>
            <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 12 }}>
              <HStack gap={2} align="center" style={{ flexWrap: "wrap" }}>
                <Sparkles size={18} />
                <Heading level={4}>{optimalProfile.title}</Heading>
                <Badge
                  variant={planData?.plan.fit.level === "exceeds" ? "yellow" : "green"}
                  label={optimalProfile.benchmark_range}
                />
              </HStack>
              <Button
                label="Apply Best Setup"
                variant="primary"
                size="sm"
                icon={<Zap size={14} />}
                onClick={handleApplyOptimal}
              />
            </HStack>
            <Text color="secondary">{optimalProfile.rationale}</Text>
            <HStack gap={2} style={{ flexWrap: "wrap" }}>
              {optimalProfile.philosophy_tags.map((tag) => (
                <Badge key={tag} variant="info" label={tag} />
              ))}
            </HStack>
          </VStack>
        </Card>
      ) : null}

      {/* Intelligent Goal Selector */}
      <VStack gap={4}>
        <VStack gap={1}>
          <span className="radan-step-label">Step 2 · Workload Goal</span>
          <Heading level={4}>Serving Optimization Target</Heading>
        </VStack>
        <div className="radan-goal-grid">
          {GOALS.map((g) => (
            <SelectableCard
              key={g.id}
              label={g.title}
              isSelected={goal === g.id}
              onChange={(sel) => {
                if (sel) {
                  setGoal(g.id);
                  setLeverOverrides({});
                }
              }}
              padding={5}
            >
              <VStack gap={2}>
                <HStack gap={2} align="center">
                  {g.id === "speed" ? <Zap size={16} /> : g.id === "lossless" ? <ShieldCheck size={16} /> : <Layers size={16} />}
                  <Text weight="semibold">{g.title}</Text>
                </HStack>
                <Text type="supporting" color="secondary">
                  {g.subtitle}
                </Text>
                <Text type="supporting" color="secondary">
                  {g.hint}
                </Text>
              </VStack>
            </SelectableCard>
          ))}
        </div>
      </VStack>

      {/* Step 3: Runtime Envelope & Engine Levers Control Deck */}
      <VStack gap={4}>
        <VStack gap={1}>
          <span className="radan-step-label">Step 3 · Context, Headroom & Engine Levers</span>
          <Heading level={4}>Runtime Envelope & Speed Control Deck</Heading>
        </VStack>
        <Card padding={6} elevation="low">
          <VStack gap={6}>
            <div className="radan-grid-2">
              <VStack gap={3}>
                <Text weight="semibold">Context Window</Text>
                <HStack gap={2} style={{ flexWrap: "wrap" }}>
                  {[
                    { value: 4096, label: "4K" },
                    { value: 32768, label: "32K" },
                    { value: 131072, label: "128K" },
                    {
                      value: globalSettings.unlimitedCeiling,
                      label: globalSettings.unlimitedCeiling >= 1048576 ? "Unlimited (1M)" : "Unlimited (256K)",
                    },
                  ].map((ctx) => (
                    <Button
                      key={ctx.value}
                      label={ctx.label}
                      size="sm"
                      variant={contextLen === ctx.value ? "primary" : "secondary"}
                      onClick={() => setContextLen(ctx.value)}
                    />
                  ))}
                </HStack>
              </VStack>

              <VStack gap={3}>
                <Text weight="semibold">PC Headroom</Text>
                <div className="radan-scroll-x">
                  <SegmentedControl label="PC Headroom" value={headroom} onChange={(val) => setHeadroom(val)} size="sm">
                    <SegmentedControlItem value="dedicated" label="Dedicated (~94%)" />
                    <SegmentedControlItem value="comfortable" label="Comfortable (~87%)" />
                    <SegmentedControlItem value="light" label="Light (~75%)" />
                  </SegmentedControl>
                </div>
              </VStack>
            </div>

            <div className="radan-divider" />

            {effectiveCfg ? (
              <VStack gap={5}>
                <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 12 }}>
                  <HStack gap={2} align="center" style={{ flexWrap: "wrap" }}>
                    <SlidersHorizontal size={17} />
                    <Heading level={4}>Engine Levers Control Deck</Heading>
                    {hasOverrides ? (
                      <Badge variant="purple" label="Custom Overrides Active" />
                    ) : (
                      <Badge variant="green" label="Model Best Active" />
                    )}
                  </HStack>
                  {hasOverrides ? (
                    <Button
                      label="Reset Levers to Model Best"
                      variant="secondary"
                      size="sm"
                      icon={<RotateCcw size={14} />}
                      onClick={() => setLeverOverrides({})}
                    />
                  ) : null}
                </HStack>

                {/* Individual Boolean Levers (Basalt + Strata Switches) */}
                <Card padding={5} variant="muted">
                  <VStack gap={4}>
                    <Text weight="semibold">Acceleration & Cache Levers (Toggle Independently)</Text>
                    <div className="radan-grid-2">
                      <Switch
                        label="CUDA Graphs"
                        description="Replay pre-captured step/verify GPU graphs with zero Python dispatch overhead."
                        value={Boolean(effectiveCfg.cuda_graphs)}
                        isDisabled={supported ? !supported.supports_cuda_graphs : false}
                        disabledMessage={`CUDA graphs unavailable for ${modelFamily}.`}
                        onChange={(checked) => setLever("cuda_graphs", checked)}
                        size="sm"
                      />
                      <Switch
                        label="Load-Time Graph Warmup"
                        description="Pre-compile Triton & capture graphs at load time so prompt #1 hits peak speed."
                        value={Boolean(effectiveCfg.warmup)}
                        isDisabled={supported ? !supported.supports_warmup : false}
                        disabledMessage={`Graph warmup at load time is used by qwen4_moe (not needed for ${modelFamily}).`}
                        onChange={(checked) => setLever("warmup", checked)}
                        size="sm"
                      />
                      <Switch
                        label="Prefix KV & Recurrent Cache"
                        description="Strata-style multi-turn KV + DeltaNet/indexer state reuse to eliminate repeat prefill."
                        value={Boolean(effectiveCfg.prefix_cache)}
                        isDisabled={supported ? !supported.supports_prefix_cache : false}
                        disabledMessage={`Prefix KV/Recurrent caching is implemented for qwen4_moe (N/A for ${modelFamily}).`}
                        onChange={(checked) => setLever("prefix_cache", checked)}
                        size="sm"
                      />
                      <Switch
                        label="Prompt N-Gram Lookup"
                        description="Basalt-style <5 us CPU n-gram proposer over context + output into exact target verify."
                        value={Boolean(effectiveCfg.prompt_lookup)}
                        isDisabled={supported ? !supported.supports_prompt_lookup : false}
                        disabledMessage={`Prompt N-Gram Lookup verification requires Qwen4 verify runner (N/A for ${modelFamily}).`}
                        onChange={(checked) => setLever("prompt_lookup", checked)}
                        size="sm"
                      />
                      <Switch
                        label="Adaptive Speculation Depth"
                        description="Dynamically modulates k via acceptance EMA & resets via periodic probes."
                        value={Boolean(effectiveCfg.adaptive_k)}
                        isDisabled={supported ? !supported.supports_adaptive_k : false}
                        disabledMessage={`No adaptive speculative drafter configured for ${modelFamily}.`}
                        onChange={(checked) => setLever("adaptive_k", checked)}
                        size="sm"
                      />
                    </div>
                  </VStack>
                </Card>

                {/* Precision, Speculation & Batch Dials */}
                <div className="radan-grid-2">
                  <Selector
                    label="Speculative Drafter"
                    options={(supported?.draft_options || ["auto", "none"]).map((d) => ({
                      value: d,
                      label: DRAFT_LABELS[d] || d,
                    }))}
                    value={effectiveCfg.draft}
                    onChange={(val) => setLever("draft", val || "auto")}
                  />
                  <Selector
                    label="Draft Depth (k tokens / step)"
                    options={kOptions}
                    value={String(effectiveCfg.k ?? 0)}
                    isDisabled={kMax === 0}
                    onChange={(val) => setLever("k", Math.max(0, Number.parseInt(val || "0", 10) || 0))}
                  />
                  <Selector
                    label="KV Cache Precision"
                    options={(supported?.kv_options || ["auto", "bf16", "int8", "int4"]).map((kv) => ({
                      value: kv,
                      label:
                        kv === "auto"
                          ? "auto (Context-Aware)"
                          : kv === "bf16"
                          ? "bf16 (Exact Full Precision)"
                          : kv === "int8"
                          ? "int8 (Q8_0 Block-Scaled)"
                          : "int4 (Hadamard-Rotated TurboQuant)",
                    }))}
                    value={effectiveCfg.kv_mode}
                    onChange={(val) => setLever("kv_mode", val || "auto")}
                  />
                  <Selector
                    label="Weights & Dense Quantization"
                    options={(supported?.weight_options || ["auto"]).map((w) => ({
                      value: w,
                      label: WEIGHT_LABELS[w] || w,
                    }))}
                    value={effectiveCfg.weights}
                    onChange={(val) => setLever("weights", val || "auto")}
                  />
                  <Selector
                    label="Sparse Draft KV Window"
                    options={[
                      { value: "auto", label: "Auto (0 <16K, 2048 >=16K)" },
                      { value: "0", label: "Full Drafter Context (0)" },
                      { value: "1024", label: "1024 tokens + 64 sink" },
                      { value: "2048", label: "2048 tokens + 64 sink" },
                      { value: "4096", label: "4096 tokens + 64 sink" },
                    ]}
                    value={effectiveCfg.draft_window === null || effectiveCfg.draft_window === undefined ? "auto" : String(effectiveCfg.draft_window)}
                    isDisabled={supported ? !supported.supports_draft_window : false}
                    onChange={(val) =>
                      setLever("draft_window", val === "auto" || !val ? null : Number.parseInt(val, 10) || 0)
                    }
                  />
                  <Selector
                    label="Serving Mode"
                    options={(supported?.modes || ["single"]).map((m) => ({
                      value: m,
                      label:
                        m === "single"
                          ? "single (Max Single-User Latency)"
                          : m === "tri"
                          ? "tri (TriAttention Evicting Batch KV)"
                          : "boxed (Lossless Exact CPU+GPU KV)",
                    }))}
                    value={effectiveCfg.mode}
                    onChange={(val) => {
                      const nextMode = (val as ServingMode) || "single";
                      setLeverOverrides((prev) => ({
                        ...prev,
                        mode: nextMode,
                        batch_size: nextMode === "single" ? 1 : prev.batch_size && prev.batch_size > 1 ? prev.batch_size : 16,
                      }));
                    }}
                  />
                  {effectiveCfg.mode !== "single" ? (
                    <>
                      <TextInput
                        label="Batch Size (Concurrent Slots)"
                        value={String(effectiveCfg.batch_size)}
                        onChange={(val) => setLever("batch_size", Math.max(1, Number.parseInt(val, 10) || 1))}
                      />
                      <TextInput
                        label="TriKV Budget (tokens)"
                        value={String(effectiveCfg.tri_budget)}
                        onChange={(val) => setLever("tri_budget", Math.max(256, Number.parseInt(val, 10) || 4096))}
                      />
                    </>
                  ) : null}
                </div>
              </VStack>
            ) : null}
          </VStack>
        </Card>
      </VStack>

      {/* Hardware Fit Card & Multi-Segment Bar */}
      {planData && mem && effectiveCfg ? (
        <VStack gap={4}>
          <VStack gap={1}>
            <span className="radan-step-label">Step 4 · Launch & Save</span>
            <Heading level={4}>Live Hardware Fit & Throughput Forecast</Heading>
          </VStack>
          <Card padding={6} elevation="low">
            <VStack gap={5}>
              <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 12 }}>
                <HStack gap={2} align="center">
                  <HardDrive size={18} />
                  <Text weight="semibold">Memory Breakdown & Expected Speed</Text>
                </HStack>
                <HStack gap={2} style={{ flexWrap: "wrap" }}>
                  <Badge
                    variant={
                      planData.plan.fit.level === "fits"
                        ? "green"
                        : planData.plan.fit.level === "tight"
                        ? "yellow"
                        : "error"
                    }
                    label={planData.plan.fit.level.toUpperCase()}
                  />
                  <Badge variant="info" label={`Est ${planData.plan.estimate.per_stream_tps} tok/s / stream`} />
                  <Badge variant="purple" label={`Est ${planData.plan.estimate.aggregate_tps} agg tok/s`} />
                </HStack>
              </HStack>

              <div className="radan-seg-track">
                {otherVram > 0 ? (
                  <div style={{ width: `${xPct}%`, background: "#d97706" }} title={`Other GPU Apps / OS ${otherVram} GB`} />
                ) : null}
                <div style={{ width: `${wPct}%`, background: "#2563eb" }} title={`Weights ${mem.weights_vram_gb} GB`} />
                <div style={{ width: `${dPct}%`, background: "#7c3aed" }} title={`Drafter ${mem.drafter_vram_gb} GB`} />
                <div style={{ width: `${kPct}%`, background: "#059669" }} title={`KV Cache ${mem.kv_vram_gb} GB`} />
                <div style={{ width: `${oPct}%`, background: "#64748b" }} title={`Workspace ${mem.overhead_vram_gb} GB`} />
                <div className="radan-seg-ceil" style={{ left: `${ceilPct}%` }} title={`VRAM Ceiling ${mem.vram_ceiling_gb} GB`} />
              </div>

              <HStack gap={4} style={{ flexWrap: "wrap" }}>
                {otherVram > 0 ? <Text type="supporting">Other Apps/OS: {otherVram} GB</Text> : null}
                <Text type="supporting">Weights: {mem.weights_vram_gb} GB</Text>
                <Text type="supporting">Drafter: {mem.drafter_vram_gb} GB</Text>
                <Text type="supporting">KV Cache: {mem.kv_vram_gb} GB</Text>
                <Text type="supporting">Overhead: {mem.overhead_vram_gb} GB</Text>
                <Text type="supporting" weight="semibold">
                  Total: {mem.total_vram_gb} / {mem.vram_ceiling_gb} GB ceiling ({mem.vram_total_gb} GB GPU)
                </Text>
                {mem.total_ram_gb > 0 ? (
                  <Text type="supporting" color="secondary">
                    System RAM: {mem.total_ram_gb} GB
                  </Text>
                ) : null}
              </HStack>

              <Banner
                status={
                  planData.plan.fit.level === "fits"
                    ? "success"
                    : planData.plan.fit.level === "tight"
                    ? "warning"
                    : "error"
                }
                title={planData.plan.fit.summary}
                description={planData.plan.fit.warnings.join(" · ") || planData.plan.estimate.note}
                endContent={
                  planData.plan.fit.recommended_fix ? (
                    <Button
                      label="Apply Recommended Fix"
                      size="sm"
                      variant="secondary"
                      onClick={() =>
                        setLeverOverrides((prev) => ({ ...prev, ...planData.plan.fit.recommended_fix }))
                      }
                    />
                  ) : undefined
                }
              />

              <div className="radan-divider" />

              <Text type="supporting" color="secondary">
                {`Target: ${selectedModel} · mode: ${effectiveCfg.mode} · batch: ${effectiveCfg.batch_size} · ctx: ${Math.round(effectiveCfg.max_context / 1024)}K · kv: ${effectiveCfg.kv_mode} · draft: ${effectiveCfg.draft} (k=${effectiveCfg.k}) · graphs: ${effectiveCfg.cuda_graphs ? "ON" : "OFF"} · prefix: ${effectiveCfg.prefix_cache ? "ON" : "OFF"} · lookup: ${effectiveCfg.prompt_lookup ? "ON" : "OFF"}`}
              </Text>

              {status?.state === "loading" && status ? (
                <LoadProgressCard
                  status={status}
                  busy={Boolean(actionBusy)}
                  onOpenChat={onOpenChat}
                  onCancelLoad={() => void handleUnload()}
                />
              ) : null}

              <HStack gap={4} justify="between" style={{ flexWrap: "wrap", paddingTop: 4 }}>
                <HStack gap={3} style={{ flexWrap: "wrap" }}>
                  {status?.state !== "loading" ? (
                    <Button
                      label={
                        actionBusy
                          ? actionBusy
                          : status?.state === "ready"
                          ? "Hot-Swap / Load Config"
                          : "Start Serving Model"
                      }
                      variant="primary"
                      icon={<Play size={14} />}
                      isDisabled={!selectedModel || Boolean(actionBusy)}
                      onClick={() => void handleLoadModel()}
                    />
                  ) : null}
                  {status?.state === "ready" ? (
                    <Button
                      label="Quick Benchmark (24t)"
                      variant="secondary"
                      icon={<Gauge size={14} />}
                      isDisabled={Boolean(actionBusy)}
                      onClick={() => void handleQuickBench()}
                    />
                  ) : null}
                  {status?.state === "ready" || status?.state === "error" ? (
                    <Button
                      label={status?.state === "error" ? "Clear Error" : "Unload Model"}
                      variant="destructive"
                      icon={<Square size={14} />}
                      isDisabled={Boolean(actionBusy)}
                      onClick={() => void handleUnload()}
                    />
                  ) : null}
                </HStack>

                <HStack gap={2} align="center" style={{ flexWrap: "wrap", maxWidth: "100%" }}>
                  <TextInput
                    label="Profile Name"
                    isLabelHidden
                    value={presetName}
                    onChange={setPresetName}
                    placeholder="Save profile name..."
                    size="sm"
                  />
                  <Button
                    label="Save Profile"
                    variant="secondary"
                    size="sm"
                    icon={<Bookmark size={14} />}
                    isDisabled={!presetName.trim()}
                    onClick={() => void handleSavePreset()}
                  />
                </HStack>
              </HStack>
            </VStack>
          </Card>
        </VStack>
      ) : null}

      {/* Saved Profiles */}
      {presets.length > 0 ? (
        <VStack gap={4}>
          <Heading level={4}>Saved Profiles ({presets.length})</Heading>
          <div className="radan-card-grid">
            {presets.map((p) => (
              <Card key={p.id} padding={5} elevation="low">
                <VStack gap={3}>
                  <HStack justify="between" align="center">
                    <Text weight="semibold">{p.name}</Text>
                    <Button
                      label="Delete"
                      variant="ghost"
                      size="sm"
                      icon={<Trash2 size={14} />}
                      isIconOnly
                      onClick={() => void api.deletePreset(apiKey, p.id).then(onRefreshPresets)}
                    />
                  </HStack>
                  <Text type="supporting" color="secondary">
                    {p.model_id} · {p.config.mode} · b={p.config.batch_size} · ctx={p.config.max_context}
                  </Text>
                  {p.measured ? (
                    <Badge
                      variant="green"
                      label={`${p.measured.measured_stream_tps.toFixed(1)} tok/s · TTFT ${p.measured.ttft_s.toFixed(2)}s`}
                    />
                  ) : null}
                  <Button
                    label="Apply"
                    size="sm"
                    variant="secondary"
                    icon={<CheckCircle2 size={14} />}
                    onClick={() => {
                      setSelectedModel(p.model_id);
                      setGoal((p.goal as GoalId) || "speed");
                      setContextLen(p.config.max_context);
                      setLeverOverrides(p.config);
                    }}
                  />
                </VStack>
              </Card>
            ))}
          </div>
        </VStack>
      ) : null}
    </VStack>
  );
}
