import { useEffect, useMemo, useState } from "react";
import { Bookmark, CheckCircle2, Cpu, Gauge, HardDrive, Layers, Play, RefreshCw, ShieldCheck, Square, Trash2, Zap } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Banner } from "@astryxdesign/core/Banner";
import { Button } from "@astryxdesign/core/Button";
import { Card } from "@astryxdesign/core/Card";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { ProgressBar } from "@astryxdesign/core/ProgressBar";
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
  { id: "speed", title: "Max Single-User Speed", subtitle: "Fastest 1-stream latency (MTP + CUDA graphs)", hint: "mode: single · b=1 · bf16 KV" },
  { id: "balanced", title: "Multi-User Balanced", subtitle: "Concurrent coding + API clients with TriKV", hint: "mode: tri · b=8 · budget 1024" },
  { id: "throughput", title: "Max Batch Throughput", subtitle: "High aggregate tok/s across concurrent slots", hint: "mode: tri · b=16..32" },
  { id: "lossless", title: "Lossless Exact Batch", subtitle: "Boxed fp16/int8 paged KV without eviction", hint: "mode: boxed · exact KV" },
];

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
  const [expertMode, setExpertMode] = useState<boolean>(false);
  const [expertConfig, setExpertConfig] = useState<Partial<PlanConfig>>({});
  const [planData, setPlanData] = useState<PlanResponse | null>(null);
  const [planError, setPlanError] = useState<string | null>(null);
  const [actionBusy, setActionBusy] = useState<string | null>(null);
  const [presetName, setPresetName] = useState<string>("");
  const [bannerNote, setBannerNote] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedModel) {
      if (status?.model_id) {
        setSelectedModel(status.model_id);
      } else if (models.length > 0) {
        setSelectedModel(models[0].id);
      }
    }
  }, [models, status?.model_id, selectedModel]);

  const expertKey = expertMode ? JSON.stringify(expertConfig) : "";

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
    if (expertMode && Object.keys(expertConfig).length > 0) {
      reqPayload.config = expertConfig;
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
  }, [apiKey, selectedModel, goal, contextLen, headroom, expertMode, expertKey]);

  const effectiveCfg = useMemo<PlanConfig | null>(() => {
    if (!planData) return null;
    return expertMode ? { ...planData.config, ...expertConfig } : planData.config;
  }, [planData, expertMode, expertConfig]);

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
        vram_ceiling_gb: effectiveCfg.vram_ceiling_gb,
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
  const totalVram = mem?.vram_total_gb || hw?.vram_total_gb || 32;
  const wPct = mem ? Math.min(100, (mem.weights_vram_gb / totalVram) * 100) : 0;
  const dPct = mem ? Math.min(100 - wPct, (mem.drafter_vram_gb / totalVram) * 100) : 0;
  const kPct = mem ? Math.min(100 - wPct - dPct, (mem.kv_vram_gb / totalVram) * 100) : 0;
  const oPct = mem ? Math.min(100 - wPct - dPct - kPct, (mem.overhead_vram_gb / totalVram) * 100) : 0;
  const ceilPct = mem ? Math.min(99, (mem.vram_ceiling_gb / totalVram) * 100) : 90;

  return (
    <VStack gap={8}>
      <div className="radan-page-header">
        <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 16 }}>
          <VStack gap={2}>
            <Heading level={2}>Models & Intelligent Setup</Heading>
            <Text color="secondary">
              Pick a local checkpoint and workload goal — Radan computes exact weights, drafter, KV cache, and CUDA fit live.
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

      {bannerNote ? <Banner status="success" title={bannerNote} /> : null}
      {status?.state === "loading" ? (
        <Banner
          status="info"
          title={`Loading / hot-swapping ${status.model_id || "model"} (${status.mode})...`}
          description={
            <VStack gap={2}>
              <Text type="supporting">Warming Triton kernels & CUDA graphs in background.</Text>
              <ProgressBar label="Loading progress" isIndeterminate />
            </VStack>
          }
          endContent={
            <Button label="Open Chat While Loading" variant="secondary" size="sm" onClick={onOpenChat} />
          }
        />
      ) : null}
      {planError ? <Banner status="error" title="Planner / Runtime Notice" description={planError} /> : null}

      {/* Hardware Strip */}
      <Card padding={5} variant="muted">
        <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 16 }}>
          <HStack gap={3} align="center" style={{ flexWrap: "wrap" }}>
            <Cpu size={18} />
            <Text weight="semibold">{hw?.gpu_name || status?.gpu_name || "CUDA GPU"}</Text>
            <Badge variant="neutral" label={`VRAM ${hw ? hw.vram_total_gb.toFixed(1) : "?"} GB`} />
            <Badge variant="neutral" label={`System RAM ${hw ? hw.ram_available_gb.toFixed(1) : "?"} / ${hw ? hw.ram_total_gb.toFixed(0) : "?"} GB free`} />
            <Badge variant="neutral" label={`${hw?.cpu_cores ?? "?"} CPU cores`} />
          </HStack>
          <HStack gap={3} align="center">
            <StatusDot
              variant={status?.state === "ready" ? "success" : status?.state === "loading" ? "warning" : "neutral"}
              label={status?.state || "idle"}
              isPulsing={status?.state === "loading"}
            />
            <Text type="label">
              {status?.model_id ? `Loaded: ${status.model_id} (${status.mode})` : "No model loaded"}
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
                  if (sel) setSelectedModel(m.id);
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
                    {m.has_mtp ? <Badge variant="purple" label="MTP" /> : null}
                    {m.supports_batched ? <Badge variant="teal" label="Batched" /> : null}
                  </HStack>
                </VStack>
              </SelectableCard>
            );
          })}
        </div>
      </VStack>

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
                if (sel) setGoal(g.id);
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

      {/* Context & Headroom */}
      <VStack gap={4}>
        <VStack gap={1}>
          <span className="radan-step-label">Step 3 · Context & Headroom</span>
          <Heading level={4}>Runtime Envelope & Overrides</Heading>
        </VStack>
        <Card padding={6} elevation="low">
          <VStack gap={5}>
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
                <SegmentedControl label="PC Headroom" value={headroom} onChange={(val) => setHeadroom(val)} size="sm">
                  <SegmentedControlItem value="dedicated" label="Dedicated (~94%)" />
                  <SegmentedControlItem value="comfortable" label="Comfortable (~87%)" />
                  <SegmentedControlItem value="light" label="Light (~75%)" />
                </SegmentedControl>
              </VStack>
            </div>

            <div className="radan-divider" />

            <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 12 }}>
              <Switch
                label="Expert Mode (override mode, batch size, TriKV budget, KV dtype, weights)"
                value={expertMode}
                onChange={(checked) => {
                  if (checked && planData) setExpertConfig(planData.config);
                  setExpertMode(checked);
                }}
                size="sm"
              />
              {planData?.recommended.reasons.length ? (
                <Text type="supporting" color="secondary">
                  {planData.recommended.reasons[0]}
                </Text>
              ) : null}
            </HStack>

            {expertMode && effectiveCfg ? (
              <Card padding={5} variant="muted">
              <div className="radan-grid-2">
                <Selector
                  label="Serving Mode"
                  options={[
                    { value: "single", label: "single (MTP + CUDA Graphs)" },
                    { value: "tri", label: "tri (TriAttention Evicting KV)" },
                    { value: "boxed", label: "boxed (Lossless Exact KV)" },
                  ]}
                  value={effectiveCfg.mode}
                  onChange={(val) => setExpertConfig({ ...effectiveCfg, mode: (val as ServingMode) || "single" })}
                />
                <TextInput
                  label="Batch Size"
                  value={String(effectiveCfg.batch_size)}
                  onChange={(val) =>
                    setExpertConfig({ ...effectiveCfg, batch_size: Math.max(1, Number.parseInt(val, 10) || 1) })
                  }
                />
                <TextInput
                  label="TriKV Budget (tokens)"
                  value={String(effectiveCfg.tri_budget)}
                  onChange={(val) =>
                    setExpertConfig({ ...effectiveCfg, tri_budget: Math.max(128, Number.parseInt(val, 10) || 1024) })
                  }
                />
                <Selector
                  label="KV Mode"
                  options={[
                    { value: "auto", label: "auto" },
                    { value: "bf16", label: "bf16" },
                    { value: "fp16", label: "fp16" },
                    { value: "int8", label: "int8" },
                  ]}
                  value={effectiveCfg.kv_mode}
                  onChange={(val) => setExpertConfig({ ...effectiveCfg, kv_mode: val || "auto" })}
                />
                <Selector
                  label="Draft Mode"
                  options={[
                    { value: "auto", label: "auto (use MTP when single)" },
                    { value: "none", label: "none" },
                  ]}
                  value={effectiveCfg.draft}
                  onChange={(val) => setExpertConfig({ ...effectiveCfg, draft: val || "auto" })}
                />
                <Selector
                  label="Weight Quant"
                  options={[
                    { value: "auto", label: "auto" },
                    { value: "q4", label: "q4" },
                    { value: "fp8", label: "fp8" },
                    { value: "bf16", label: "bf16" },
                  ]}
                  value={effectiveCfg.weights}
                  onChange={(val) => setExpertConfig({ ...effectiveCfg, weights: val || "auto" })}
                />
              </div>
              </Card>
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
                <div style={{ width: `${wPct}%`, background: "#2563eb" }} title={`Weights ${mem.weights_vram_gb} GB`} />
                <div style={{ width: `${dPct}%`, background: "#7c3aed" }} title={`Drafter ${mem.drafter_vram_gb} GB`} />
                <div style={{ width: `${kPct}%`, background: "#059669" }} title={`KV Cache ${mem.kv_vram_gb} GB`} />
                <div style={{ width: `${oPct}%`, background: "#64748b" }} title={`Workspace ${mem.overhead_vram_gb} GB`} />
                <div className="radan-seg-ceil" style={{ left: `${ceilPct}%` }} title={`VRAM Ceiling ${mem.vram_ceiling_gb} GB`} />
              </div>

              <HStack gap={4} style={{ flexWrap: "wrap" }}>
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
                      onClick={() => {
                        setExpertMode(true);
                        setExpertConfig({ ...effectiveCfg, ...planData.plan.fit.recommended_fix });
                      }}
                    />
                  ) : undefined
                }
              />

              <div className="radan-divider" />

              <HStack gap={4} justify="between" style={{ flexWrap: "wrap", paddingTop: 4 }}>
                <HStack gap={3} style={{ flexWrap: "wrap" }}>
                  <Button
                    label={actionBusy || (status?.state === "ready" ? "Hot-Swap / Load Config" : "Start Serving Model")}
                    variant="primary"
                    icon={<Play size={14} />}
                    isLoading={Boolean(actionBusy)}
                    isDisabled={!selectedModel || Boolean(actionBusy)}
                    onClick={() => void handleLoadModel()}
                  />
                  {status?.state === "ready" ? (
                    <>
                      <Button
                        label="Quick Benchmark (24t)"
                        variant="secondary"
                        icon={<Gauge size={14} />}
                        isDisabled={Boolean(actionBusy)}
                        onClick={() => void handleQuickBench()}
                      />
                      <Button
                        label="Unload"
                        variant="destructive"
                        icon={<Square size={14} />}
                        isDisabled={Boolean(actionBusy)}
                        onClick={() => void handleUnload()}
                      />
                    </>
                  ) : null}
                </HStack>

                <HStack gap={2} align="center">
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
                      setExpertMode(true);
                      setExpertConfig(p.config);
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
