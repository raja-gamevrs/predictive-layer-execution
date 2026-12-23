import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ChevronLeft,
  ChevronRight,
  Copy,
  Cpu,
  Eye,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Zap,
} from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Banner } from "@astryxdesign/core/Banner";
import { Button } from "@astryxdesign/core/Button";
import { Card } from "@astryxdesign/core/Card";
import { ChatComposer, ChatComposerDrawer } from "@astryxdesign/core/Chat";
import { Collapsible } from "@astryxdesign/core/Collapsible";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { Markdown } from "@astryxdesign/core/Markdown";
import { Selector } from "@astryxdesign/core/Selector";
import { StatusDot } from "@astryxdesign/core/StatusDot";
import { Text, Heading } from "@astryxdesign/core/Text";
import { TextArea } from "@astryxdesign/core/TextArea";
import { TextInput } from "@astryxdesign/core/TextInput";
import type {
  ChatMessageItem,
  ChatTelemetry,
  ChatThread,
  GlobalSettings,
  MaxTokensPreset,
  ServerStatus,
} from "../types";
import { formatTokenPresetLabel, resolveTokenPreset } from "../types";
import { splitThinking, streamChatCompletion } from "../lib/stream";
import { extractArtifacts } from "../components/PreviewPane";
import { LoadProgressCard } from "../components/LoadProgressCard";

export interface ChatSettings {
  temperature: string;
  topP: string;
  repetitionPenalty: string;
  presencePenalty: string;
  maxThinkingTokens: string;
  loopGuard: boolean;
  maxTokensPreset: MaxTokensPreset;
  reasoningEffort: "low" | "medium" | "high" | "off";
  systemPrompt: string;
}

interface ChatViewProps {
  apiKey: string;
  status: ServerStatus | null;
  thread: ChatThread;
  onUpdateMessages: (messages: ChatMessageItem[]) => void;
  onGoToModels: () => void;
  onOpenPreview: (artifactId?: string) => void;
  settings: ChatSettings;
  onChangeSettings: (next: ChatSettings) => void;
  globalSettings: GlobalSettings;
}

function TelemetryInline({ t, streaming }: { t?: ChatTelemetry; streaming?: boolean }) {
  const tps = t?.tokens_per_s ?? t?.live_tps;
  const ttft = t?.ttft_s;
  const toks = t?.completion_tokens;
  const accept = t?.accept_rate;
  const dec = t?.decode_s ?? t?.elapsed_s;
  const acceptPct = accept !== null && accept !== undefined ? Math.round(accept * 100) : null;
  const acceptVariant =
    acceptPct === null ? "neutral" : acceptPct >= 60 ? "green" : acceptPct >= 35 ? "yellow" : "orange";

  return (
    <div className="radan-telemetry-pills" data-testid="chat-telemetry-bar">
      <Badge
        variant={tps && tps >= 60 ? "green" : tps && tps >= 25 ? "info" : "neutral"}
        label={
          <span>
            {tps && tps > 0 ? `${tps.toFixed(1)} tok/s` : streaming ? "measuring tok/s..." : "— tok/s"}
            {streaming ? <span className="radan-stream-dot" /> : null}
          </span>
        }
      />
      <Badge variant="neutral" label={`TTFT ${ttft !== undefined ? `${ttft.toFixed(3)}s` : "—"}`} />
      <Badge variant="neutral" label={`${toks ?? 0} toks`} />
      {acceptPct !== null ? <Badge variant={acceptVariant} label={`MTP ${acceptPct}%`} /> : null}
      {(t?.prefix_hit_tokens ?? 0) > 0 ? (
        <Badge variant="teal" label={`Prefix +${t?.prefix_hit_tokens} toks`} />
      ) : null}
      {(t?.lookup_accepted ?? 0) > 0 ? (
        <Badge variant="info" label={`Lookup +${t?.lookup_accepted}`} />
      ) : null}
      {t?.recovery_action ? (
        <Badge
          variant={t.recovery_action.includes("abort") ? "orange" : "info"}
          label={
            t.recovery_action === "closed_thinking_loop" || t.recovery_action === "thinking_budget_closed"
              ? "Thinking closed"
              : t.recovery_action === "context_trimmed"
              ? `Context trimmed${t.context_trimmed_turns ? ` (-${t.context_trimmed_turns})` : ""}`
              : t.recovery_action === "gibberish_aborted"
              ? "Gibberish stopped"
              : "Loop stopped"
          }
        />
      ) : null}
      {dec !== undefined ? <Badge variant="neutral" label={`Decode ${dec.toFixed(2)}s`} /> : null}
      {t?.mode ? (
        <Badge
          variant="purple"
          label={`${t.mode}${t.slot !== null && t.slot !== undefined ? ` · slot ${t.slot}` : ""}`}
        />
      ) : null}
      {t?.vram_used_gb !== undefined && t.vram_used_gb > 0 ? (
        <Badge variant="neutral" label={`VRAM ${t.vram_used_gb.toFixed(1)} GB`} />
      ) : null}
    </div>
  );
}

const STARTER_PROMPTS = [
  "Write a lock-free ring buffer in C++20 with cache-line alignment.",
  "Build a single-file interactive HTML/JS GPU roofline visualizer with sliders.",
  "Explain how multi-token prediction and KV-cache eviction trade off latency vs throughput.",
];

export function ChatView({
  apiKey,
  status,
  thread,
  onUpdateMessages,
  onGoToModels,
  onOpenPreview,
  settings,
  onChangeSettings,
  globalSettings,
}: ChatViewProps) {
  const [input, setInput] = useState("");
  const [showDrawer, setShowDrawer] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [queuedPrompt, setQueuedPrompt] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [activeTurnId, setActiveTurnId] = useState<string>("");
  const [showAllTurns, setShowAllTurns] = useState(false);
  const [pageIndex, setPageIndex] = useState(0);
  const [isScrolledUp, setIsScrolledUp] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const turnRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const autoFollowRef = useRef<boolean>(true);
  const programmaticScrollRef = useRef<boolean>(false);

  const isLoadingModel = status?.state === "loading";
  const isReady = status?.state === "ready" && Boolean(status?.model_id);
  const resolvedMaxTokens = resolveTokenPreset(
    settings.maxTokensPreset,
    globalSettings.unlimitedCeiling
  );
  const ceilingTag =
    globalSettings.unlimitedCeiling >= 1048576 ? "Unlimited (1M)" : "Unlimited (256K)";

  const maxTokensOptions = useMemo(
    () => [
      { value: "4k", label: "Max: 4K" },
      { value: "32k", label: "Max: 32K" },
      { value: "128k", label: "Max: 128K" },
      { value: "unlimited", label: `Max: ${ceilingTag}` },
    ],
    [ceilingTag]
  );

  const reasoningOptions = useMemo(
    () => [
      { value: "low", label: "Thinking: Low" },
      { value: "medium", label: "Thinking: Medium" },
      { value: "high", label: "Thinking: High" },
      { value: "off", label: "Thinking: Off" },
    ],
    []
  );

  // Pair messages into logical turns for pagination and left-rail navigation
  const turns = useMemo(() => {
    const grouped: Array<{ id: string; user?: ChatMessageItem; assistant?: ChatMessageItem }> = [];
    let i = 0;
    while (i < thread.messages.length) {
      const cur = thread.messages[i];
      if (cur.role === "user") {
        const next = thread.messages[i + 1];
        if (next && next.role === "assistant") {
          grouped.push({ id: cur.id, user: cur, assistant: next });
          i += 2;
        } else {
          grouped.push({ id: cur.id, user: cur });
          i += 1;
        }
      } else {
        grouped.push({ id: cur.id, assistant: cur });
        i += 1;
      }
    }
    return grouped;
  }, [thread.messages]);

  const turnsPerPage =
    globalSettings.turnsPerPage > 0 ? globalSettings.turnsPerPage : turns.length || 1;
  const totalPages = Math.max(1, Math.ceil(turns.length / turnsPerPage));
  const clampedPage = Math.min(pageIndex, totalPages - 1);

  const visibleTurns = useMemo(() => {
    if (showAllTurns || globalSettings.turnsPerPage <= 0 || turns.length <= turnsPerPage) {
      return turns;
    }
    const start = clampedPage * turnsPerPage;
    return turns.slice(start, start + turnsPerPage);
  }, [turns, showAllTurns, globalSettings.turnsPerPage, turnsPerPage, clampedPage]);

  const lastMsg = thread.messages[thread.messages.length - 1];
  const scrollKey = `${thread.id}:${thread.messages.length}:${lastMsg?.content.length ?? 0}`;

  useEffect(() => {
    setPageIndex(Math.max(0, totalPages - 1));
  }, [thread.id, totalPages]);

  useEffect(() => {
    const vp = viewportRef.current;
    if (!vp || !autoFollowRef.current) return;
    programmaticScrollRef.current = true;
    vp.scrollTop = vp.scrollHeight;
    requestAnimationFrame(() => {
      programmaticScrollRef.current = false;
    });
  }, [scrollKey, isStreaming]);

  useEffect(() => {
    if (isReady && !isStreaming && queuedPrompt) {
      const nextPrompt = queuedPrompt;
      setQueuedPrompt(null);
      void sendPrompt(nextPrompt);
    }
  }, [isReady, isStreaming, queuedPrompt]);

  const handleViewportScroll = () => {
    const vp = viewportRef.current;
    if (!vp) return;
    const distBottom = vp.scrollHeight - vp.scrollTop - vp.clientHeight;
    if (!programmaticScrollRef.current) {
      if (distBottom > 80) {
        autoFollowRef.current = false;
        setIsScrolledUp(true);
      } else if (distBottom <= 40) {
        autoFollowRef.current = true;
        setIsScrolledUp(false);
      }
    }

    const anchor = vp.getBoundingClientRect().top + vp.clientHeight * 0.35;
    let bestId = "";
    let bestDist = Infinity;
    for (const t of visibleTurns) {
      const node = turnRefs.current[t.id];
      if (!node) continue;
      const d = Math.abs(node.getBoundingClientRect().top - anchor);
      if (d < bestDist) {
        bestDist = d;
        bestId = t.id;
      }
    }
    if (bestId) setActiveTurnId(bestId);
  };

  const scrollToBottom = () => {
    const vp = viewportRef.current;
    if (!vp) return;
    autoFollowRef.current = true;
    setIsScrolledUp(false);
    vp.scrollTo({ top: vp.scrollHeight, behavior: "smooth" });
  };

  const scrollToTurn = (id: string) => {
    const node = turnRefs.current[id];
    if (node) {
      autoFollowRef.current = false;
      node.scrollIntoView({ behavior: "smooth", block: "start" });
      setActiveTurnId(id);
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
    abortRef.current = null;
  };

  const sendPrompt = async (promptText: string, baseMessages?: ChatMessageItem[]) => {
    const clean = promptText.trim();
    if (!clean || isStreaming) return;
    if (!isReady) {
      if (isLoadingModel) {
        setQueuedPrompt(clean);
        setInput("");
        setErrorMsg(null);
      } else {
        setErrorMsg("No model is currently loaded. Open Models & Setup to load a checkpoint.");
      }
      return;
    }

    setErrorMsg(null);
    autoFollowRef.current = true;
    setIsScrolledUp(false);
    const nowTime = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const userMsg: ChatMessageItem = {
      id: `u_${Date.now()}`,
      role: "user",
      content: clean,
      createdAt: nowTime,
    };
    const asstId = `a_${Date.now() + 1}`;
    const placeholderAsst: ChatMessageItem = {
      id: asstId,
      role: "assistant",
      content: "",
      model: status?.model_id ?? "radan-model",
      streaming: true,
      telemetry: {
        mode: status?.mode,
        vram_used_gb: status?.vram?.used_gb,
      },
      createdAt: nowTime,
    };

    const historyMessages = baseMessages ? [...baseMessages, userMsg] : [...thread.messages, userMsg];
    onUpdateMessages([...historyMessages, placeholderAsst]);
    setInput("");
    setIsStreaming(true);

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    const apiMsgs: Array<{ role: string; content: string }> = [];
    if (settings.systemPrompt.trim()) {
      apiMsgs.push({ role: "system", content: settings.systemPrompt.trim() });
    }
    for (const m of historyMessages) {
      const cleaned =
        m.role === "assistant" ? splitThinking(m.content).answer || m.content : m.content;
      apiMsgs.push({ role: m.role, content: cleaned });
    }

    const temp = Math.max(0, Number.parseFloat(settings.temperature) || 0);
    const topP = Math.min(1, Math.max(0, Number.parseFloat(settings.topP) || 1));
    const repPen = Math.max(0.5, Number.parseFloat(settings.repetitionPenalty) || 1.0);
    const presPen = Number.parseFloat(settings.presencePenalty) || 0.0;
    const maxThink = Math.max(0, Number.parseInt(settings.maxThinkingTokens, 10) || 0);
    let latestContent = "";
    let latestTelemetry: ChatTelemetry = { ...placeholderAsst.telemetry };
    let streamDone = false;

    try {
      const finalRes = await streamChatCompletion(
        apiKey,
        {
          model: status?.model_id || "default",
          messages: apiMsgs,
          temperature: temp,
          top_p: topP,
          repetition_penalty: repPen,
          presence_penalty: presPen,
          max_thinking_tokens: maxThink,
          loop_guard: settings.loopGuard,
          max_tokens: resolvedMaxTokens,
          reasoning_effort: settings.reasoningEffort,
          stream: true,
        },
        ctrl.signal,
        {
          onFrame: (content, telemetry) => {
            if (streamDone) return;
            latestContent = content;
            latestTelemetry = {
              ...telemetry,
              mode: telemetry.mode ?? status?.mode,
              vram_used_gb: telemetry.vram_used_gb ?? status?.vram?.used_gb,
            };
            onUpdateMessages([
              ...historyMessages,
              {
                ...placeholderAsst,
                content,
                telemetry: latestTelemetry,
                streaming: true,
              },
            ]);
          },
        }
      );

      streamDone = true;
      onUpdateMessages([
        ...historyMessages,
        {
          ...placeholderAsst,
          content: finalRes.content,
          telemetry: {
            ...finalRes.telemetry,
            mode: finalRes.telemetry.mode ?? status?.mode,
            vram_used_gb: finalRes.telemetry.vram_used_gb ?? status?.vram?.used_gb,
          },
          streaming: false,
        },
      ]);
    } catch (err) {
      streamDone = true;
      if ((err as Error)?.name === "AbortError") {
        onUpdateMessages([
          ...historyMessages,
          {
            ...placeholderAsst,
            content: latestContent || "_Generation stopped._",
            telemetry: latestTelemetry,
            streaming: false,
          },
        ]);
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        setErrorMsg(msg);
        onUpdateMessages([
          ...historyMessages,
          {
            ...placeholderAsst,
            content: latestContent ? `${latestContent}\n\n> _Error: ${msg}_` : `Request error: ${msg}`,
            telemetry: latestTelemetry,
            streaming: false,
          },
        ]);
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  };

  const drawerContent = showDrawer ? (
    <ChatComposerDrawer>
      <VStack gap={3} style={{ padding: "6px 2px" }}>
        <HStack gap={2} style={{ flexWrap: "wrap" }}>
          <div style={{ flex: "1 1 90px", minWidth: 90 }}>
            <TextInput
              label="Temperature"
              value={settings.temperature}
              onChange={(val) => onChangeSettings({ ...settings, temperature: val })}
              placeholder="0.0"
            />
          </div>
          <div style={{ flex: "1 1 80px", minWidth: 80 }}>
            <TextInput
              label="Top-P"
              value={settings.topP}
              onChange={(val) => onChangeSettings({ ...settings, topP: val })}
              placeholder="0.95"
            />
          </div>
          <div style={{ flex: "1 1 95px", minWidth: 95 }}>
            <TextInput
              label="Rep. Penalty"
              value={settings.repetitionPenalty}
              onChange={(val) => onChangeSettings({ ...settings, repetitionPenalty: val })}
              placeholder="1.0"
            />
          </div>
          <div style={{ flex: "1 1 95px", minWidth: 95 }}>
            <TextInput
              label="Presence Pen."
              value={settings.presencePenalty}
              onChange={(val) => onChangeSettings({ ...settings, presencePenalty: val })}
              placeholder="0.0"
            />
          </div>
          <div style={{ flex: "1 1 115px", minWidth: 115 }}>
            <TextInput
              label="Think Cap (toks)"
              value={settings.maxThinkingTokens}
              onChange={(val) => onChangeSettings({ ...settings, maxThinkingTokens: val })}
              placeholder="0 (off)"
            />
          </div>
        </HStack>
        <HStack gap={2} align="center" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
          <Text type="supporting" color="secondary">
            Loop &amp; gibberish watchdog auto-closes stuck thinking and stops repetition loops.
          </Text>
          <Button
            label={settings.loopGuard ? "Loop Guard: ON" : "Loop Guard: OFF"}
            size="sm"
            variant={settings.loopGuard ? "primary" : "secondary"}
            icon={<ShieldCheck size={14} />}
            onClick={() => onChangeSettings({ ...settings, loopGuard: !settings.loopGuard })}
          />
        </HStack>
        <TextArea
          label="System Prompt"
          value={settings.systemPrompt}
          onChange={(val) => onChangeSettings({ ...settings, systemPrompt: val })}
          placeholder="Optional system instruction prepended to every turn..."
          rows={2}
        />
      </VStack>
    </ChatComposerDrawer>
  ) : undefined;

  return (
    <div className="radan-chat-shell">
      {isLoadingModel && status ? (
        <div className="radan-loading-strip" data-testid="chat-loading-indicator">
          <div className="radan-loading-inner">
            <LoadProgressCard status={status} compact />
          </div>
        </div>
      ) : null}

      {visibleTurns.length > 1 ? (
        <div className="radan-turn-rail" aria-label="Conversation turns">
          {visibleTurns.map((t, i) => (
            <button
              key={t.id}
              type="button"
              title={`Jump to turn ${i + 1}: ${t.user?.content.slice(0, 48) || "Response"}`}
              className={`radan-rail-tick${
                (activeTurnId || visibleTurns[visibleTurns.length - 1]?.id) === t.id ? " active" : ""
              }`}
              onClick={() => scrollToTurn(t.id)}
            />
          ))}
        </div>
      ) : null}

      <div ref={viewportRef} className="radan-chat-viewport" onScroll={handleViewportScroll}>
        {turns.length > turnsPerPage && globalSettings.turnsPerPage > 0 ? (
          <div className="radan-pagination-bar">
            <Text type="supporting">
              {showAllTurns
                ? `Showing all ${turns.length} turns`
                : `Page ${clampedPage + 1} of ${totalPages} (${turns.length} turns)`}
            </Text>
            <HStack gap={2} align="center">
              {!showAllTurns ? (
                <>
                  <Button
                    label="Prev"
                    size="sm"
                    variant="secondary"
                    icon={<ChevronLeft size={14} />}
                    isDisabled={clampedPage === 0}
                    onClick={() => setPageIndex((p) => Math.max(0, p - 1))}
                  />
                  <Button
                    label="Next"
                    size="sm"
                    variant="secondary"
                    icon={<ChevronRight size={14} />}
                    isDisabled={clampedPage >= totalPages - 1}
                    onClick={() => setPageIndex((p) => Math.min(totalPages - 1, p + 1))}
                  />
                </>
              ) : null}
              <Button
                label={showAllTurns ? `Paginate (${turnsPerPage})` : "Show All"}
                size="sm"
                variant="ghost"
                onClick={() => setShowAllTurns((v) => !v)}
              />
            </HStack>
          </div>
        ) : null}

        {thread.messages.length === 0 ? (
          <div className="radan-chat-column" style={{ marginTop: 28 }}>
            <VStack gap={2}>
              <HStack gap={2} align="center">
                <Sparkles size={20} />
                <Heading level={2}>Radan Studio Chat</Heading>
              </HStack>
              <Text color="secondary">
                Editorial streaming responses,{" "}
                {formatTokenPresetLabel(settings.maxTokensPreset, globalSettings.unlimitedCeiling)}{" "}
                output budget, live telemetry, and side-by-side Preview.
              </Text>
            </VStack>

            {!isReady ? (
              <Banner
                status={status?.state === "loading" ? "info" : "warning"}
                title={
                  status?.state === "loading"
                    ? `Loading ${status.model_id || "model"} (warming Triton kernels & CUDA graphs)...`
                    : "No model loaded on runtime"
                }
                description={
                  status?.state === "loading"
                    ? "Warmup compiles CUDA kernels at load time so first chat tokens stay fast."
                    : "Select a checkpoint and optimization goal in Models & Setup."
                }
                endContent={
                  status?.state !== "loading" ? (
                    <Button label="Open Models & Setup" variant="primary" size="sm" onClick={onGoToModels} />
                  ) : undefined
                }
              />
            ) : (
              <Card padding={5} elevation="low">
                <VStack gap={4}>
                  <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 10 }}>
                    <HStack gap={2} align="center">
                      <StatusDot variant="success" label="Ready" isPulsing />
                      <Text weight="semibold">{status?.model_id}</Text>
                    </HStack>
                    <HStack gap={2} style={{ flexWrap: "wrap" }}>
                      <Badge variant="info" label={`mode: ${status?.mode}`} />
                      <Badge variant="neutral" label={`ctx: ${status?.max_context}`} />
                      <Badge
                        variant="neutral"
                        label={`VRAM: ${status?.vram.used_gb.toFixed(1)}/${status?.vram.total_gb.toFixed(0)} GB`}
                      />
                    </HStack>
                  </HStack>
                  <div className="radan-divider" />
                  <VStack gap={2}>
                    {STARTER_PROMPTS.map((p, idx) => (
                      <button
                        key={idx}
                        type="button"
                        className="radan-starter-btn"
                        onClick={() => void sendPrompt(p)}
                      >
                        {p}
                      </button>
                    ))}
                  </VStack>
                </VStack>
              </Card>
            )}
          </div>
        ) : (
          <div className="radan-chat-column">
            {visibleTurns.map((turn) => {
              const userMsg = turn.user;
              const asstMsg = turn.assistant;
              const asstArtifacts = asstMsg ? extractArtifacts([asstMsg]) : [];
              const firstCodeArtifact =
                asstArtifacts.find((a) => a.language !== "markdown") || asstArtifacts[0];

              return (
                <div
                  key={turn.id}
                  ref={(el) => {
                    turnRefs.current[turn.id] = el;
                  }}
                  style={{ display: "flex", flexDirection: "column", gap: 20 }}
                >
                  {userMsg ? (
                    <div className="radan-user-bubble">
                      <Text>{userMsg.content}</Text>
                    </div>
                  ) : null}

                  {asstMsg ? (
                    (() => {
                      const { thinking, answer, isThinkingOpen } = splitThinking(asstMsg.content);
                      return (
                        <div className="radan-asst-msg">
                          <div className="radan-asst-header">
                            <HStack gap={2} align="center" style={{ flexWrap: "wrap", minWidth: 0 }}>
                              <Text type="label" weight="semibold" style={{ wordBreak: "break-word" }}>
                                {asstMsg.model || "Radan"}
                              </Text>
                              {asstMsg.createdAt ? (
                                <Text type="supporting" color="secondary">
                                  {asstMsg.createdAt}
                                </Text>
                              ) : null}
                              {asstMsg.streaming ? <Badge variant="info" label="streaming" /> : null}
                            </HStack>

                            {!asstMsg.streaming && firstCodeArtifact ? (
                              <Button
                                label="Preview"
                                size="sm"
                                variant="secondary"
                                icon={<Eye size={13} />}
                                onClick={() => onOpenPreview(firstCodeArtifact.id)}
                              />
                            ) : null}
                          </div>

                          {thinking ? (
                            <Collapsible
                              defaultIsOpen={Boolean(isThinkingOpen && asstMsg.streaming)}
                              trigger={
                                <HStack gap={2} align="center">
                                  <Cpu size={14} />
                                  <Text type="label">
                                    {isThinkingOpen && asstMsg.streaming
                                      ? "Thought process (streaming...)"
                                      : `Thought process (${thinking.length} chars)`}
                                  </Text>
                                </HStack>
                              }
                            >
                              <Card padding={4} variant="muted">
                                <div className="radan-prose">
                                  <Markdown density="compact">{thinking}</Markdown>
                                </div>
                              </Card>
                            </Collapsible>
                          ) : null}

                          <div className="radan-prose">
                            {answer ? (
                              <Markdown density="default">{answer}</Markdown>
                            ) : asstMsg.streaming && !thinking ? (
                              <HStack gap={2} align="center">
                                <Zap size={14} />
                                <Text color="secondary">Prefilling / waiting for first token...</Text>
                              </HStack>
                            ) : null}
                          </div>

                          <div className="radan-telemetry-inline">
                            <TelemetryInline t={asstMsg.telemetry} streaming={asstMsg.streaming} />
                            <div className="radan-asst-actions">
                              {!asstMsg.streaming && asstMsg.id === lastMsg?.id && !isStreaming ? (
                                <Button
                                  label="Retry"
                                  size="sm"
                                  variant="ghost"
                                  icon={<RotateCcw size={13} />}
                                  onClick={() => {
                                    const idx = thread.messages.findIndex((m) => m.id === asstMsg.id);
                                    if (idx <= 0) return;
                                    const prevUser = thread.messages[idx - 1];
                                    if (prevUser?.role !== "user") return;
                                    void sendPrompt(prevUser.content, thread.messages.slice(0, idx - 1));
                                  }}
                                />
                              ) : null}
                              <Button
                                label="Copy"
                                size="sm"
                                variant="ghost"
                                icon={<Copy size={13} />}
                                onClick={() =>
                                  void navigator.clipboard?.writeText(answer || asstMsg.content)
                                }
                              />
                            </div>
                          </div>
                        </div>
                      );
                    })()
                  ) : null}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {isScrolledUp ? (
        <div className="radan-scroll-bottom-btn">
          <Button
            label="Jump to latest"
            size="sm"
            variant="secondary"
            icon={<ArrowDown size={13} />}
            onClick={scrollToBottom}
          />
        </div>
      ) : null}

      <div className="radan-composer-wrap">
        <VStack gap={2}>
          {errorMsg ? <Banner status="error" title="Inference Error" description={errorMsg} /> : null}
          {queuedPrompt ? (
            <Banner
              status="info"
              title="Prompt queued — will send automatically when model finishes loading"
              description={queuedPrompt}
              endContent={
                <HStack gap={2}>
                  <Button
                    label="Edit"
                    size="sm"
                    variant="secondary"
                    onClick={() => {
                      setInput(queuedPrompt);
                      setQueuedPrompt(null);
                    }}
                  />
                  <Button label="Cancel" size="sm" variant="ghost" onClick={() => setQueuedPrompt(null)} />
                </HStack>
              }
            />
          ) : null}
          <ChatComposer
            value={input}
            onChange={setInput}
            onSubmit={(val) => void sendPrompt(val)}
            onStop={handleStop}
            isStopShown={isStreaming}
              headerContext={
              isLoadingModel ? (
                <HStack gap={2} align="center">
                  <StatusDot variant="warning" label="Loading" isPulsing />
                  <Text type="supporting" color="secondary">
                    {`Loading ${status?.load_progress?.target_model || status?.model_id || "model"} (${status?.load_progress?.percent ?? 0}%) — type freely & submit to queue`}
                  </Text>
                </HStack>
              ) : undefined
            }
            placeholder={
              isReady
                ? "Ask anything..."
                : isLoadingModel
                ? "Draft while loading (submit to queue)..."
                : "Load a model in Models & Setup..."
            }
            drawer={drawerContent}
            footerActions={
              <HStack gap={2} align="center" style={{ flexWrap: "wrap", minWidth: 0 }}>
                <Button
                  label="Parameters"
                  size="sm"
                  variant={showDrawer ? "primary" : "ghost"}
                  icon={<SlidersHorizontal size={14} />}
                  onClick={() => setShowDrawer((v) => !v)}
                />
                <Selector
                  data-testid="composer-max-tokens"
                  label="Max output tokens"
                  isLabelHidden
                  size="sm"
                  variant="secondary"
                  placement="above"
                  options={maxTokensOptions}
                  value={settings.maxTokensPreset}
                  onChange={(val) =>
                    onChangeSettings({
                      ...settings,
                      maxTokensPreset: (val as MaxTokensPreset) || "32k",
                    })
                  }
                />
                <Selector
                  label="Reasoning effort"
                  isLabelHidden
                  size="sm"
                  variant="secondary"
                  placement="above"
                  options={reasoningOptions}
                  value={settings.reasoningEffort}
                  onChange={(val) =>
                    onChangeSettings({
                      ...settings,
                      reasoningEffort: (val as ChatSettings["reasoningEffort"]) || "low",
                    })
                  }
                />
              </HStack>
            }
          />
        </VStack>
      </div>
    </div>
  );
}
