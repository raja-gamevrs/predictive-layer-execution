import { useState } from "react";
import { Play, Layers } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Banner } from "@astryxdesign/core/Banner";
import { Button } from "@astryxdesign/core/Button";
import { Card } from "@astryxdesign/core/Card";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { Markdown } from "@astryxdesign/core/Markdown";
import { Text, Heading } from "@astryxdesign/core/Text";
import { TextArea } from "@astryxdesign/core/TextArea";
import { TextInput } from "@astryxdesign/core/TextInput";
import type { ChatTelemetry, ServerStatus } from "../types";
import { splitThinking, streamChatCompletion } from "../lib/stream";

interface BatchLabViewProps {
  apiKey: string;
  status: ServerStatus | null;
}

interface BatchResultCard {
  index: number;
  prompt: string;
  content: string;
  telemetry: ChatTelemetry;
  streaming: boolean;
  error?: string;
}

const DEFAULT_PROMPTS = [
  "Give 3 crisp tips to cut GPU inference tail latency.",
  "Write a Python binary search with overflow-safe midpoint.",
  "Summarize KV cache eviction vs lossless paged KV in two sentences.",
  "List 4 common causes of cold-start TTFT stalls in Triton kernels.",
].join("\n");

export function BatchLabView({ apiKey, status }: BatchLabViewProps) {
  const [promptsText, setPromptsText] = useState(DEFAULT_PROMPTS);
  const [maxTokens, setMaxTokens] = useState("128");
  const [running, setRunning] = useState(false);
  const [results, setResults] = useState<BatchResultCard[]>([]);
  const [aggWallS, setAggWallS] = useState<number>(0);

  const isReady = status?.state === "ready" && Boolean(status?.model_id);

  const handleRunBatch = async () => {
    const prompts = promptsText
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    if (prompts.length === 0 || running || !isReady) return;

    const initial: BatchResultCard[] = prompts.map((p, index) => ({
      index,
      prompt: p,
      content: "",
      telemetry: {},
      streaming: true,
    }));
    setResults(initial);
    setRunning(true);
    const t0 = performance.now();
    const ctrl = new AbortController();

    await Promise.all(
      prompts.map(async (prompt, idx) => {
        try {
          const fin = await streamChatCompletion(
            apiKey,
            {
              model: status?.model_id || "default",
              messages: [{ role: "user", content: prompt }],
              temperature: 0,
              max_tokens: Math.max(16, Number.parseInt(maxTokens, 10) || 128),
              reasoning_effort: "low",
              stream: true,
            },
            ctrl.signal,
            {
              onFrame: (content, telemetry) => {
                setResults((prev) =>
                  prev.map((item) =>
                    item.index === idx ? { ...item, content, telemetry, streaming: true } : item
                  )
                );
              },
            }
          );
          setResults((prev) =>
            prev.map((item) =>
              item.index === idx
                ? { ...item, content: fin.content, telemetry: fin.telemetry, streaming: false }
                : item
            )
          );
        } catch (err) {
          setResults((prev) =>
            prev.map((item) =>
              item.index === idx
                ? { ...item, error: err instanceof Error ? err.message : String(err), streaming: false }
                : item
            )
          );
        }
      })
    );

    setAggWallS((performance.now() - t0) / 1000);
    setRunning(false);
  };

  const totalToks = results.reduce((sum, r) => sum + (r.telemetry.completion_tokens || 0), 0);
  const aggTps = aggWallS > 0 && totalToks > 0 ? totalToks / aggWallS : 0;

  return (
    <VStack gap={8}>
      <div className="radan-page-header">
        <VStack gap={2}>
          <Heading level={2}>Parallel Batch Lab</Heading>
          <Text color="secondary">
            Launch concurrent `/v1/chat/completions` streams side by side to measure real aggregate throughput and per-stream latency.
          </Text>
        </VStack>
      </div>

      {!isReady ? (
        <Banner status="warning" title="Load a model first" description="Parallel Batch Lab requires a loaded active runtime." />
      ) : null}

      <Card padding={6} elevation="low">
        <VStack gap={5}>
          <TextArea
            label="Prompts (one per line)"
            value={promptsText}
            onChange={setPromptsText}
            rows={5}
            placeholder="Enter 1 prompt per line..."
          />
          <div className="radan-divider" />
          <HStack justify="between" align="end" style={{ flexWrap: "wrap", gap: 16 }}>
            <TextInput label="Max Tokens / Stream" value={maxTokens} onChange={setMaxTokens} />
            <HStack gap={3} align="center" style={{ flexWrap: "wrap" }}>
              {aggTps > 0 ? (
                <Badge variant="green" label={`Measured Aggregate: ${aggTps.toFixed(1)} tok/s (${totalToks} toks in ${aggWallS.toFixed(2)}s)`} />
              ) : null}
              <Button
                label={running ? "Running Batch..." : "Run Parallel Batch"}
                variant="primary"
                icon={running ? <Layers size={14} /> : <Play size={14} />}
                isLoading={running}
                isDisabled={!isReady || running}
                onClick={() => void handleRunBatch()}
              />
            </HStack>
          </HStack>
        </VStack>
      </Card>

      {results.length > 0 ? (
        <div className="radan-grid-2">
          {results.map((r) => {
            const { answer } = splitThinking(r.content);
            const tps = r.telemetry.tokens_per_s ?? r.telemetry.live_tps ?? 0;
            return (
              <Card key={r.index} padding={5} elevation="low">
                <VStack gap={3}>
                  <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 8 }}>
                    <Text weight="semibold">Stream #{r.index + 1}</Text>
                    <HStack gap={2} style={{ flexWrap: "wrap" }}>
                      <Badge variant={tps >= 40 ? "green" : "info"} label={`${tps.toFixed(1)} tok/s`} />
                      {r.telemetry.ttft_s !== undefined ? (
                        <Badge variant="neutral" label={`TTFT ${r.telemetry.ttft_s.toFixed(2)}s`} />
                      ) : null}
                      {r.telemetry.completion_tokens !== undefined ? (
                        <Badge variant="neutral" label={`${r.telemetry.completion_tokens}t`} />
                      ) : null}
                    </HStack>
                  </HStack>
                  <Text type="supporting" color="secondary">
                    {r.prompt}
                  </Text>
                  <div className="radan-divider" />
                  {r.error ? (
                    <Banner status="error" title="Stream Error" description={r.error} />
                  ) : (
                    <div className="radan-prose">
                      <Markdown density="compact">{answer || (r.streaming ? "Streaming..." : "")}</Markdown>
                    </div>
                  )}
                </VStack>
              </Card>
            );
          })}
        </div>
      ) : null}
    </VStack>
  );
}
