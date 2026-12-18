import { useState } from "react";
import { Activity, Gauge } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Banner } from "@astryxdesign/core/Banner";
import { Button } from "@astryxdesign/core/Button";
import { Card } from "@astryxdesign/core/Card";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { ProgressBar } from "@astryxdesign/core/ProgressBar";
import { Text, Heading } from "@astryxdesign/core/Text";
import type { ServerStatus } from "../types";
import * as api from "../lib/api";

interface MonitorViewProps {
  apiKey: string;
  status: ServerStatus | null;
  onRefreshStatus: () => Promise<void>;
}

function ThroughputChart({ points }: { points: Array<{ agg_tps: number; stream_tps: number }> }) {
  const recent = points.slice(-40);
  if (recent.length < 2) {
    return (
      <Text type="supporting" color="secondary">
        Waiting for active inference telemetry samples...
      </Text>
    );
  }
  const w = 640;
  const h = 130;
  const maxVal = Math.max(10, ...recent.map((p) => Math.max(p.agg_tps, p.stream_tps)));
  const toPath = (key: "agg_tps" | "stream_tps") =>
    recent
      .map((p, i) => {
        const x = (i / Math.max(1, recent.length - 1)) * (w - 16) + 8;
        const y = h - 12 - (p[key] / maxVal) * (h - 24);
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: 140 }}>
      <path d={toPath("agg_tps")} fill="none" stroke="#2563eb" strokeWidth="2.5" />
      <path d={toPath("stream_tps")} fill="none" stroke="#059669" strokeWidth="2" strokeDasharray="4 3" />
    </svg>
  );
}

export function MonitorView({ apiKey, status, onRefreshStatus }: MonitorViewProps) {
  const [benchBusy, setBenchBusy] = useState(false);
  const [benchErr, setBenchErr] = useState<string | null>(null);

  const vram = status?.vram;
  const hw = status?.hardware;
  const ramUsedGb = hw ? Math.max(0, hw.ram_total_gb - hw.ram_available_gb) : 0;

  const handleBench = async () => {
    setBenchBusy(true);
    setBenchErr(null);
    try {
      await api.runQuickBenchmark(apiKey, 24);
      await onRefreshStatus();
    } catch (err) {
      setBenchErr(err instanceof Error ? err.message : String(err));
    } finally {
      setBenchBusy(false);
    }
  };

  return (
    <VStack gap={8}>
      <div className="radan-page-header">
        <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 16 }}>
          <VStack gap={2}>
            <Heading level={2}>Engine Telemetry & Hardware Monitor</Heading>
            <Text color="secondary">Live slot scheduler, VRAM / RAM utilization, and per-stream vs aggregate throughput.</Text>
          </VStack>
          <Button
            label="Quick Benchmark (24t)"
            variant="primary"
            size="sm"
            icon={<Gauge size={14} />}
            isLoading={benchBusy}
            isDisabled={status?.state !== "ready" || benchBusy}
            onClick={() => void handleBench()}
          />
        </HStack>
      </div>

      {benchErr ? <Banner status="error" title="Benchmark Error" description={benchErr} /> : null}

      <div className="radan-metric-grid">
        <Card padding={5} elevation="low">
          <VStack gap={2}>
            <span className="radan-step-label">Live Aggregate</span>
            <Heading level={3}>{(status?.live_agg_tps ?? 0).toFixed(1)} tok/s</Heading>
            <Text type="supporting" color="secondary">Peak {(status?.peak_agg_tps ?? 0).toFixed(1)} tok/s</Text>
          </VStack>
        </Card>
        <Card padding={5} elevation="low">
          <VStack gap={2}>
            <span className="radan-step-label">Live Per-Stream</span>
            <Heading level={3}>{(status?.live_stream_tps ?? 0).toFixed(1)} tok/s</Heading>
            <Text type="supporting" color="secondary">Peak {(status?.peak_stream_tps ?? 0).toFixed(1)} tok/s</Text>
          </VStack>
        </Card>
        <Card padding={5} elevation="low">
          <VStack gap={2}>
            <span className="radan-step-label">Active Batch Slots</span>
            <Heading level={3}>
              {status?.active_slots ?? 0} / {status?.batch_size ?? 1}
            </Heading>
            <Text type="supporting" color="secondary">Queue depth: {status?.queue_depth ?? 0}</Text>
          </VStack>
        </Card>
        <Card padding={5} elevation="low">
          <VStack gap={2}>
            <span className="radan-step-label">Session Totals</span>
            <Heading level={3}>{status?.total_tokens ?? 0} toks</Heading>
            <Text type="supporting" color="secondary">{status?.total_requests ?? 0} requests</Text>
          </VStack>
        </Card>
      </div>

      <div className="radan-grid-2">
        <Card padding={6} elevation="low">
          <VStack gap={4}>
            <Heading level={4}>Memory Utilization</Heading>
            <ProgressBar
              label={`VRAM (${vram ? `${vram.used_gb.toFixed(1)} / ${vram.total_gb.toFixed(1)} GB` : "—"})`}
              value={vram?.used_gb ?? 0}
              max={Math.max(1, vram?.total_gb ?? 32)}
              hasValueLabel
              variant={vram && vram.used_gb > vram.ceiling_gb ? "warning" : "accent"}
            />
            {hw ? (
              <ProgressBar
                label={`System RAM (${ramUsedGb.toFixed(1)} / ${hw.ram_total_gb.toFixed(1)} GB)`}
                value={ramUsedGb}
                max={Math.max(1, hw.ram_total_gb)}
                hasValueLabel
                variant="neutral"
              />
            ) : null}
          </VStack>
        </Card>

        <Card padding={6} elevation="low">
          <VStack gap={4}>
            <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 8 }}>
              <HStack gap={2} align="center">
                <Activity size={16} />
                <Heading level={4}>Throughput Timeline</Heading>
              </HStack>
              <HStack gap={2}>
                <Badge variant="info" label="Aggregate" />
                <Badge variant="green" label="Per-Stream" />
              </HStack>
            </HStack>
            <ThroughputChart points={status?.history ?? []} />
          </VStack>
        </Card>
      </div>

      {status?.last_benchmark ? (
        <Card padding={5} variant="muted">
          <HStack gap={3} align="center" style={{ flexWrap: "wrap" }}>
            <Text weight="semibold">Last Measured Benchmark:</Text>
            <Badge variant="green" label={`${status.last_benchmark.measured_stream_tps.toFixed(1)} tok/s / stream`} />
            <Badge variant="purple" label={`${status.last_benchmark.measured_agg_tps.toFixed(1)} agg tok/s`} />
            <Badge variant="neutral" label={`TTFT ${status.last_benchmark.ttft_s.toFixed(3)}s`} />
            <Badge variant="neutral" label={`${status.last_benchmark.tokens_generated} toks`} />
            {status.last_benchmark.accept_rate !== null ? (
              <Badge variant="info" label={`MTP ${Math.round(status.last_benchmark.accept_rate * 100)}%`} />
            ) : null}
          </HStack>
        </Card>
      ) : null}

      <Card padding={6} elevation="low">
        <VStack gap={4}>
          <Heading level={4}>Live Batch Slots</Heading>
          {status?.slots?.length ? (
            <div className="radan-slots-grid">
              {status.slots.map((sl) => (
                <div key={sl.slot} className="radan-slot-tile" data-state={sl.state}>
                  <VStack gap={1}>
                    <Text weight="semibold">Slot {sl.slot}</Text>
                    <Text type="supporting">{sl.state}</Text>
                    <Text type="supporting" color="secondary">
                      pos {sl.pos} · {sl.generated}t
                    </Text>
                  </VStack>
                </div>
              ))}
            </div>
          ) : (
            <Text color="secondary">No batch slots initialized yet.</Text>
          )}
        </VStack>
      </Card>
    </VStack>
  );
}
