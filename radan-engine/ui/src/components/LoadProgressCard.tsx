import { Check, Square, X } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Button } from "@astryxdesign/core/Button";
import { Card } from "@astryxdesign/core/Card";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { ProgressBar } from "@astryxdesign/core/ProgressBar";
import { StatusDot } from "@astryxdesign/core/StatusDot";
import { Text } from "@astryxdesign/core/Text";
import type { ServerStatus } from "../types";

interface LoadProgressCardProps {
  status: ServerStatus;
  compact?: boolean;
  busy?: boolean;
  onOpenChat?: () => void;
  onCancelLoad?: () => void;
}

export function LoadProgressCard({
  status,
  compact = false,
  busy = false,
  onOpenChat,
  onCancelLoad,
}: LoadProgressCardProps) {
  const lp = status.load_progress;
  const target = lp?.target_model || status.model_id || "model";
  const pct = Math.max(0, Math.min(100, lp?.percent ?? 5));
  const stageLabel = lp?.stage_label || "Loading";
  const detail = lp?.detail || "Preparing model weights and kernels...";
  const elapsed = lp?.elapsed_s ?? 0;
  const stages = lp?.stages || [];

  return (
    <Card padding={compact ? 4 : 5} variant="muted" elevation="low">
      <VStack gap={3}>
        <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 10 }}>
          <HStack gap={2} align="center" style={{ flexWrap: "wrap", minWidth: 0 }}>
            <StatusDot variant="warning" label="Loading" isPulsing />
            <Text weight="semibold" style={{ wordBreak: "break-word" }}>
              {`Loading ${target}`}
            </Text>
            <Badge variant="info" label={status.mode} />
          </HStack>
          <HStack gap={2} align="center" style={{ flexWrap: "wrap" }}>
            <Badge variant="warning" label={`${pct}% · ${stageLabel}`} />
            <Badge variant="neutral" label={`${elapsed.toFixed(1)}s`} />
            {status.vram.total_gb > 0 ? (
              <Badge
                variant={status.vram.free_gb < 1.5 ? "error" : "neutral"}
                label={`VRAM ${status.vram.used_gb.toFixed(1)}/${status.vram.total_gb.toFixed(0)} GB`}
              />
            ) : null}
          </HStack>
        </HStack>

        <ProgressBar
          label={`${stageLabel}: ${detail}`}
          value={pct}
          max={100}
          hasValueLabel
          variant="accent"
        />

        {!compact && stages.length > 0 ? (
          <div className="radan-load-steps">
            {stages.map((st) => (
              <span key={st.key} className="radan-load-step" data-status={st.status}>
                {st.status === "done" ? (
                  <Check size={12} />
                ) : st.status === "error" ? (
                  <X size={12} />
                ) : (
                  <span className="radan-load-step-dot" />
                )}
                <span>{st.label}</span>
              </span>
            ))}
          </div>
        ) : null}

        {(onOpenChat || onCancelLoad) ? (
          <HStack gap={2} align="center" style={{ flexWrap: "wrap" }}>
            {onOpenChat ? (
              <Button label="Open Chat While Loading" variant="secondary" size="sm" onClick={onOpenChat} />
            ) : null}
            {onCancelLoad ? (
              <Button
                label={busy ? "Cancelling..." : "Cancel Load"}
                variant="destructive"
                size="sm"
                icon={<Square size={13} />}
                isDisabled={busy}
                onClick={onCancelLoad}
              />
            ) : null}
          </HStack>
        ) : null}
      </VStack>
    </Card>
  );
}
