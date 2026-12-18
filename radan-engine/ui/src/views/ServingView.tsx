import { useMemo, useState } from "react";
import { RefreshCw, Terminal, XCircle } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Button } from "@astryxdesign/core/Button";
import { Card } from "@astryxdesign/core/Card";
import { CodeBlock } from "@astryxdesign/core/CodeBlock";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { StatusDot } from "@astryxdesign/core/StatusDot";
import { Table } from "@astryxdesign/core/Table";
import { Text, Heading } from "@astryxdesign/core/Text";
import type { RequestRow, ServerStatus } from "../types";
import * as api from "../lib/api";

interface ServingViewProps {
  apiKey: string;
  status: ServerStatus | null;
  requests: RequestRow[];
  onRefreshRequests: () => Promise<void>;
}

export function ServingView({ apiKey, status, requests, onRefreshRequests }: ServingViewProps) {
  const [filter, setFilter] = useState<string>("all");
  const origin = window.location.origin;
  const activeModel = status?.model_id || "Qwen4-35B-A3B-NVFP4";
  const keyPlaceholder = apiKey || "local-none";

  const filteredRequests = useMemo(() => {
    if (filter === "all") return requests;
    if (filter === "active") return requests.filter((r) => r.state === "queued" || r.state === "prefill" || r.state === "decode");
    return requests.filter((r) => r.state === filter);
  }, [requests, filter]);

  const claudeSnippet = `set ANTHROPIC_BASE_URL=${origin}
set ANTHROPIC_API_KEY=${keyPlaceholder}
claude --model ${activeModel}`;

  const pythonSnippet = `from openai import OpenAI

client = OpenAI(base_url="${origin}/v1", api_key="${keyPlaceholder}")
stream = client.chat.completions.create(
    model="${activeModel}",
    messages=[{"role": "user", "content": "Hello Radan!"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)`;

  const cliSnippet = `radan serve --host 0.0.0.0 --port 8000 --models-dir "${status?.models_dir || "G:\\models"}" --model "${activeModel}" --mode ${status?.mode || "single"}
radan bench --url ${origin} --streams 8 --max-tokens 64`;

  const curlSnippet = `curl -N ${origin}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${keyPlaceholder}" \\
  -d '{"model":"${activeModel}","stream":true,"messages":[{"role":"user","content":"Hi"}]}'`;

  const columns = [
    {
      key: "id",
      header: "Request ID",
      renderCell: (r: RequestRow) => <Text type="supporting">{r.id}</Text>,
    },
    {
      key: "endpoint",
      header: "Endpoint",
      renderCell: (r: RequestRow) => <Text type="supporting">{r.endpoint}</Text>,
    },
    {
      key: "state",
      header: "State",
      renderCell: (r: RequestRow) => (
        <HStack gap={2} align="center">
          <StatusDot
            variant={
              r.state === "completed"
                ? "success"
                : r.state === "failed" || r.state === "cancelled"
                ? "error"
                : "accent"
            }
            label={r.state}
            isPulsing={r.state === "decode" || r.state === "prefill"}
          />
          <Text type="supporting">{r.state}</Text>
        </HStack>
      ),
    },
    {
      key: "tokens",
      header: "Tokens (P/C)",
      renderCell: (r: RequestRow) => (
        <Text type="supporting">
          {r.prompt_tokens} / {r.completion_tokens}
        </Text>
      ),
    },
    {
      key: "ttft_s",
      header: "TTFT",
      renderCell: (r: RequestRow) => <Text type="supporting">{r.ttft_s > 0 ? `${r.ttft_s.toFixed(3)}s` : "—"}</Text>,
    },
    {
      key: "tokens_per_s",
      header: "Decode Speed",
      renderCell: (r: RequestRow) => (
        <Badge
          variant={r.tokens_per_s >= 60 ? "green" : r.tokens_per_s > 0 ? "info" : "neutral"}
          label={`${r.tokens_per_s.toFixed(1)} tok/s`}
        />
      ),
    },
    {
      key: "actions",
      header: "Action",
      renderCell: (r: RequestRow) =>
        r.state === "queued" || r.state === "prefill" || r.state === "decode" ? (
          <Button
            label="Cancel"
            size="sm"
            variant="destructive"
            icon={<XCircle size={13} />}
            onClick={() => void api.cancelRequest(apiKey, r.id).then(onRefreshRequests)}
          />
        ) : (
          <Text type="supporting" color="secondary">
            {r.finish_reason || "done"}
          </Text>
        ),
    },
  ];

  return (
    <VStack gap={8}>
      <div className="radan-page-header">
        <VStack gap={2}>
          <Heading level={2}>Serving, Network Endpoints & Live Requests</Heading>
          <Text color="secondary">
            Connect coding agents, SDKs, or LAN machines directly to this Radan server via OpenAI `/v1/*` and Anthropic `/v1/messages`.
          </Text>
        </VStack>
      </div>

      <Card padding={5} variant="muted">
        <HStack gap={3} align="center" style={{ flexWrap: "wrap" }}>
          <Terminal size={16} />
          <Text weight="semibold">Listening URLs:</Text>
          {(status?.urls?.length ? status.urls : [origin]).map((u) => (
            <Badge key={u} variant="info" label={u} />
          ))}
        </HStack>
      </Card>

      <VStack gap={4}>
        <VStack gap={1}>
          <span className="radan-step-label">Client Integrations</span>
          <Heading level={4}>Connect SDKs & CLI Agents</Heading>
        </VStack>
        <div className="radan-grid-2">
          <CodeBlock title="Claude Code (Anthropic /v1/messages)" language="bash" code={claudeSnippet} hasCopyButton width="100%" />
          <CodeBlock title="OpenAI Python SDK / Cursor (/v1)" language="python" code={pythonSnippet} hasCopyButton width="100%" />
          <CodeBlock title="Radan CLI & Multi-Stream Bench" language="bash" code={cliSnippet} hasCopyButton width="100%" />
          <CodeBlock title="Direct Streaming cURL" language="bash" code={curlSnippet} hasCopyButton width="100%" />
        </div>
      </VStack>

      <Card padding={6} elevation="low">
        <VStack gap={4}>
          <HStack justify="between" align="center" style={{ flexWrap: "wrap", gap: 12 }}>
            <Heading level={4}>Request Inspector ({filteredRequests.length})</Heading>
            <HStack gap={3} align="center" style={{ flexWrap: "wrap" }}>
              <div className="radan-scroll-x">
                <SegmentedControl label="Filter requests" value={filter} onChange={setFilter} size="sm">
                  <SegmentedControlItem value="all" label="All" />
                  <SegmentedControlItem value="active" label="Active" />
                  <SegmentedControlItem value="completed" label="Completed" />
                  <SegmentedControlItem value="failed" label="Errors" />
                </SegmentedControl>
              </div>
              <Button
                label="Refresh"
                size="sm"
                variant="secondary"
                icon={<RefreshCw size={14} />}
                onClick={() => void onRefreshRequests()}
              />
            </HStack>
          </HStack>

          <div className="radan-table-scroll">
            <Table<RequestRow & Record<string, unknown>>
              data={filteredRequests as Array<RequestRow & Record<string, unknown>>}
              columns={columns as never}
              idKey="id"
              density="balanced"
              hasHover
              emptyState={<Text color="secondary">No inference requests recorded in this session yet.</Text>}
            />
          </div>
        </VStack>
      </Card>
    </VStack>
  );
}
