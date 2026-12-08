import { useEffect, useState } from "react";
import { Code2, Download, Eye, X } from "lucide-react";
import { Badge } from "@astryxdesign/core/Badge";
import { Button } from "@astryxdesign/core/Button";
import { CodeBlock } from "@astryxdesign/core/CodeBlock";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { Markdown } from "@astryxdesign/core/Markdown";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { Text } from "@astryxdesign/core/Text";
import type { ChatMessageItem, PreviewArtifact } from "../types";
import { splitThinking } from "../lib/stream";

interface PreviewPaneProps {
  messages: ChatMessageItem[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onClose: () => void;
}

export function extractArtifacts(messages: ChatMessageItem[]): PreviewArtifact[] {
  const out: PreviewArtifact[] = [];
  const fenceRe = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;
  for (let mi = 0; mi < messages.length; mi++) {
    const m = messages[mi];
    if (m.role !== "assistant") continue;
    const { answer } = splitThinking(m.content);
    const body = answer || m.content;
    if (!body.trim()) continue;

    let idx = 0;
    let match: RegExpExecArray | null;
    fenceRe.lastIndex = 0;
    while ((match = fenceRe.exec(body)) !== null) {
      idx += 1;
      const lang = (match[1] || "plaintext").toLowerCase();
      const code = match[2].trimEnd();
      out.push({
        id: `${m.id}_code_${idx}`,
        title: `${lang || "code"} #${idx}`,
        language: lang || "plaintext",
        code,
        messageId: m.id,
      });
    }

    out.push({
      id: `${m.id}_md`,
      title: `Turn ${Math.ceil((mi + 1) / 2)} Markdown`,
      language: "markdown",
      code: body,
      messageId: m.id,
    });
  }
  return out;
}

export function PreviewPane({ messages, selectedId, onSelect, onClose }: PreviewPaneProps) {
  const artifacts = extractArtifacts(messages);
  const active =
    artifacts.find((a) => a.id === selectedId) ||
    artifacts.find((a) => a.language !== "markdown") ||
    artifacts[artifacts.length - 1] ||
    null;

  const isRenderable =
    active !== null &&
    (active.language === "html" ||
      active.language === "htm" ||
      active.language === "svg" ||
      active.language === "markdown" ||
      active.language === "md");

  const [viewMode, setViewMode] = useState<string>(isRenderable ? "preview" : "code");

  useEffect(() => {
    if (!active) return;
    const canPreview =
      active.language === "html" ||
      active.language === "htm" ||
      active.language === "svg" ||
      active.language === "markdown" ||
      active.language === "md";
    setViewMode(canPreview ? "preview" : "code");
  }, [active?.id, active?.language]);

  const handleDownload = () => {
    if (!active) return;
    const ext =
      active.language === "html" || active.language === "htm"
        ? "html"
        : active.language === "svg"
        ? "svg"
        : active.language === "markdown" || active.language === "md"
        ? "md"
        : active.language || "txt";
    const blob = new Blob([active.code], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `radan-artifact.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <aside className="radan-preview-pane" data-testid="preview-pane">
      <div className="radan-preview-head">
        <HStack gap={2} align="center">
          {viewMode === "preview" ? <Eye size={15} /> : <Code2 size={15} />}
          <Text weight="semibold">Preview</Text>
          {active ? <Badge variant="info" label={active.language.toUpperCase()} /> : null}
        </HStack>

        <HStack gap={2} align="center">
          {active && isRenderable ? (
            <SegmentedControl label="Preview mode" value={viewMode} onChange={setViewMode} size="sm">
              <SegmentedControlItem value="preview" label="Render" />
              <SegmentedControlItem value="code" label="Source" />
            </SegmentedControl>
          ) : null}
          {active ? (
            <Button
              label="Download"
              size="sm"
              variant="ghost"
              isIconOnly
              icon={<Download size={14} />}
              onClick={handleDownload}
            />
          ) : null}
          <Button
            label="Close Preview"
            size="sm"
            variant="ghost"
            isIconOnly
            icon={<X size={14} />}
            onClick={onClose}
          />
        </HStack>
      </div>

      {artifacts.length > 0 ? (
        <div className="radan-preview-tabs">
          {artifacts.map((art) => (
            <Button
              key={art.id}
              label={art.title}
              size="sm"
              variant={active?.id === art.id ? "primary" : "secondary"}
              onClick={() => onSelect(art.id)}
            />
          ))}
        </div>
      ) : null}

      <div className="radan-preview-body">
        {!active ? (
          <VStack gap={2} style={{ padding: "24px 8px" }}>
            <Text weight="semibold">No Preview Artifacts Yet</Text>
            <Text type="supporting" color="secondary">
              Code blocks, HTML/SVG snippets, or formatted assistant responses appear here for live inspection and export.
            </Text>
          </VStack>
        ) : viewMode === "preview" && (active.language === "html" || active.language === "htm" || active.language === "svg") ? (
          <iframe
            title={active.title}
            className="radan-preview-frame"
            sandbox="allow-scripts"
            srcDoc={
              active.language === "svg"
                ? `<!DOCTYPE html><html><body style="margin:0;display:flex;justify-content:center;align-items:center;min-height:100vh;background:#fff">${active.code}</body></html>`
                : active.code
            }
          />
        ) : viewMode === "preview" && (active.language === "markdown" || active.language === "md") ? (
          <div className="radan-prose">
            <Markdown density="default">{active.code}</Markdown>
          </div>
        ) : (
          <CodeBlock
            title={active.title}
            code={active.code}
            language={active.language}
            hasLineNumbers
            hasCopyButton
            width="100%"
          />
        )}
      </div>
    </aside>
  );
}
