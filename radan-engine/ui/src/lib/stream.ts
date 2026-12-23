import type { ChatTelemetry } from "../types";
import { authHeaders } from "./api";

export interface StreamCallbacks {
  onFrame: (content: string, telemetry: ChatTelemetry) => void;
}

/** Split Qwen/DeepSeek <think>...</think> blocks cleanly, including implicit opening <think> tag from template. */
export function splitThinking(raw: string): { thinking: string; answer: string; isThinkingOpen: boolean } {
  const s = raw || "";
  const fullRe = /<think>([\s\S]*?)<\/think>/g;
  const thinkParts: string[] = [];
  let body = s.replace(fullRe, (_, inner: string) => {
    if (inner.trim()) thinkParts.push(inner.trim());
    return "";
  });

  // Handle open <think> currently streaming
  const openIdx = body.indexOf("<think>");
  if (openIdx !== -1) {
    const inner = body.slice(openIdx + 7).trim();
    if (inner) thinkParts.push(inner);
    return {
      thinking: thinkParts.join("\n\n"),
      answer: body.slice(0, openIdx).trim(),
      isThinkingOpen: true,
    };
  }

  // Handle model output whose prompt template ended with `<think>` (so reply begins directly inside reasoning and later closes with `</think>`)
  const closeIdx = body.indexOf("</think>");
  if (closeIdx !== -1) {
    const leading = body.slice(0, closeIdx).trim();
    if (leading) thinkParts.push(leading);
    body = body.slice(closeIdx + 8);
  }

  return {
    thinking: thinkParts.join("\n\n"),
    answer: body.trimStart(),
    isThinkingOpen: false,
  };
}

/** 60fps rAF-batched SSE consumer for /v1/chat/completions with guaranteed client+server telemetry. */
export async function streamChatCompletion(
  apiKey: string,
  payload: Record<string, unknown>,
  signal: AbortSignal,
  cb: StreamCallbacks
): Promise<{ content: string; telemetry: ChatTelemetry }> {
  const tStart = performance.now();
  let tFirstToken: number | null = null;
  let contentBuf = "";
  let chunkUnits = 0;
  let telemetry: ChatTelemetry = {};
  let rafId: number | null = null;

  const computeMergedTelemetry = (): ChatTelemetry => {
    const now = performance.now();
    const clientTtft = tFirstToken !== null ? (tFirstToken - tStart) / 1000 : undefined;
    const decSec = tFirstToken !== null ? Math.max(0.001, (now - tFirstToken) / 1000) : undefined;
    const out: ChatTelemetry = { ...telemetry };
    if (out.ttft_s === undefined && clientTtft !== undefined) {
      out.ttft_s = Number(clientTtft.toFixed(3));
    }
    if ((out.tokens_per_s === undefined || out.tokens_per_s <= 0) && out.live_tps && out.live_tps > 0) {
      out.tokens_per_s = out.live_tps;
    }
    if ((out.tokens_per_s === undefined || out.tokens_per_s <= 0) && decSec && chunkUnits > 1) {
      out.tokens_per_s = Number(((chunkUnits - 1) / decSec).toFixed(1));
    }
    if (out.decode_s === undefined && decSec !== undefined) {
      out.decode_s = Number(decSec.toFixed(3));
    }
    return out;
  };

  const cancelPendingRaf = () => {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  };

  const scheduleFlush = (force = false) => {
    if (force) {
      cancelPendingRaf();
      cb.onFrame(contentBuf, computeMergedTelemetry());
      return;
    }
    if (rafId !== null) return;
    rafId = requestAnimationFrame(() => {
      rafId = null;
      cb.onFrame(contentBuf, computeMergedTelemetry());
    });
  };

  let resp: Response;
  try {
    resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: authHeaders(apiKey),
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err) {
    if ((err as Error)?.name === "AbortError") throw err;
    throw new Error("Connection to Radan server was interrupted before the first token arrived.");
  }

  if (!resp.ok) {
    const txt = await resp.text();
    let msg = `HTTP ${resp.status}`;
    try {
      const j = JSON.parse(txt);
      msg = j?.error?.message || msg;
    } catch {
      if (txt) msg = `${msg}: ${txt}`;
    }
    throw new Error(msg);
  }

  const reader = resp.body!.getReader();
  const decoder = new TextDecoder("utf-8");
  let lineBuf = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      lineBuf += decoder.decode(value, { stream: true });
      const lines = lineBuf.split("\n");
      lineBuf = lines.pop() ?? "";

      for (const raw of lines) {
        const line = raw.trim();
        if (!line.startsWith("data:")) continue;
        const bodyStr = line.slice(5).trim();
        if (!bodyStr || bodyStr === "[DONE]") continue;

        let ev: any;
        try {
          ev = JSON.parse(bodyStr);
        } catch {
          continue;
        }
        if (ev.error) {
          throw new Error(ev.error.message || "Engine error");
        }
        const deltaText = ev.choices?.[0]?.delta?.content;
        if (typeof deltaText === "string" && deltaText.length > 0) {
          if (tFirstToken === null) tFirstToken = performance.now();
          contentBuf += deltaText;
          chunkUnits += 1;
        }
        if (ev.x_radan && typeof ev.x_radan === "object") {
          telemetry = { ...telemetry, ...ev.x_radan };
        }
        const finishReason = ev.choices?.[0]?.finish_reason;
        if (typeof finishReason === "string" && finishReason.length > 0) {
          telemetry = { ...telemetry, finish_reason: finishReason };
        }
        if (ev.usage && typeof ev.usage === "object") {
          telemetry = {
            ...telemetry,
            prompt_tokens: ev.usage.prompt_tokens ?? telemetry.prompt_tokens,
            completion_tokens: ev.usage.completion_tokens ?? telemetry.completion_tokens,
          };
        }
        scheduleFlush(false);
      }
    }
  } catch (err) {
    if ((err as Error)?.name === "AbortError") throw err;
    const rawMsg = err instanceof Error ? err.message : String(err);
    const isNetDrop =
      rawMsg === "Load failed" ||
      rawMsg === "Failed to fetch" ||
      rawMsg.toLowerCase().includes("network") ||
      rawMsg.toLowerCase().includes("abort");
    if (isNetDrop) {
      throw new Error(
        contentBuf.length > 0
          ? "Stream connection dropped by browser/network mid-response (e.g. mobile screen lock, backgrounded tab, or Wi-Fi hiccup). Partial output preserved."
          : "Connection to Radan server was interrupted before the first token arrived."
      );
    }
    throw err;
  } finally {
    cancelPendingRaf();
  }

  const finalTel = computeMergedTelemetry();
  cb.onFrame(contentBuf, finalTel);
  return { content: contentBuf, telemetry: finalTel };
}
