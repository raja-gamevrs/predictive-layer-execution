import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Cpu,
  Layers,
  MessageSquare,
  Moon,
  PanelRight,
  Plus,
  Server,
  Settings,
  Sun,
} from "lucide-react";
import { AppShell } from "@astryxdesign/core/AppShell";
import { Badge } from "@astryxdesign/core/Badge";
import { Banner } from "@astryxdesign/core/Banner";
import { Button } from "@astryxdesign/core/Button";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { SideNav, SideNavHeading, SideNavItem, SideNavSection } from "@astryxdesign/core/SideNav";
import { StatusDot } from "@astryxdesign/core/StatusDot";
import { Text } from "@astryxdesign/core/Text";
import { TopNav } from "@astryxdesign/core/TopNav";
import { Theme } from "@astryxdesign/core/theme";
import { themes, defaultThemeSlug } from "../astryx-themes";
import * as api from "./lib/api";
import type {
  ChatMessageItem,
  ChatThread,
  GlobalSettings,
  ModelEntry,
  PresetProfile,
  RequestRow,
  ScreenId,
  ServerStatus,
} from "./types";
import { ChatView, type ChatSettings } from "./views/ChatView";
import { ModelsView } from "./views/ModelsView";
import { ServingView } from "./views/ServingView";
import { MonitorView } from "./views/MonitorView";
import { BatchLabView } from "./views/BatchLabView";
import { PreviewPane, extractArtifacts } from "./components/PreviewPane";
import { GlobalSettingsDialog } from "./components/GlobalSettingsDialog";

const STORAGE_THREADS_KEY = "radan_studio_threads_v2";
const STORAGE_APIKEY_KEY = "radan_studio_api_key";
const STORAGE_THEME_KEY = "radan_studio_theme_mode";
const STORAGE_SETTINGS_KEY = "radan_studio_chat_settings_v2";
const STORAGE_GLOBAL_KEY = "radan_studio_global_settings_v1";

const DEFAULT_GLOBAL_SETTINGS: GlobalSettings = {
  defaultMaxTokensPreset: "32k",
  unlimitedCeiling: 262144,
  defaultContextPreset: "32k",
  defaultReasoningEffort: "low",
  defaultTemperature: "0.0",
  turnsPerPage: 20,
};

function loadInitialGlobal(): GlobalSettings {
  try {
    const raw = localStorage.getItem(STORAGE_GLOBAL_KEY);
    if (raw) return { ...DEFAULT_GLOBAL_SETTINGS, ...JSON.parse(raw) };
  } catch {
    // ignore
  }
  return DEFAULT_GLOBAL_SETTINGS;
}

function loadInitialThreads(): ChatThread[] {
  try {
    const raw = localStorage.getItem(STORAGE_THREADS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as ChatThread[];
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // ignore
  }
  return [{ id: "t_default", title: "Session 1", messages: [] }];
}

function loadInitialChatSettings(g: GlobalSettings): ChatSettings {
  const defaults: ChatSettings = {
    temperature: g.defaultTemperature,
    topP: "0.95",
    repetitionPenalty: "1.0",
    presencePenalty: "0.0",
    maxThinkingTokens: "0",
    loopGuard: true,
    maxTokensPreset: g.defaultMaxTokensPreset,
    reasoningEffort: g.defaultReasoningEffort,
    systemPrompt: "",
  };
  try {
    const raw = localStorage.getItem(STORAGE_SETTINGS_KEY);
    if (raw) {
      return {
        ...defaults,
        ...JSON.parse(raw),
      };
    }
  } catch {
    // ignore
  }
  return defaults;
}

const SCREEN_TITLES: Record<ScreenId, string> = {
  chat: "Chat",
  models: "Models & Setup",
  serving: "Serving & Apps",
  monitor: "Monitor",
  batch: "Parallel Batch Lab",
};

export default function App() {
  const [screen, setScreen] = useState<ScreenId>("chat");
  const [themeMode, setThemeMode] = useState<"light" | "dark">(() => {
    const saved = localStorage.getItem(STORAGE_THEME_KEY);
    return saved === "light" ? "light" : "dark";
  });
  const [focusMode, setFocusMode] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [previewOpen, setPreviewOpen] = useState(false);
  const [previewArtifactId, setPreviewArtifactId] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [globalSettings, setGlobalSettings] = useState<GlobalSettings>(loadInitialGlobal);
  const [apiKey, setApiKey] = useState<string>(() => localStorage.getItem(STORAGE_APIKEY_KEY) || "");

  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [presets, setPresets] = useState<PresetProfile[]>([]);
  const [requests, setRequests] = useState<RequestRow[]>([]);
  const [connError, setConnError] = useState<string | null>(null);

  const [threads, setThreads] = useState<ChatThread[]>(loadInitialThreads);
  const [activeThreadId, setActiveThreadId] = useState<string>(() => threads[0]?.id || "t_default");
  const [chatSettings, setChatSettings] = useState<ChatSettings>(() =>
    loadInitialChatSettings(loadInitialGlobal())
  );

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_THREADS_KEY, JSON.stringify(threads));
    } catch {
      // ignore
    }
  }, [threads]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_GLOBAL_KEY, JSON.stringify(globalSettings));
    } catch {
      // ignore
    }
  }, [globalSettings]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_SETTINGS_KEY, JSON.stringify(chatSettings));
    } catch {
      // ignore
    }
  }, [chatSettings]);

  useEffect(() => {
    localStorage.setItem(STORAGE_THEME_KEY, themeMode);
  }, [themeMode]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "f") {
        e.preventDefault();
        setFocusMode((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const refreshStatus = useCallback(async () => {
    try {
      const s = await api.fetchStatus(apiKey);
      setStatus(s);
      setConnError(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setConnError(msg);
      if (msg.includes("401")) setSettingsOpen(true);
    }
  }, [apiKey]);

  const refreshModels = useCallback(
    async (refresh = false) => {
      try {
        const res = await api.fetchModels(apiKey, refresh);
        setModels(res.models || []);
      } catch {
        // ignore if auth needed
      }
    },
    [apiKey]
  );

  const refreshPresets = useCallback(async () => {
    try {
      const res = await api.fetchPresets(apiKey);
      setPresets(res.profiles || []);
    } catch {
      // ignore
    }
  }, [apiKey]);

  const refreshRequests = useCallback(async () => {
    try {
      const res = await api.fetchRequests(apiKey);
      setRequests(res.requests || []);
    } catch {
      // ignore
    }
  }, [apiKey]);

  const isLoadingNow = status?.state === "loading";

  useEffect(() => {
    void refreshStatus();
    void refreshModels(false);
    void refreshPresets();
    void refreshRequests();
    const intervalMs = isLoadingNow ? 500 : 1500;
    const timer = window.setInterval(() => {
      void refreshStatus();
      if (screen === "serving") void refreshRequests();
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [refreshStatus, refreshModels, refreshPresets, refreshRequests, screen, isLoadingNow]);

  const activeThread = threads.find((t) => t.id === activeThreadId) || threads[0];
  const artifacts = extractArtifacts(activeThread.messages);

  const handleUpdateMessages = (messages: ChatMessageItem[]) => {
    setThreads((prev) =>
      prev.map((t) => {
        if (t.id !== activeThread.id) return t;
        const firstUser = messages.find((m) => m.role === "user");
        const title = firstUser ? firstUser.content.slice(0, 32) : t.title;
        return { ...t, title, messages };
      })
    );
  };

  const handleNewThread = () => {
    const next: ChatThread = {
      id: `t_${Date.now()}`,
      title: `Session ${threads.length + 1}`,
      messages: [],
    };
    setThreads((prev) => [next, ...prev]);
    setActiveThreadId(next.id);
  };

  const handleSaveGlobalSettings = (next: GlobalSettings) => {
    setGlobalSettings(next);
    setChatSettings((prev) => ({
      ...prev,
      maxTokensPreset: next.defaultMaxTokensPreset,
      reasoningEffort: next.defaultReasoningEffort,
      temperature: next.defaultTemperature,
    }));
  };

  const handleOpenPreview = (artifactId?: string) => {
    if (artifactId) setPreviewArtifactId(artifactId);
    setPreviewOpen(true);
  };

  const navigateTo = (next: ScreenId) => {
    setScreen(next);
    setMobileNavOpen(false);
  };

  const sideNav = focusMode ? undefined : (
    <SideNav
      collapsible
      header={<SideNavHeading heading="Radan Studio" subheading="Inference & Serving" />}
      topContent={
        <div style={{ padding: "6px 0" }}>
          <Button
            label="New Conversation"
            variant="primary"
            size="sm"
            icon={<Plus size={14} />}
            onClick={() => {
              handleNewThread();
              navigateTo("chat");
            }}
          />
        </div>
      }
      footer={
        <VStack gap={2} style={{ padding: "6px 0" }}>
          <HStack gap={2} align="center" justify="between">
            <HStack gap={2} align="center">
              <StatusDot
                variant={status?.state === "ready" ? "success" : status?.state === "loading" ? "warning" : "neutral"}
                label={status?.state || "offline"}
                isPulsing={status?.state === "loading"}
              />
              <Text type="supporting">
                {status?.vram ? `${status.vram.used_gb.toFixed(1)}/${status.vram.total_gb.toFixed(0)} GB` : "GPU"}
              </Text>
            </HStack>
            <HStack gap={1} align="center">
              <Button
                label={themeMode === "light" ? "Dark" : "Light"}
                size="sm"
                variant="ghost"
                isIconOnly
                icon={themeMode === "light" ? <Moon size={14} /> : <Sun size={14} />}
                onClick={() => setThemeMode((m) => (m === "light" ? "dark" : "light"))}
              />
              <Button
                label="Global Settings"
                size="sm"
                variant="ghost"
                isIconOnly
                icon={<Settings size={14} />}
                onClick={() => {
                  setMobileNavOpen(false);
                  setSettingsOpen(true);
                }}
              />
            </HStack>
          </HStack>
        </VStack>
      }
    >
      <SideNavSection title="Workspace">
        <SideNavItem
          label="Chat"
          icon={<MessageSquare size={16} />}
          isSelected={screen === "chat"}
          onClick={() => navigateTo("chat")}
        />
        <SideNavItem
          label="Models & Setup"
          icon={<Cpu size={16} />}
          isSelected={screen === "models"}
          endContent={<Badge variant="neutral" label={String(models.length)} />}
          onClick={() => navigateTo("models")}
        />
        <SideNavItem
          label="Serving & Apps"
          icon={<Server size={16} />}
          isSelected={screen === "serving"}
          onClick={() => navigateTo("serving")}
        />
        <SideNavItem
          label="Monitor"
          icon={<Activity size={16} />}
          isSelected={screen === "monitor"}
          endContent={
            status && status.live_agg_tps > 0 ? (
              <Badge variant="green" label={`${status.live_agg_tps.toFixed(0)}`} />
            ) : undefined
          }
          onClick={() => navigateTo("monitor")}
        />
        <SideNavItem
          label="Parallel Batch Lab"
          icon={<Layers size={16} />}
          isSelected={screen === "batch"}
          onClick={() => navigateTo("batch")}
        />
      </SideNavSection>

      {threads.length > 0 ? (
        <SideNavSection title="Conversations">
          {threads.slice(0, 8).map((t) => (
            <SideNavItem
              key={t.id}
              label={t.title}
              isSelected={screen === "chat" && t.id === activeThread.id}
              onClick={() => {
                setActiveThreadId(t.id);
                navigateTo("chat");
              }}
            />
          ))}
        </SideNavSection>
      ) : null}
    </SideNav>
  );

  const topNav = focusMode ? undefined : (
    <TopNav
      heading={SCREEN_TITLES[screen]}
      startContent={
        <HStack gap={2} align="center" style={{ flexWrap: "wrap" }}>
          {status?.state === "loading" ? (
            <StatusDot variant="warning" label="Loading" isPulsing />
          ) : null}
          <Badge
            variant={
              status?.state === "ready"
                ? "green"
                : status?.state === "loading"
                ? "warning"
                : status?.state === "error"
                ? "error"
                : "neutral"
            }
            label={
              status?.state === "loading"
                ? `Loading ${status.load_progress?.target_model || status.model_id || "model"} · ${status.load_progress?.percent ?? 0}%`
                : status?.state === "ready" && status?.model_id
                ? `${status.model_id} · ${status.mode}`
                : status?.state === "error"
                ? "Load failed · Idle"
                : "Idle"
            }
          />
        </HStack>
      }
      endContent={
        <HStack gap={2} align="center">
          {status && status.live_stream_tps > 0 ? (
            <span className="radan-hide-xs">
              <Badge variant="info" label={`${status.live_stream_tps.toFixed(1)} tok/s`} />
            </span>
          ) : null}
          {screen === "chat" || previewOpen ? (
            <Button
              label={artifacts.length > 0 ? `Preview (${artifacts.length})` : "Preview"}
              size="sm"
              variant={previewOpen ? "primary" : "secondary"}
              icon={<PanelRight size={14} />}
              onClick={() => setPreviewOpen((v) => !v)}
            />
          ) : null}
        </HStack>
      }
    />
  );

  return (
    <Theme theme={themes[defaultThemeSlug]} mode={themeMode}>
      <AppShell
        variant="elevated"
        sideNav={sideNav}
        topNav={topNav}
        mobileNav={{ isOpen: mobileNavOpen, onOpenChange: setMobileNavOpen }}
        height="fill"
        contentPadding={0}
      >
        <VStack gap={0} style={{ height: "100%", minHeight: 0 }}>
          {connError ? (
            <div style={{ padding: "12px 18px 0" }}>
              <Banner status="warning" title="Runtime Connection" description={connError} />
            </div>
          ) : null}

          <div className="radan-workspace-split">
            <div className="radan-primary-pane">
              {screen === "chat" ? (
                <ChatView
                  apiKey={apiKey}
                  status={status}
                  thread={activeThread}
                  onUpdateMessages={handleUpdateMessages}
                  onGoToModels={() => setScreen("models")}
                  onOpenPreview={handleOpenPreview}
                  settings={chatSettings}
                  onChangeSettings={setChatSettings}
                  globalSettings={globalSettings}
                />
              ) : (
                <div className="radan-scroll-page">
                  <div className="radan-page">
                    {screen === "models" ? (
                      <ModelsView
                        apiKey={apiKey}
                        status={status}
                        models={models}
                        presets={presets}
                        globalSettings={globalSettings}
                        onRefreshStatus={refreshStatus}
                        onRefreshModels={refreshModels}
                        onRefreshPresets={refreshPresets}
                        onOpenChat={() => setScreen("chat")}
                      />
                    ) : null}

                    {screen === "serving" ? (
                      <ServingView
                        apiKey={apiKey}
                        status={status}
                        requests={requests}
                        onRefreshRequests={refreshRequests}
                      />
                    ) : null}

                    {screen === "monitor" ? (
                      <MonitorView apiKey={apiKey} status={status} onRefreshStatus={refreshStatus} />
                    ) : null}

                    {screen === "batch" ? <BatchLabView apiKey={apiKey} status={status} /> : null}
                  </div>
                </div>
              )}
            </div>

            {previewOpen ? (
              <PreviewPane
                messages={activeThread.messages}
                selectedId={previewArtifactId}
                onSelect={setPreviewArtifactId}
                onClose={() => setPreviewOpen(false)}
              />
            ) : null}
          </div>
        </VStack>
      </AppShell>

      <GlobalSettingsDialog
        isOpen={settingsOpen}
        onOpenChange={setSettingsOpen}
        settings={globalSettings}
        onSaveSettings={handleSaveGlobalSettings}
        themeMode={themeMode}
        onChangeThemeMode={setThemeMode}
        apiKey={apiKey}
        onSaveApiKey={(k) => {
          const clean = k.trim();
          setApiKey(clean);
          localStorage.setItem(STORAGE_APIKEY_KEY, clean);
          void refreshStatus();
          void refreshModels(false);
        }}
      />
    </Theme>
  );
}
