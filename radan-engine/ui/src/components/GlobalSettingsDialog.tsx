import { Button } from "@astryxdesign/core/Button";
import { Dialog, DialogHeader } from "@astryxdesign/core/Dialog";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { Selector } from "@astryxdesign/core/Selector";
import { Text } from "@astryxdesign/core/Text";
import { TextInput } from "@astryxdesign/core/TextInput";
import type { GlobalSettings, MaxTokensPreset, UnlimitedCeiling } from "../types";

interface GlobalSettingsDialogProps {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  settings: GlobalSettings;
  onSaveSettings: (next: GlobalSettings) => void;
  themeMode: "dark" | "light";
  onChangeThemeMode: (mode: "dark" | "light") => void;
  apiKey: string;
  onSaveApiKey: (nextKey: string) => void;
}

export function GlobalSettingsDialog({
  isOpen,
  onOpenChange,
  settings,
  onSaveSettings,
  themeMode,
  onChangeThemeMode,
  apiKey,
  onSaveApiKey,
}: GlobalSettingsDialogProps) {
  return (
    <Dialog isOpen={isOpen} onOpenChange={onOpenChange} width={540}>
      <VStack gap={4}>
        <DialogHeader
          title="Global Studio Settings"
          subtitle="Configure Strata-style unlimited token budgets, pagination, theme, and server auth."
          onOpenChange={onOpenChange}
        />

        <VStack gap={3}>
          <Text type="label">Default Max Output Tokens</Text>
          <div className="radan-scroll-x">
            <SegmentedControl
              label="Default Max Output Tokens"
              value={settings.defaultMaxTokensPreset}
              onChange={(val) =>
                onSaveSettings({ ...settings, defaultMaxTokensPreset: val as MaxTokensPreset })
              }
              size="sm"
            >
              <SegmentedControlItem value="4k" label="4K" />
              <SegmentedControlItem value="32k" label="32K" />
              <SegmentedControlItem value="128k" label="128K" />
              <SegmentedControlItem value="unlimited" label="Unlimited" />
            </SegmentedControl>
          </div>
        </VStack>

        <VStack gap={3}>
          <Text type="label">Unlimited Token Ceiling (Strata Global Profile)</Text>
          <div className="radan-scroll-x">
            <SegmentedControl
              label="Unlimited Token Ceiling"
              value={String(settings.unlimitedCeiling)}
              onChange={(val) =>
                onSaveSettings({
                  ...settings,
                  unlimitedCeiling: (Number(val) === 1048576 ? 1048576 : 262144) as UnlimitedCeiling,
                })
              }
              size="sm"
            >
              <SegmentedControlItem value="262144" label="256K (262,144)" />
              <SegmentedControlItem value="1048576" label="1M (1,048,576)" />
            </SegmentedControl>
          </div>
          <Text type="supporting" color="secondary">
            Used whenever Max Tokens or Model Context is set to Unlimited (safely clamped at runtime to active KV capacity).
          </Text>
        </VStack>

        <div className="radan-dialog-grid-2">
          <Selector
            label="Default Reasoning Effort"
            options={[
              { value: "off", label: "Off (No Thinking)" },
              { value: "low", label: "Low (Fast)" },
              { value: "medium", label: "Medium" },
              { value: "high", label: "High" },
            ]}
            value={settings.defaultReasoningEffort}
            onChange={(val) =>
              onSaveSettings({
                ...settings,
                defaultReasoningEffort: (val as GlobalSettings["defaultReasoningEffort"]) || "low",
              })
            }
          />

          <Selector
            label="Chat Turn Pagination"
            options={[
              { value: "10", label: "10 turns / page" },
              { value: "20", label: "20 turns / page" },
              { value: "50", label: "50 turns / page" },
              { value: "0", label: "Show All turns" },
            ]}
            value={String(settings.turnsPerPage)}
            onChange={(val) =>
              onSaveSettings({ ...settings, turnsPerPage: Number.parseInt(val, 10) || 0 })
            }
          />
        </div>

        <div className="radan-dialog-grid-2">
          <TextInput
            label="Default Temperature"
            value={settings.defaultTemperature}
            onChange={(val) => onSaveSettings({ ...settings, defaultTemperature: val })}
            placeholder="0.0"
          />

          <VStack gap={2}>
            <Text type="label">Studio Theme</Text>
            <SegmentedControl
              label="Studio Theme"
              value={themeMode}
              onChange={(val) => onChangeThemeMode(val === "light" ? "light" : "dark")}
              size="sm"
            >
              <SegmentedControlItem value="dark" label="Dark" />
              <SegmentedControlItem value="light" label="Light" />
            </SegmentedControl>
          </VStack>
        </div>

        <TextInput
          label="Server Bearer API Key (optional)"
          type="password"
          value={apiKey}
          onChange={onSaveApiKey}
          placeholder="Leave blank for local access..."
        />

        <HStack justify="end">
          <Button label="Done" variant="primary" onClick={() => onOpenChange(false)} />
        </HStack>
      </VStack>
    </Dialog>
  );
}
