/**
 * Per-session settings switches. They are locked while a reply streams or an approval
 * waits: the server refuses a change then (409), since it could strand the paused call.
 */
import { SettingsIcon } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Switch } from "@/components/ui/switch"
import { useSession } from "@/stores/session"

export function SettingsPopover() {
  const settings = useSession((s) => s.settings)
  const updateSettings = useSession((s) => s.updateSettings)
  const locked = useSession((s) => s.chat.status === "streaming" || s.chat.status === "awaiting_approval")

  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="icon" aria-label="Settings">
          <SettingsIcon />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-72 space-y-4">
        <SettingRow
          id="setting-sandbox"
          label="Run generated code (sandboxed)"
          checked={settings.enable_sandbox}
          disabled={locked}
          onCheckedChange={(enable_sandbox) => void updateSettings({ enable_sandbox })}
        />
        <SettingRow
          id="setting-hitl"
          label="Approve each tool call"
          checked={settings.enable_hitl}
          disabled={locked}
          onCheckedChange={(enable_hitl) => void updateSettings({ enable_hitl })}
        />
        {locked && <p className="text-xs text-muted-foreground">Settings can change once the chat reply finishes.</p>}
      </PopoverContent>
    </Popover>
  )
}

function SettingRow(props: {
  id: string
  label: string
  checked: boolean
  disabled: boolean
  onCheckedChange: (checked: boolean) => void
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <label htmlFor={props.id} className="text-sm">
        {props.label}
      </label>
      <Switch
        id={props.id}
        checked={props.checked}
        disabled={props.disabled}
        onCheckedChange={props.onCheckedChange}
      />
    </div>
  )
}
