/**
 * Per-session settings switches. They are locked while a reply streams or an approval
 * waits: the server refuses a change then (409), since it could strand the paused call.
 * The Groq key field sends a visitor's own key once; the server keeps it for this
 * session only and never sends it back, so the field is cleared after saving.
 */
import { useState, type FormEvent } from "react"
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
        <GroqKeyField locked={locked} />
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

function GroqKeyField({ locked }: { locked: boolean }) {
  const custom = useSession((s) => s.settings.custom_groq_key)
  const setGroqKey = useSession((s) => s.setGroqKey)
  const clearGroqKey = useSession((s) => s.clearGroqKey)
  const [draft, setDraft] = useState("")
  const [saving, setSaving] = useState(false)

  async function onSubmit(e: FormEvent) {
    e.preventDefault()
    setSaving(true)
    if (await setGroqKey(draft.trim())) setDraft("")
    setSaving(false)
  }

  return (
    <form onSubmit={onSubmit} className="space-y-2 border-t pt-3">
      <label htmlFor="setting-groq-key" className="text-sm">
        Your Groq API key (optional)
      </label>
      <div className="flex gap-2">
        <input
          id="setting-groq-key"
          type="password"
          autoComplete="off"
          spellCheck={false}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder={custom ? "Replace your key" : "gsk_..."}
          disabled={locked || saving}
          className="h-8 min-w-0 flex-1 rounded-md border bg-transparent px-2 text-sm text-foreground outline-none placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 disabled:opacity-50"
        />
        <Button type="submit" disabled={locked || saving || !draft.trim()}>
          {saving ? "Checking" : "Save"}
        </Button>
      </div>
      <p className="text-xs text-muted-foreground">
        {custom ? "Using your key for this session." : "Using the demo key."} Your key is kept in server memory
        for this session only and is never stored or shown again.
      </p>
      {custom && (
        <Button type="button" variant="ghost" size="sm" disabled={locked} onClick={() => void clearGroqKey()}>
          Remove my key
        </Button>
      )}
    </form>
  )
}
