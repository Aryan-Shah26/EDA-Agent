import { PanelErrorBoundary } from "@/components/PanelErrorBoundary"
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable"
import { AgentFeedTab } from "@/pages/AgentFeedTab"
import { AnalysesTab } from "@/pages/AnalysesTab"
import { AutomlTab } from "@/pages/AutomlTab"
import { ChatPane } from "@/pages/ChatPane"
import { OverviewTab } from "@/pages/OverviewTab"
import { TargetTab } from "@/pages/TargetTab"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { type Tab, useSession } from "@/stores/session"

const TABS: { value: Tab; label: string }[] = [
  { value: "overview", label: "Overview" },
  { value: "target", label: "Target" },
  { value: "analyses", label: "Analyses" },
  { value: "automl", label: "AutoML" },
  { value: "feed", label: "Agent feed" },
]

const PANELS: Record<Tab, React.ReactNode> = {
  overview: <OverviewTab />,
  target: <TargetTab />,
  analyses: <AnalysesTab />,
  automl: <AutomlTab />,
  feed: <AgentFeedTab />,
}

/**
 * Chat on the left, canvas tabs on the right; the Agent feed tab shows its unread count.
 * Each panel has its own error boundary, so one page failing never blanks the app.
 */
export function Workspace() {
  const activeTab = useSession((s) => s.activeTab)
  const setTab = useSession((s) => s.setTab)
  const unread = useSession((s) => s.chat.unreadFeed)

  return (
    // react-resizable-panels v4 reads bare numbers as pixels, so sizes are percentage strings.
    <ResizablePanelGroup orientation="horizontal" className="min-h-0 flex-1">
      <ResizablePanel defaultSize="38%" minSize="25%">
        <PanelErrorBoundary>
          <ChatPane />
        </PanelErrorBoundary>
      </ResizablePanel>
      <ResizableHandle withHandle />
      <ResizablePanel defaultSize="62%" minSize="35%">
        <Tabs value={activeTab} onValueChange={(v) => setTab(v as Tab)} className="h-full gap-0">
          <TabsList variant="line" className="w-full shrink-0 justify-start border-b px-2">
            {TABS.map((t) => (
              <TabsTrigger key={t.value} value={t.value}>
                {t.label}
                {t.value === "feed" && unread > 0 && (
                  <span className="num rounded-full bg-primary px-1.5 text-[10px] text-primary-foreground">
                    {unread}
                  </span>
                )}
              </TabsTrigger>
            ))}
          </TabsList>
          {TABS.map((t) => (
            <TabsContent key={t.value} value={t.value} className="overflow-auto p-4 text-sm text-muted-foreground">
              <PanelErrorBoundary>{PANELS[t.value]}</PanelErrorBoundary>
            </TabsContent>
          ))}
        </Tabs>
      </ResizablePanel>
    </ResizablePanelGroup>
  )
}
