import { useEffect } from "react"
import { EmptyState } from "@/components/EmptyState"
import { TopBar } from "@/components/TopBar"
import { Workspace } from "@/components/Workspace"
import { Toaster } from "@/components/ui/sonner"
import { useSession } from "@/stores/session"

export default function App() {
  const profile = useSession((s) => s.profile)

  useEffect(() => {
    void useSession.getState().bootstrap()
  }, [])

  return (
    <div className="flex h-screen flex-col">
      {profile ? (
        <>
          <TopBar profile={profile} />
          <Workspace />
        </>
      ) : (
        <EmptyState />
      )}
      <Toaster position="bottom-right" />
    </div>
  )
}
