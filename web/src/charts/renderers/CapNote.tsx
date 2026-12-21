/** "Showing N of M columns" caption shown when a renderer caps how much it draws. */
export function CapNote({ shown, total }: { shown: number; total: number }) {
  if (shown >= total) return null
  return (
    <p className="num mb-2 text-xs text-muted-foreground">
      Showing {shown} of {total} columns
    </p>
  )
}
