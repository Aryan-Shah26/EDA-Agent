/**
 * `text` results: `data` is Markdown (GitHub flavour). Styled with arbitrary-variant
 * utilities rather than a typography plugin, since only a handful of elements occur.
 *
 * The text is model output (chat answers, LLM processes), so it is treated as
 * untrusted: images are dropped (a remote image URL would fire a request on render)
 * and links open in a new tab without access to this page (`noopener noreferrer`).
 */
import ReactMarkdown, { type Components } from "react-markdown"
import remarkGfm from "remark-gfm"
import type { ProcessResult } from "@/api/types"

const STYLES = [
  "text-sm leading-relaxed",
  "[&_p]:my-2 [&_ul]:my-2 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:my-2 [&_ol]:list-decimal [&_ol]:pl-5",
  "[&_h1]:mt-4 [&_h1]:mb-2 [&_h1]:text-base [&_h1]:font-semibold",
  "[&_h2]:mt-4 [&_h2]:mb-2 [&_h2]:text-base [&_h2]:font-semibold",
  "[&_h3]:mt-3 [&_h3]:mb-1 [&_h3]:text-sm [&_h3]:font-semibold",
  "[&_a]:text-primary [&_a]:underline",
  "[&_code]:num [&_code]:rounded [&_code]:bg-muted [&_code]:px-1 [&_code]:text-xs",
  "[&_pre]:my-2 [&_pre]:overflow-x-auto [&_pre]:rounded-md [&_pre]:bg-muted [&_pre]:p-3 [&_pre_code]:bg-transparent [&_pre_code]:p-0",
  "[&_table]:my-2 [&_table]:border-collapse [&_th]:border [&_th]:px-2 [&_th]:py-1 [&_td]:border [&_td]:px-2 [&_td]:py-1",
].join(" ")

const DISALLOWED = ["img"]

const COMPONENTS: Components = {
  a: ({ node: _node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
}

export function TextResult({ result }: { result: ProcessResult }) {
  const text = typeof result.data === "string" ? result.data : JSON.stringify(result.data ?? "", null, 2)
  return (
    <div className={STYLES}>
      <ReactMarkdown remarkPlugins={[remarkGfm]} disallowedElements={DISALLOWED} components={COMPONENTS}>
        {text}
      </ReactMarkdown>
    </div>
  )
}
