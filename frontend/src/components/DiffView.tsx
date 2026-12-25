import { useState } from 'react'
import { Check, Copy, Download } from 'lucide-react'

export function DiffView({
  diff,
  filePath,
  downloadUrl,
}: {
  diff: string
  filePath?: string | null
  downloadUrl?: string
}) {
  const [copied, setCopied] = useState(false)

  function copy() {
    navigator.clipboard?.writeText(diff).catch(() => {})
    setCopied(true)
    setTimeout(() => setCopied(false), 1600)
  }

  return (
    <div className="rg-code-frame">
      <div className="rg-code-bar">
        <span>{filePath ? `Diff · ${filePath}` : 'Unified diff'}</span>
        <div style={{ display: 'flex', gap: 4 }}>
          <button className="rg-mini-btn" type="button" onClick={copy} aria-label="Copy diff">
            {copied ? <Check size={14} /> : <Copy size={14} />}
            {copied ? 'Copied' : 'Copy diff'}
          </button>
          {downloadUrl && (
            <a className="rg-mini-btn" href={downloadUrl} download>
              <Download size={14} />
              Download file
            </a>
          )}
        </div>
      </div>
      <pre className="rg-code-pre">
        <code>
          {diff.split('\n').map((ln, i) => {
            let cls = 'rg-diff-line'
            if (ln.startsWith('+') && !ln.startsWith('+++')) cls += ' add'
            else if (ln.startsWith('-') && !ln.startsWith('---')) cls += ' del'
            else if (ln.startsWith('@@')) cls += ' hunk'
            return (
              <span key={i} className={cls}>
                {ln}
                {'\n'}
              </span>
            )
          })}
        </code>
      </pre>
    </div>
  )
}
