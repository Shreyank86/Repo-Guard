import { useState } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'
import type { StepItem } from '../types'

function RejectedDraft({ evidence }: { evidence?: Record<string, unknown> }) {
  if (!evidence?.rejected) return null
  const cause = typeof evidence.rejected_cause === 'string' ? evidence.rejected_cause : ''
  const diff = typeof evidence.rejected_diff === 'string' ? evidence.rejected_diff : ''
  const file = typeof evidence.rejected_file === 'string' ? evidence.rejected_file : ''
  if (!cause && !diff) return null

  return (
    <div
      style={{
        marginTop: 6,
        padding: '8px 10px',
        borderRadius: 7,
        border: '1px solid color-mix(in srgb, var(--declined) 30%, var(--border))',
        background: 'var(--declined-bg)',
        fontSize: 12.5,
      }}
    >
      <div style={{ fontWeight: 600, color: 'var(--declined)', marginBottom: cause || diff ? 4 : 0 }}>
        Rejected draft (not applied){file ? ` · ${file}` : ''}
      </div>
      {cause && (
        <div style={{ color: 'var(--ink)', marginBottom: diff ? 6 : 0 }}>
          <strong>Model cause:</strong> {cause}
        </div>
      )}
      {diff && (
        <pre
          className="rg-code-pre"
          style={{
            background: 'var(--code-bg)',
            border: '1px solid var(--border)',
            borderRadius: 6,
            padding: '8px 10px',
            fontSize: 12,
            maxHeight: 240,
            overflow: 'auto',
          }}
        >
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
      )}
    </div>
  )
}

export function StatusLine({
  steps,
  liveLabel,
  latencyMs,
}: {
  steps: StepItem[]
  liveLabel?: string | null
  latencyMs?: number | null
}) {
  const [open, setOpen] = useState(false)

  if (liveLabel) {
    return (
      <div>
        <button
          type="button"
          className="rg-status-line"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
        >
          <span className="rg-pulse" aria-hidden="true" />
          <span>{liveLabel}</span>
          {steps.length > 0 && (open ? <ChevronDown size={14} /> : <ChevronRight size={14} />)}
        </button>
        {open && steps.length > 0 && (
          <div className="rg-steps-panel">
            {steps.map((s) => (
              <div key={s.step} className="rg-step-row">
                <strong>{s.title}</strong>
                <span>{s.detail}</span>
                <RejectedDraft evidence={s.evidence_summary} />
              </div>
            ))}
          </div>
        )}
      </div>
    )
  }

  if (!steps.length) return null
  const secs = latencyMs ? ` · ${(latencyMs / 1000).toFixed(1)}s` : ''

  return (
    <div>
      <button
        type="button"
        className="rg-status-line"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
      >
        {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        <span>Show steps ({steps.length}){secs}</span>
      </button>
      {open && (
        <div className="rg-steps-panel">
          {steps.map((s) => (
            <div key={s.step} className="rg-step-row">
              <strong>{s.step}. {s.title}</strong>
              <span>{s.detail}</span>
              <RejectedDraft evidence={s.evidence_summary} />
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
