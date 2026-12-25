import { useState } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'
import type { StepItem } from '../types'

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
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
