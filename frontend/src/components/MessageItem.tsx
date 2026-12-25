import { useMemo, useState } from 'react'
import { AlertTriangle, Check, Copy, Pencil, RotateCcw } from 'lucide-react'
import { marked } from 'marked'
import type { MessageItem, PendingPrompt } from '../types'
import { api } from '../api/client'
import { CodeBlock } from './CodeBlock'
import { DiffView } from './DiffView'
import { OutcomeBadge } from './OutcomeBadge'
import { StatusLine } from './StatusLine'

function renderMarkdownBlocks(text: string): React.ReactNode[] {
  const parts: React.ReactNode[] = []
  const re = /```([a-zA-Z0-9_-]*)\r?\n([\s\S]*?)```/g
  let last = 0
  let m: RegExpExecArray | null
  let k = 0
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) {
      const md = text.slice(last, m.index)
      parts.push(
        <div
          key={k++}
          className="rg-md"
          dangerouslySetInnerHTML={{ __html: marked.parse(md, { async: false }) as string }}
        />,
      )
    }
    parts.push(<CodeBlock key={k++} language={m[1] || 'text'} code={m[2].replace(/\n$/, '')} />)
    last = m.index + m[0].length
  }
  if (last < text.length) {
    const md = text.slice(last)
    parts.push(
      <div
        key={k++}
        className="rg-md"
        dangerouslySetInnerHTML={{ __html: marked.parse(md, { async: false }) as string }}
      />,
    )
  }
  return parts
}

export function MessageItemView({
  msg,
  isLast,
  pendingPrompt,
  onEditResend,
  onRetry,
  onPromptReply,
}: {
  msg: MessageItem
  isLast: boolean
  pendingPrompt?: PendingPrompt | null
  onEditResend: (messageId: string, newContent: string) => void
  onRetry: (messageId: string) => void
  onPromptReply: (payload: {
    confirmed_symbol?: string
    reject_suggestion?: boolean
    permission_response?: 'allow' | 'deny'
  }) => void
}) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(msg.content)
  const [copied, setCopied] = useState(false)

  const blocks = useMemo(() => renderMarkdownBlocks(msg.content), [msg.content])

  if (msg.role === 'user') {
    if (editing) {
      return (
        <div className="rg-msg-user-wrap">
          <div className="rg-prompt-card" style={{ width: 'min(100%, 620px)' }}>
            <textarea
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              rows={3}
              style={{ width: '100%', border: '1px solid var(--border)', borderRadius: 8, padding: 8, background: 'var(--bg)' }}
              aria-label="Edit message"
            />
            <div className="rg-prompt-btns">
              <button
                type="button"
                className="rg-btn primary"
                onClick={() => {
                  setEditing(false)
                  if (draft.trim()) onEditResend(msg.id, draft.trim())
                }}
              >
                Save & resend
              </button>
              <button type="button" className="rg-btn" onClick={() => setEditing(false)}>
                Cancel
              </button>
            </div>
          </div>
        </div>
      )
    }

    return (
      <div className="rg-msg-user-wrap">
        <div className="rg-msg-user">{msg.content}</div>
        <div className="rg-msg-actions">
          <button
            type="button"
            className="rg-mini-btn"
            onClick={() => {
              setDraft(msg.content)
              setEditing(true)
            }}
            aria-label="Edit and resend message"
          >
            <Pencil size={12} />
            Edit
          </button>
        </div>
      </div>
    )
  }

  return (
    <article className="rg-msg-assistant">
      <div className="rg-msg-head">
        <span>RepoGuard</span>
        {msg.outcome_badge && <OutcomeBadge kind={msg.outcome_badge} />}
        {msg.status === 'stopped' && (
          <span style={{ fontSize: 12.5, color: 'var(--muted)', fontWeight: 500 }}>Stopped</span>
        )}
      </div>

      {msg.trimmed_notice && (
        <div className="rg-notice">
          <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{msg.trimmed_notice}</span>
        </div>
      )}

      {msg.error_text && (
        <div className="rg-notice error">
          <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{msg.error_text}</span>
        </div>
      )}

      <div>{blocks}</div>

      {msg.diff_text && (
        <DiffView
          diff={msg.diff_text}
          filePath={msg.patched_file_path}
          downloadUrl={msg.has_patch_download ? api.patchDownloadUrl(msg.id) : undefined}
        />
      )}

      {isLast && pendingPrompt?.kind === 'test_permission' && (
        <div className="rg-prompt-card">
          <div className="rg-prompt-btns">
            <button
              type="button"
              className="rg-btn primary"
              onClick={() => onPromptReply({ permission_response: 'allow' })}
            >
              Allow tests for this project
            </button>
            <button
              type="button"
              className="rg-btn"
              onClick={() => onPromptReply({ permission_response: 'deny' })}
            >
              Skip tests (mark fixes Not verified)
            </button>
          </div>
        </div>
      )}

      {isLast && pendingPrompt?.kind === 'suggest' && pendingPrompt.candidates && (
        <div className="rg-prompt-card">
          <div className="rg-prompt-btns">
            {pendingPrompt.candidates.map((c) => (
              <button
                key={c.qualname}
                type="button"
                className="rg-btn primary"
                onClick={() => onPromptReply({ confirmed_symbol: c.qualname })}
              >
                Use <code>{c.qualname}</code>
                <span style={{ opacity: 0.85, fontSize: 12 }}>({c.file})</span>
              </button>
            ))}
            <button
              type="button"
              className="rg-btn"
              onClick={() => onPromptReply({ reject_suggestion: true })}
            >
              None of these
            </button>
          </div>
        </div>
      )}

      <StatusLine steps={msg.steps} latencyMs={msg.latency_ms} />

      <div className="rg-msg-actions">
        <button
          type="button"
          className="rg-mini-btn"
          onClick={() => {
            navigator.clipboard?.writeText(msg.content).catch(() => {})
            setCopied(true)
            setTimeout(() => setCopied(false), 1500)
          }}
        >
          {copied ? <Check size={12} /> : <Copy size={12} />}
          {copied ? 'Copied' : 'Copy'}
        </button>
        <button type="button" className="rg-mini-btn" onClick={() => onRetry(msg.id)}>
          <RotateCcw size={12} />
          Retry
        </button>
      </div>
    </article>
  )
}
