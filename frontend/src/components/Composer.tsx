import { useRef, useState } from 'react'
import { FolderGit2, Paperclip, Send, Square, X } from 'lucide-react'
import type { ProjectSummary, Strictness } from '../types'

export function Composer({
  value,
  onChange,
  onSend,
  onStop,
  streaming,
  activeProject,
  projects,
  onSelectProject,
  onUploadZip,
  onUploadFolder,
  strictness,
  onStrictnessChange,
  uploading,
}: {
  value: string
  onChange: (v: string) => void
  onSend: () => void
  onStop: () => void
  streaming: boolean
  activeProject: ProjectSummary | null
  projects: ProjectSummary[]
  onSelectProject: (id: string | null) => void
  onUploadZip: (file: File) => void
  onUploadFolder: (files: FileList) => void
  strictness: Strictness
  onStrictnessChange: (s: Strictness) => void
  uploading: boolean
}) {
  const zipRef = useRef<HTMLInputElement>(null)
  const dirRef = useRef<HTMLInputElement>(null)
  const [menuOpen, setMenuOpen] = useState(false)
  const [dragOver, setDragOver] = useState(false)

  function onKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      if (!streaming && value.trim()) onSend()
    }
  }

  function onDrop(e: React.DragEvent) {
    e.preventDefault()
    setDragOver(false)
    const file = e.dataTransfer.files?.[0]
    if (file && file.name.toLowerCase().endsWith('.zip')) {
      onUploadZip(file)
    }
  }

  return (
    <div className="rg-composer-outer">
      <div
        className={`rg-composer ${dragOver ? 'dragover' : ''}`}
        onDragOver={(e) => {
          e.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
      >
        <input
          ref={zipRef}
          type="file"
          accept=".zip"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) onUploadZip(f)
            e.target.value = ''
            setMenuOpen(false)
          }}
        />
        <input
          ref={dirRef}
          type="file"
          hidden
          {...({ webkitdirectory: '', directory: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
          onChange={(e) => {
            if (e.target.files?.length) onUploadFolder(e.target.files)
            e.target.value = ''
            setMenuOpen(false)
          }}
        />

        <textarea
          aria-label="Message RepoGuard"
          placeholder={
            activeProject
              ? `Ask about ${activeProject.name} or describe a bug to fix…`
              : 'Attach a Python project (or drop a ZIP) and ask anything…'
          }
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={onKeyDown}
          rows={2}
        />

        <div className="rg-composer-bar">
          <div className="rg-composer-left" style={{ position: 'relative' }}>
            <button
              type="button"
              className="rg-btn"
              style={{ padding: '5px 10px', fontSize: 13 }}
              onClick={() => setMenuOpen((v) => !v)}
              disabled={uploading}
            >
              <Paperclip size={14} />
              {uploading ? 'Indexing…' : 'Attach'}
            </button>

            {menuOpen && (
              <div
                style={{
                  position: 'absolute',
                  bottom: 'calc(100% + 8px)',
                  left: 0,
                  background: 'var(--surface)',
                  border: '1px solid var(--border)',
                  borderRadius: 10,
                  padding: 6,
                  minWidth: 220,
                  zIndex: 20,
                  boxShadow: '0 8px 24px rgba(0,0,0,0.12)',
                  display: 'grid',
                  gap: 2,
                }}
              >
                <button type="button" className="rg-list-item" style={{ border: 0, borderRadius: 6, padding: '7px 10px', fontSize: 13.5 }} onClick={() => zipRef.current?.click()}>
                  Upload ZIP archive…
                </button>
                <button type="button" className="rg-list-item" style={{ border: 0, borderRadius: 6, padding: '7px 10px', fontSize: 13.5 }} onClick={() => dirRef.current?.click()}>
                  Upload project folder…
                </button>
                {projects.length > 0 && (
                  <>
                    <div style={{ fontSize: 11.5, color: 'var(--muted)', padding: '6px 10px 2px', borderTop: '1px solid var(--border)', marginTop: 4 }}>
                      Existing projects
                    </div>
                    {projects.slice(0, 6).map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        className="rg-list-item"
                        style={{ border: 0, borderRadius: 6, padding: '6px 10px', fontSize: 13 }}
                        onClick={() => {
                          onSelectProject(p.id)
                          setMenuOpen(false)
                        }}
                      >
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                          <FolderGit2 size={13} />
                          {p.name}
                        </span>
                      </button>
                    ))}
                  </>
                )}
              </div>
            )}

            {activeProject && (
              <span className="rg-chip" title={`Active project: ${activeProject.name}`}>
                <FolderGit2 size={13} />
                <span>{activeProject.name}</span>
                <button
                  type="button"
                  aria-label="Detach project"
                  style={{ border: 0, background: 'transparent', padding: 0, display: 'inline-grid' }}
                  onClick={() => onSelectProject(null)}
                >
                  <X size={13} />
                </button>
              </span>
            )}
          </div>

          <div className="rg-composer-right">
            <select
              className="rg-select"
              aria-label="Strictness level"
              value={strictness}
              onChange={(e) => onStrictnessChange(e.target.value as Strictness)}
            >
              <option value="quick">Quick</option>
              <option value="balanced">Balanced</option>
              <option value="strict">Strict</option>
            </select>

            {streaming ? (
              <button type="button" className="rg-send-btn stop" onClick={onStop}>
                <Square size={13} fill="currentColor" />
                Stop
              </button>
            ) : (
              <button
                type="button"
                className="rg-send-btn"
                onClick={onSend}
                disabled={!value.trim() || uploading}
              >
                <Send size={14} />
                Send
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
