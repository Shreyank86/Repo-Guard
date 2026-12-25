import { useEffect, useRef, useState } from 'react'
import { FolderGit2, RefreshCw, ShieldAlert, Trash2, Upload } from 'lucide-react'
import { api } from '../api/client'
import { CodeBlock } from '../components/CodeBlock'
import type { ProjectSummary, TestPermission } from '../types'

function formatBytes(n: number) {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / (1024 * 1024)).toFixed(2)} MB`
}

export function ProjectsPage({
  projects,
  onRefreshProjects,
  onToast,
}: {
  projects: ProjectSummary[]
  onRefreshProjects: () => Promise<void>
  onToast: (msg: string) => void
}) {
  const [selectedId, setSelectedId] = useState<string | null>(projects[0]?.id ?? null)
  const [files, setFiles] = useState<string[]>([])
  const [activeFile, setActiveFile] = useState<string | null>(null)
  const [fileText, setFileText] = useState('')
  const [busy, setBusy] = useState(false)
  const zipRef = useRef<HTMLInputElement>(null)
  const reupRef = useRef<HTMLInputElement>(null)

  const selected = projects.find((p) => p.id === selectedId) ?? projects[0] ?? null

  useEffect(() => {
    if (!selected) {
      setFiles([])
      setActiveFile(null)
      setFileText('')
      return
    }
    setSelectedId(selected.id)
    api.getProjectFiles(selected.id)
      .then((list) => {
        setFiles(list)
        const first = list.find((f) => f.endsWith('.py')) ?? list[0] ?? null
        setActiveFile(first)
      })
      .catch((err) => onToast(err.message))
  }, [selected?.id])

  useEffect(() => {
    if (!selected || !activeFile) {
      setFileText('')
      return
    }
    api.getProjectFile(selected.id, activeFile)
      .then((res) => setFileText(res.text))
      .catch((err) => onToast(err.message))
  }, [selected?.id, activeFile])

  async function uploadZip(file: File) {
    setBusy(true)
    try {
      const p = await api.uploadProjectZip(file)
      await onRefreshProjects()
      setSelectedId(p.id)
      onToast(`Uploaded ${p.name}.`)
    } catch (err) {
      onToast((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function reuploadZip(file: File) {
    if (!selected) return
    setBusy(true)
    try {
      await api.reuploadProjectZip(selected.id, file)
      await onRefreshProjects()
      const list = await api.getProjectFiles(selected.id)
      setFiles(list)
      onToast(`Re-indexed ${selected.name}.`)
    } catch (err) {
      onToast((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function changePermission(permission: TestPermission) {
    if (!selected) return
    try {
      await api.setProjectPermission(selected.id, permission)
      await onRefreshProjects()
      onToast('Updated test permission.')
    } catch (err) {
      onToast((err as Error).message)
    }
  }

  async function remove() {
    if (!selected) return
    if (!confirm(`Delete "${selected.name}" and its indexed files?`)) return
    try {
      await api.deleteProject(selected.id)
      await onRefreshProjects()
      setSelectedId(null)
      onToast(`Deleted ${selected.name}.`)
    } catch (err) {
      onToast((err as Error).message)
    }
  }

  return (
    <div className="rg-page-scroll">
      <div className="rg-page">
        <div className="rg-page-head">
          <div>
            <h1>Projects</h1>
            <p>Browse uploaded Python projects (originals stay untouched on disk).</p>
          </div>
          <div>
            <input
              ref={zipRef}
              type="file"
              accept=".zip"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) void uploadZip(f)
                e.target.value = ''
              }}
            />
            <button type="button" className="rg-btn primary" onClick={() => zipRef.current?.click()} disabled={busy}>
              <Upload size={15} />
              {busy ? 'Indexing…' : 'Upload ZIP'}
            </button>
          </div>
        </div>

        {projects.length === 0 ? (
          <div className="rg-prompt-card" style={{ padding: 32, textAlign: 'center', alignItems: 'center' }}>
            <FolderGit2 size={32} style={{ color: 'var(--muted)' }} />
            <strong>No projects uploaded yet</strong>
            <span style={{ color: 'var(--muted)' }}>
              Upload a Python ZIP archive to inspect files, run sandboxed tests, and fix bugs.
            </span>
          </div>
        ) : (
          <div className="rg-projects-split">
            <div className="rg-list" style={{ alignSelf: 'start' }}>
              {projects.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`rg-list-item ${selected?.id === p.id ? 'active' : ''}`}
                  onClick={() => setSelectedId(p.id)}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontWeight: 600, fontSize: 14, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                      {p.name}
                    </div>
                    <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                      {p.file_count} files · {formatBytes(p.size_bytes)} · {p.has_tests ? 'Has tests' : 'No tests'}
                    </div>
                  </div>
                </button>
              ))}
            </div>

            {selected && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14, minWidth: 0 }}>
                <div className="rg-setting-row">
                  <div>
                    <strong style={{ fontSize: 17 }}>{selected.name}</strong>
                    <div style={{ fontSize: 13, color: 'var(--muted)' }}>
                      {selected.file_count} files · {formatBytes(selected.size_bytes)} ·{' '}
                      {selected.has_tests ? 'Pytest tests detected' : 'No test files detected'}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                    <select
                      className="rg-select"
                      aria-label="Test execution permission"
                      value={selected.test_permission}
                      onChange={(e) => void changePermission(e.target.value as TestPermission)}
                    >
                      <option value="ask">Ask before running tests</option>
                      <option value="allow">Allow sandbox tests</option>
                      <option value="deny">Skip tests (Not verified)</option>
                    </select>
                    <input
                      ref={reupRef}
                      type="file"
                      accept=".zip"
                      hidden
                      onChange={(e) => {
                        const f = e.target.files?.[0]
                        if (f) void reuploadZip(f)
                        e.target.value = ''
                      }}
                    />
                    <button type="button" className="rg-btn" onClick={() => reupRef.current?.click()} disabled={busy}>
                      <RefreshCw size={14} />
                      Re-upload
                    </button>
                    <button type="button" className="rg-btn danger" onClick={remove}>
                      <Trash2 size={14} />
                      Delete
                    </button>
                  </div>
                </div>

                {selected.test_permission === 'allow' && (
                  <div className="rg-notice">
                    <ShieldAlert size={15} style={{ flexShrink: 0, marginTop: 2 }} />
                    <span>
                      Sandbox tests execute project code on a temp copy with blocked network sockets and a timeout. It is not full OS isolation.
                    </span>
                  </div>
                )}

                <div className="rg-viewer-grid">
                  <div className="rg-file-tree">
                    {files.map((f) => (
                      <button
                        key={f}
                        type="button"
                        className={`rg-file-btn ${activeFile === f ? 'active' : ''}`}
                        onClick={() => setActiveFile(f)}
                      >
                        {f}
                      </button>
                    ))}
                  </div>
                  <div style={{ padding: 12, overflow: 'auto', maxHeight: '62vh' }}>
                    {activeFile ? (
                      <CodeBlock
                        code={fileText}
                        title={`${activeFile} (read-only)`}
                        language={activeFile.endsWith('.py') ? 'python' : 'text'}
                      />
                    ) : (
                      <div style={{ color: 'var(--muted)', padding: 20 }}>Select a file to preview.</div>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
