import { useEffect, useRef, useState } from 'react'
import { FolderGit2, RefreshCw, SearchX, ShieldAlert, Trash2, Upload } from 'lucide-react'
import { api } from '../api/client'
import { CodeBlock } from '../components/CodeBlock'
import type { ProjectSummary, TestPermission, UnwantedReason } from '../types'

const REASON_LABELS: Record<UnwantedReason, string> = {
  empty: 'empty',
  backup_or_temp: 'temp',
  parse_error: 'syntax',
  non_python: 'non-py',
}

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
  const [fileFilter, setFileFilter] = useState('')
  const [selectedFiles, setSelectedFiles] = useState<Set<string>>(new Set())
  const [unwantedMap, setUnwantedMap] = useState<Record<string, UnwantedReason[]>>({})
  const [busy, setBusy] = useState(false)
  const [cleanupBusy, setCleanupBusy] = useState(false)
  const zipRef = useRef<HTMLInputElement>(null)
  const reupRef = useRef<HTMLInputElement>(null)

  const selected = projects.find((p) => p.id === selectedId) ?? projects[0] ?? null

  useEffect(() => {
    setSelectedFiles(new Set())
    setUnwantedMap({})
    setFileFilter('')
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

  function toggleFileSelection(path: string) {
    setSelectedFiles((prev) => {
      const next = new Set(prev)
      if (next.has(path)) next.delete(path)
      else next.add(path)
      return next
    })
  }

  async function scanUnwanted() {
    if (!selected) return
    setCleanupBusy(true)
    try {
      const candidates = await api.getUnwantedFiles(selected.id)
      const map: Record<string, UnwantedReason[]> = {}
      const nextSelected = new Set<string>()
      for (const item of candidates) {
        map[item.path] = item.reasons
        nextSelected.add(item.path)
      }
      setUnwantedMap(map)
      setSelectedFiles(nextSelected)
      if (candidates.length === 0) {
        onToast('No unwanted files detected.')
      } else {
        onToast(`Selected ${candidates.length} unwanted file${candidates.length === 1 ? '' : 's'} for review.`)
      }
    } catch (err) {
      onToast((err as Error).message)
    } finally {
      setCleanupBusy(false)
    }
  }

  async function deleteSelectedFiles(paths: string[]) {
    if (!selected || paths.length === 0) return
    const label = paths.length === 1 ? `"${paths[0]}"` : `${paths.length} selected files`
    if (
      !confirm(
        `Delete ${label} from the uploaded copy of "${selected.name}" and re-index? Originals on disk stay untouched.`,
      )
    ) {
      return
    }
    setCleanupBusy(true)
    try {
      const res =
        paths.length === 1
          ? await api.deleteProjectFile(selected.id, paths[0])
          : await api.deleteProjectFiles(selected.id, paths)
      const deletedSet = new Set(res.deleted)
      setFiles(res.files)
      setSelectedFiles((prev) => {
        const next = new Set(prev)
        for (const d of deletedSet) next.delete(d)
        return next
      })
      setUnwantedMap((prev) => {
        const next = { ...prev }
        for (const d of deletedSet) delete next[d]
        return next
      })
      if (activeFile && deletedSet.has(activeFile)) {
        const nextActive = res.files.find((f) => f.endsWith('.py')) ?? res.files[0] ?? null
        setActiveFile(nextActive)
      }
      await onRefreshProjects()
      onToast(`Deleted ${res.deleted.length} file${res.deleted.length === 1 ? '' : 's'} and re-indexed.`)
    } catch (err) {
      onToast((err as Error).message)
    } finally {
      setCleanupBusy(false)
    }
  }

  const visibleFiles = fileFilter.trim()
    ? files.filter((f) => f.toLowerCase().includes(fileFilter.trim().toLowerCase()))
    : files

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

                <div className="rg-cleanup-bar">
                  <input
                    type="search"
                    className="rg-cleanup-input"
                    placeholder="Filter files…"
                    aria-label="Filter project files"
                    value={fileFilter}
                    onChange={(e) => setFileFilter(e.target.value)}
                  />
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                    <button
                      type="button"
                      className="rg-btn"
                      onClick={() => void scanUnwanted()}
                      disabled={cleanupBusy || busy || files.length === 0}
                    >
                      <SearchX size={14} />
                      Find unwanted
                    </button>
                    {selectedFiles.size > 0 && (
                      <>
                        <button
                          type="button"
                          className="rg-btn"
                          onClick={() => setSelectedFiles(new Set())}
                          disabled={cleanupBusy}
                        >
                          Clear ({selectedFiles.size})
                        </button>
                        <button
                          type="button"
                          className="rg-btn danger"
                          onClick={() => void deleteSelectedFiles(Array.from(selectedFiles))}
                          disabled={cleanupBusy || busy}
                        >
                          <Trash2 size={14} />
                          Delete selected ({selectedFiles.size})
                        </button>
                      </>
                    )}
                  </div>
                </div>

                <div className="rg-viewer-grid">
                  <div className="rg-file-tree">
                    {visibleFiles.map((f) => {
                      const reasons = unwantedMap[f]
                      return (
                        <div key={f} className={`rg-file-row ${activeFile === f ? 'active' : ''}`}>
                          <input
                            type="checkbox"
                            aria-label={`Select ${f}`}
                            checked={selectedFiles.has(f)}
                            onChange={() => toggleFileSelection(f)}
                          />
                          <button
                            type="button"
                            className="rg-file-btn"
                            onClick={() => setActiveFile(f)}
                          >
                            {f}
                          </button>
                          {reasons && reasons.length > 0 && (
                            <span className="rg-file-tag" title={reasons.join(', ')}>
                              {REASON_LABELS[reasons[0]]}
                            </span>
                          )}
                        </div>
                      )
                    })}
                    {visibleFiles.length === 0 && (
                      <div style={{ color: 'var(--muted)', fontSize: 12.5, padding: 8 }}>
                        No files match filter.
                      </div>
                    )}
                  </div>
                  <div style={{ padding: 12, overflow: 'auto', maxHeight: '62vh' }}>
                    {activeFile ? (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                        <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                          <button
                            type="button"
                            className="rg-btn danger"
                            onClick={() => void deleteSelectedFiles([activeFile])}
                            disabled={cleanupBusy || busy}
                          >
                            <Trash2 size={14} />
                            Delete file
                          </button>
                        </div>
                        <CodeBlock
                          code={fileText}
                          title={`${activeFile} (read-only)`}
                          language={activeFile.endsWith('.py') ? 'python' : 'text'}
                        />
                      </div>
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
