import { Component, useCallback, useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { HashRouter, Route, Routes, useLocation, useNavigate, useParams } from 'react-router-dom'
import { AlertTriangle, CheckCircle2, Menu, RefreshCw, Settings, X, XCircle } from 'lucide-react'
import { api } from './api/client'
import { Sidebar } from './components/Sidebar'
import { AboutPage } from './pages/AboutPage'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { ChatPage } from './pages/ChatPage'
import { ProjectsPage } from './pages/ProjectsPage'
import { SettingsPage } from './pages/SettingsPage'
import type { ChatSummary, HealthData, ProjectSummary, SettingsData, Strictness, ThemeMode } from './types'

function applyTheme(mode: ThemeMode) {
  const resolved =
    mode === 'system'
      ? window.matchMedia('(prefers-color-scheme: dark)').matches
        ? 'dark'
        : 'light'
      : mode
  document.documentElement.dataset.theme = resolved
}

function Shell() {
  const [chats, setChats] = useState<ChatSummary[]>([])
  const [projects, setProjects] = useState<ProjectSummary[]>([])
  const [settings, setSettings] = useState<SettingsData | null>(null)
  const [health, setHealth] = useState<HealthData | null>(null)
  const [healthOpen, setHealthOpen] = useState(false)
  const [healthRefreshing, setHealthRefreshing] = useState(false)
  const healthWrapRef = useRef<HTMLDivElement>(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [toast, setToast] = useState('')
  const [renameTarget, setRenameTarget] = useState<ChatSummary | null>(null)
  const [renameDraft, setRenameDraft] = useState('')
  const nav = useNavigate()
  const location = useLocation()
  const { chatId } = useParams()

  const activeChatId = location.pathname.startsWith('/chat/')
    ? location.pathname.split('/chat/')[1]
    : chatId

  const showToast = useCallback((msg: string) => {
    setToast(msg)
  }, [])

  useEffect(() => {
    if (!toast) return
    const t = setTimeout(() => setToast(''), 4200)
    return () => clearTimeout(t)
  }, [toast])

  const refreshChats = useCallback(async (q = searchQuery) => {
    const list = await api.listChats(q)
    setChats(list)
  }, [searchQuery])

  const refreshProjects = useCallback(async () => {
    setProjects(await api.listProjects())
  }, [])

  const refreshSettings = useCallback(async () => {
    const s = await api.getSettings()
    setSettings(s)
    applyTheme(s.theme)
  }, [])

  const refreshHealth = useCallback(async () => {
    setHealthRefreshing(true)
    try {
      setHealth(await api.health())
    } catch {
      setHealth(null)
    } finally {
      setHealthRefreshing(false)
    }
  }, [])

  useEffect(() => {
    if (!healthOpen) return
    const onDocClick = (e: MouseEvent) => {
      if (healthWrapRef.current && !healthWrapRef.current.contains(e.target as Node)) {
        setHealthOpen(false)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setHealthOpen(false)
    }
    document.addEventListener('mousedown', onDocClick)
    window.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDocClick)
      window.removeEventListener('keydown', onKey)
    }
  }, [healthOpen])

  useEffect(() => {
    void refreshProjects().catch((e) => showToast(e.message))
    void refreshSettings().catch((e) => showToast(e.message))
    void refreshHealth()
    const id = setInterval(() => void refreshHealth(), 10000)
    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    void refreshChats(searchQuery).catch((e) => showToast(e.message))
  }, [searchQuery])

  useEffect(() => {
    if (!settings) return
    applyTheme(settings.theme)
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const onChange = () => applyTheme(settings.theme)
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [settings?.theme])

  async function ensureChat(projectId: string | null = null): Promise<ChatSummary> {
    const c = await api.createChat('New chat', projectId)
    await refreshChats('')
    nav(`/chat/${c.id}`)
    return c
  }

  async function handleNewChat() {
    const c = await api.createChat('New chat', null)
    await refreshChats('')
    setMobileOpen(false)
    nav(`/chat/${c.id}`)
  }

  async function handleSaveSettings(
    patch: Partial<{
      profile_name: string
      profile_initials: string
      profile_email: string
      profile_role: string
      profile_org: string
      profile_bio: string
      theme: ThemeMode
      default_strictness: Strictness
      remote_url: string
      remote_token: string
      auto_fallback_local: boolean
    }>,
  ) {
    const s = await api.updateSettings(patch)
    setSettings(s)
    applyTheme(s.theme)
    void refreshHealth()
  }

  async function handleDeleteChat(c: ChatSummary) {
    if (!confirm(`Delete chat "${c.title}"?`)) return
    try {
      await api.deleteChat(c.id)
      await refreshChats()
      if (activeChatId === c.id) nav('/')
      showToast('Chat deleted.')
    } catch (err) {
      showToast((err as Error).message)
    }
  }

  async function handleRenameSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (!renameTarget || !renameDraft.trim()) return
    try {
      await api.updateChat(renameTarget.id, { title: renameDraft.trim() })
      setRenameTarget(null)
      await refreshChats()
      showToast('Chat renamed.')
    } catch (err) {
      showToast((err as Error).message)
    }
  }

  async function handleResetAll() {
    try {
      await api.deleteAllData()
      await refreshChats('')
      await refreshProjects()
      await refreshSettings()
      nav('/')
      showToast('All local data cleared.')
    } catch (err) {
      showToast((err as Error).message)
    }
  }

  const activeChat = chats.find((c) => c.id === activeChatId) ?? null
  const model = health?.model ?? settings?.model
  const isSimulated = Boolean(model?.is_simulated || model?.backend === 'simulated')
  const liveLlm = Boolean(health?.live_llm ?? (model?.state === 'ready' && !isSimulated))
  const modelMode = health?.model_mode ?? (isSimulated ? 'simulated' : model?.backend === 'remote' ? 'online' : 'offline')
  const checks = {
    api: health?.checks?.api ?? Boolean(health || settings),
    database: health?.checks?.database ?? Boolean(settings),
    controller: health?.checks?.controller ?? Boolean(health?.dqn_loaded),
    model: liveLlm,
  }
  const isChecking = !health && !settings
  const allGood = Boolean(checks.api && checks.database && checks.controller && checks.model)
  const modelLoading = model?.state === 'loading'
  const statusLabel = isChecking
    ? 'Checking systems…'
    : allGood
      ? `Ready · ${modelMode === 'online' ? 'Online model' : 'Offline model'}`
      : modelLoading
        ? 'Warming up model…'
        : isSimulated
          ? 'LLM not connected'
          : 'Attention needed'
  const dotCls = isChecking || modelLoading || isSimulated ? 'loading' : allGood ? 'ready' : 'error'

  const missingItems: string[] = []
  if (!checks.api) missingItems.push('API server is unreachable')
  if (!checks.database) missingItems.push('Database connection failed')
  if (!checks.controller) missingItems.push('RL controller checkpoint is not loaded (using rule fallback)')
  if (!checks.model) {
    if (modelLoading) {
      missingItems.push('Local Qwen2.5-Coder-7B model is downloading/loading into GPU memory')
    } else if (isSimulated) {
      missingItems.push('No live Qwen2.5-Coder-7B LLM is connected (currently using the offline dev simulator). Add your Colab URL for online inference or enable local fallback in Settings.')
    } else {
      missingItems.push(model?.last_error || 'Language model is unavailable — check your Colab URL or enable local fallback in Settings')
    }
  }

  const pageTitle = location.pathname.startsWith('/projects')
    ? 'Projects'
    : location.pathname.startsWith('/analytics')
      ? 'Analytics'
      : location.pathname.startsWith('/settings')
        ? 'Settings'
        : location.pathname.startsWith('/about')
          ? 'About'
          : activeChat?.title || 'Chat'

  return (
    <div className={`rg-shell ${collapsed ? 'collapsed' : ''} ${mobileOpen ? 'mobile-open' : ''}`}>
      {mobileOpen && (
        <div
          style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.4)', zIndex: 35 }}
          onClick={() => setMobileOpen(false)}
          aria-hidden="true"
        />
      )}

      <Sidebar
        chats={chats}
        activeChatId={activeChatId}
        searchQuery={searchQuery}
        onSearchChange={setSearchQuery}
        onNewChat={() => void handleNewChat()}
        onRenameChat={(c) => {
          setRenameTarget(c)
          setRenameDraft(c.title)
        }}
        onDeleteChat={(c) => void handleDeleteChat(c)}
        collapsed={collapsed}
        onToggleCollapse={() => setCollapsed((v) => !v)}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
        profileName={settings?.profile_name ?? 'Developer'}
        profileInitials={settings?.profile_initials ?? 'DV'}
        profileRole={settings?.profile_role || 'Developer'}
      />

      <main className="rg-main">
        <header className="rg-topbar">
          <div className="rg-topbar-left">
            <button
              type="button"
              className="rg-icon-btn rg-mobile-only"
              aria-label="Open navigation"
              onClick={() => setMobileOpen(true)}
            >
              <Menu size={18} />
            </button>
            <span className="rg-topbar-title">{pageTitle}</span>
          </div>
          <div ref={healthWrapRef} style={{ position: 'relative' }}>
            <button
              type="button"
              className="rg-status-pill"
              onClick={() => {
                void refreshHealth()
                setHealthOpen((v) => !v)
              }}
              aria-expanded={healthOpen}
              aria-label="System health status"
            >
              <span className={`rg-dot ${dotCls}`} aria-hidden="true" />
              {statusLabel}
            </button>
            {healthOpen && (
              <div className="rg-health-popover" role="dialog" aria-label="Live system status">
                <div className="rg-health-head">
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 14 }}>System Status</div>
                    <div style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                      {allGood
                        ? 'Everything is operational and ready.'
                        : `${missingItems.length} item${missingItems.length === 1 ? '' : 's'} need attention.`}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 4 }}>
                    <button
                      type="button"
                      className="rg-icon-btn"
                      style={{ width: 28, height: 28 }}
                      aria-label="Refresh status"
                      onClick={() => void refreshHealth()}
                    >
                      <RefreshCw size={14} className={healthRefreshing ? 'rg-spin' : ''} />
                    </button>
                    <button
                      type="button"
                      className="rg-icon-btn"
                      style={{ width: 28, height: 28 }}
                      aria-label="Close status popup"
                      onClick={() => setHealthOpen(false)}
                    >
                      <X size={14} />
                    </button>
                  </div>
                </div>

                <div className="rg-health-list">
                  {[
                    { label: 'API endpoints', ok: checks.api, okText: 'Online', badText: 'Unreachable', warn: false },
                    { label: 'Database', ok: checks.database, okText: 'Connected', badText: 'Unavailable', warn: false },
                    { label: 'RL Controller', ok: checks.controller, okText: 'Ready', badText: 'Rule fallback', warn: true },
                    {
                      label: 'Language model',
                      ok: checks.model,
                      okText: modelMode === 'online' ? 'Online (Colab)' : 'Offline (Local)',
                      badText: modelLoading
                        ? 'Loading…'
                        : isSimulated
                          ? 'Not connected'
                          : 'Unavailable',
                      warn: modelLoading || isSimulated,
                    },
                    {
                      label: 'Inference mode',
                      ok: checks.model,
                      okText: modelMode === 'online' ? 'Online · Remote Colab' : 'Offline · Local GPU',
                      badText: isSimulated ? 'Offline · Simulator' : modelMode === 'online' ? 'Online (offline/error)' : 'Offline (not loaded)',
                      warn: isSimulated || modelLoading,
                    },
                  ].map((item) => (
                    <div key={item.label} className="rg-health-row">
                      <span>{item.label}</span>
                      <span
                        className="rg-health-val"
                        style={{
                          color: item.ok
                            ? 'var(--verified)'
                            : item.warn
                              ? 'var(--unverified)'
                              : 'var(--declined)',
                        }}
                      >
                        {item.ok ? (
                          <CheckCircle2 size={13} aria-hidden="true" />
                        ) : item.warn ? (
                          <AlertTriangle size={13} aria-hidden="true" />
                        ) : (
                          <XCircle size={13} aria-hidden="true" />
                        )}
                        {item.ok ? item.okText : item.badText}
                      </span>
                    </div>
                  ))}
                </div>

                {missingItems.length > 0 ? (
                  <div className="rg-health-note">
                    {missingItems.map((msg, i) => (
                      <div key={i}>{msg}</div>
                    ))}
                    <button
                      type="button"
                      className="rg-btn"
                      style={{ marginTop: 8, width: '100%', justifyContent: 'center', fontSize: 13, padding: '6px 10px' }}
                      onClick={() => {
                        setHealthOpen(false)
                        nav('/settings')
                      }}
                    >
                      <Settings size={13} />
                      Configure in Settings
                    </button>
                  </div>
                ) : (
                  <div className="rg-health-note ok">
                    All endpoints, storage, RL policy, and model inference are healthy and ready.
                  </div>
                )}
              </div>
            )}
          </div>
        </header>

        <Routes>
          <Route
            path="/"
            element={
              <ChatPage
                chat={null}
                projects={projects}
                defaultStrictness={settings?.default_strictness ?? 'balanced'}
                onEnsureChat={ensureChat}
                onRefreshChats={() => refreshChats()}
                onRefreshProjects={refreshProjects}
                onToast={showToast}
              />
            }
          />
          <Route
            path="/chat/:chatId"
            element={
              <ChatPage
                chat={activeChat}
                projects={projects}
                defaultStrictness={settings?.default_strictness ?? 'balanced'}
                onEnsureChat={ensureChat}
                onRefreshChats={() => refreshChats()}
                onRefreshProjects={refreshProjects}
                onToast={showToast}
              />
            }
          />
          <Route
            path="/projects"
            element={
              <ProjectsPage
                projects={projects}
                onRefreshProjects={refreshProjects}
                onToast={showToast}
              />
            }
          />
          <Route path="/analytics" element={<AnalyticsPage onToast={showToast} />} />
          <Route
            path="/settings"
            element={
              settings ? (
                <SettingsPage
                  settings={settings}
                  projects={projects}
                  onSaveSettings={handleSaveSettings}
                  onRefreshProjects={refreshProjects}
                  onResetAll={handleResetAll}
                  onToast={showToast}
                />
              ) : (
                <div className="rg-page-scroll"><p style={{ color: 'var(--muted)' }}>Loading settings…</p></div>
              )
            }
          />
          <Route path="/about" element={<AboutPage />} />
        </Routes>
      </main>

      {renameTarget && (
        <div className="rg-backdrop" onClick={() => setRenameTarget(null)}>
          <form
            className="rg-dialog"
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleRenameSubmit}
          >
            <h2 style={{ margin: 0, fontSize: 18 }}>Rename chat</h2>
            <label className="rg-field">
              <span>Title</span>
              <input
                autoFocus
                value={renameDraft}
                onChange={(e) => setRenameDraft(e.target.value)}
                maxLength={120}
                required
              />
            </label>
            <div className="rg-prompt-btns" style={{ justifyContent: 'flex-end' }}>
              <button type="button" className="rg-btn" onClick={() => setRenameTarget(null)}>
                Cancel
              </button>
              <button type="submit" className="rg-btn primary" disabled={!renameDraft.trim()}>
                Save
              </button>
            </div>
          </form>
        </div>
      )}

      {toast && (
        <div className="rg-toast" role="status" aria-live="polite">
          {toast}
        </div>
      )}
    </div>
  )
}

class AppBoundary extends Component<{ children: ReactNode }, { err: Error | null }> {
  state: { err: Error | null } = { err: null }

  static getDerivedStateFromError(err: Error) {
    return { err }
  }

  render() {
    if (this.state.err) {
      return (
        <div style={{ padding: 32, maxWidth: 520, margin: '10vh auto', fontFamily: 'var(--font-sans)' }}>
          <h1 style={{ fontSize: 20, margin: '0 0 8px' }}>Something went wrong</h1>
          <p style={{ color: 'var(--muted)', margin: '0 0 16px' }}>{this.state.err.message}</p>
          <button type="button" className="rg-btn primary" onClick={() => window.location.reload()}>
            Reload workspace
          </button>
        </div>
      )
    }
    return this.props.children
  }
}

export function App() {
  return (
    <AppBoundary>
      <HashRouter>
        <Shell />
      </HashRouter>
    </AppBoundary>
  )
}
