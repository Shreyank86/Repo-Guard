import { useEffect, useState } from 'react'
import { CheckCircle2, Download, RefreshCw, Shield, Sliders, Trash2, User } from 'lucide-react'
import { api } from '../api/client'
import type { ProjectSummary, SettingsData, Strictness, TestPermission, ThemeMode } from '../types'

type SectionTab = 'profile' | 'preferences' | 'model' | 'data'

export function SettingsPage({
  settings,
  projects,
  onSaveSettings,
  onRefreshProjects,
  onResetAll,
  onToast,
}: {
  settings: SettingsData
  projects: ProjectSummary[]
  onSaveSettings: (patch: Partial<{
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
  }>) => Promise<void>
  onRefreshProjects: () => Promise<void>
  onResetAll: () => Promise<void>
  onToast: (msg: string) => void
}) {
  const [tab, setTab] = useState<SectionTab>('profile')
  const [name, setName] = useState(settings.profile_name)
  const [initials, setInitials] = useState(settings.profile_initials)
  const [email, setEmail] = useState(settings.profile_email || '')
  const [role, setRole] = useState(settings.profile_role || '')
  const [org, setOrg] = useState(settings.profile_org || '')
  const [bio, setBio] = useState(settings.profile_bio || '')
  const [remoteUrl, setRemoteUrl] = useState(settings.remote_url || '')
  const [remoteToken, setRemoteToken] = useState('')
  const [autoFallback, setAutoFallback] = useState(settings.auto_fallback_local ?? true)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    setName(settings.profile_name)
    setInitials(settings.profile_initials)
    setEmail(settings.profile_email || '')
    setRole(settings.profile_role || '')
    setOrg(settings.profile_org || '')
    setBio(settings.profile_bio || '')
    setRemoteUrl(settings.remote_url || '')
    setAutoFallback(settings.auto_fallback_local ?? true)
  }, [settings])

  async function saveProfile(e: React.FormEvent) {
    e.preventDefault()
    setSaving(true)
    try {
      const cleanName = name.trim() || 'Developer'
      const derivedInit =
        initials.trim().slice(0, 3).toUpperCase() ||
        cleanName.split(/\s+/).map((w) => w[0]).join('').slice(0, 2).toUpperCase() ||
        'DV'
      await onSaveSettings({
        profile_name: cleanName,
        profile_initials: derivedInit,
        profile_email: email.trim(),
        profile_role: role.trim(),
        profile_org: org.trim(),
        profile_bio: bio.trim(),
      })
      onToast('Profile updated.')
    } finally {
      setSaving(false)
    }
  }

  async function saveModel(e: React.FormEvent) {
    e.preventDefault()
    setSaving(true)
    try {
      await onSaveSettings({
        remote_url: remoteUrl.trim(),
        auto_fallback_local: autoFallback,
        ...(remoteToken ? { remote_token: remoteToken.trim() } : {}),
      })
      setRemoteToken('')
      onToast('Inference settings saved.')
    } finally {
      setSaving(false)
    }
  }

  async function reconnect() {
    setSaving(true)
    try {
      const res = await api.reconnectModel()
      onToast(res.model.state === 'ready' ? 'Endpoint connected and ready.' : `Status: ${res.model.state}`)
    } catch (err) {
      onToast((err as Error).message)
    } finally {
      setSaving(false)
    }
  }

  async function exportChats() {
    try {
      const data = await api.exportData()
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `repoguard-export-${new Date().toISOString().slice(0, 10)}.json`
      a.click()
      URL.revokeObjectURL(url)
      onToast('Exported workspace JSON.')
    } catch (err) {
      onToast((err as Error).message)
    }
  }

  async function deleteAll() {
    if (!confirm('Delete all chats, projects, and settings? This cannot be undone.')) return
    await onResetAll()
  }

  const m = settings.model
  const navItems: Array<{ id: SectionTab; label: string; Icon: typeof User }> = [
    { id: 'profile', label: 'Profile', Icon: User },
    { id: 'preferences', label: 'Preferences', Icon: Sliders },
    { id: 'model', label: 'Model & Inference', Icon: RefreshCw },
    { id: 'data', label: 'Permissions & Data', Icon: Shield },
  ]

  return (
    <div className="rg-page-scroll">
      <div className="rg-page" style={{ maxWidth: 960 }}>
        <div className="rg-page-head">
          <div>
            <h1>Settings</h1>
            <p>Manage your account details, workspace preferences, and model routing.</p>
          </div>
        </div>

        <div className="rg-settings-layout">
          <nav className="rg-settings-nav" aria-label="Settings sections">
            {navItems.map(({ id, label, Icon }) => (
              <button
                key={id}
                type="button"
                className={`rg-settings-tab ${tab === id ? 'active' : ''}`}
                onClick={() => setTab(id)}
              >
                <Icon size={16} />
                <span>{label}</span>
              </button>
            ))}
          </nav>

          <div className="rg-settings-body">
            {tab === 'profile' && (
              <form className="rg-card" onSubmit={saveProfile}>
                <div className="rg-card-head">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
                    <span className="rg-avatar" style={{ width: 48, height: 48, fontSize: 16 }}>
                      {initials || 'DV'}
                    </span>
                    <div>
                      <h2 style={{ margin: 0, fontSize: 17 }}>{name || 'Developer'}</h2>
                      <span style={{ fontSize: 13.5, color: 'var(--muted)' }}>
                        {[role, org].filter(Boolean).join(' · ') || 'Personal details'}
                      </span>
                    </div>
                  </div>
                </div>

                <div className="rg-grid-2">
                  <label className="rg-field">
                    <span>Full name</span>
                    <input value={name} onChange={(e) => setName(e.target.value)} maxLength={60} placeholder="Your name…" />
                  </label>
                  <label className="rg-field">
                    <span>Initials</span>
                    <input value={initials} onChange={(e) => setInitials(e.target.value)} maxLength={3} placeholder="DV" />
                  </label>
                  <label className="rg-field">
                    <span>Email address</span>
                    <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} maxLength={120} placeholder="you@company.com" />
                  </label>
                  <label className="rg-field">
                    <span>Role / Title</span>
                    <input value={role} onChange={(e) => setRole(e.target.value)} maxLength={80} placeholder="Backend Engineer…" />
                  </label>
                  <label className="rg-field">
                    <span>Team / Organization</span>
                    <input value={org} onChange={(e) => setOrg(e.target.value)} maxLength={80} placeholder="Optional…" />
                  </label>
                </div>

                <label className="rg-field" style={{ maxWidth: '100%' }}>
                  <span>Bio / Coding notes</span>
                  <textarea
                    rows={3}
                    value={bio}
                    onChange={(e) => setBio(e.target.value)}
                    maxLength={300}
                    placeholder="Preferred Python version, testing conventions, or team notes…"
                    style={{ padding: '8px 11px', borderRadius: 7, border: '1px solid var(--border)', background: 'var(--surface)', resize: 'vertical' }}
                  />
                </label>

                <div className="rg-card-foot">
                  <button type="submit" className="rg-btn primary" disabled={saving}>
                    {saving ? 'Saving…' : 'Save profile'}
                  </button>
                </div>
              </form>
            )}

            {tab === 'preferences' && (
              <div className="rg-card">
                <div className="rg-card-head">
                  <h2 style={{ margin: 0, fontSize: 17 }}>Appearance &amp; Behavior</h2>
                </div>

                <div className="rg-pref-row">
                  <div>
                    <div style={{ fontWeight: 500 }}>Theme</div>
                    <div style={{ fontSize: 13.5, color: 'var(--muted)' }}>Choose how RepoGuard looks across windows.</div>
                  </div>
                  <select
                    className="rg-select"
                    aria-label="Theme"
                    value={settings.theme}
                    onChange={(e) => void onSaveSettings({ theme: e.target.value as ThemeMode })}
                  >
                    <option value="system">Match system</option>
                    <option value="light">Light</option>
                    <option value="dark">Dark</option>
                  </select>
                </div>

                <div className="rg-pref-row">
                  <div>
                    <div style={{ fontWeight: 500 }}>Verification strictness</div>
                    <div style={{ fontSize: 13.5, color: 'var(--muted)' }}>Controls how cautious the agent is before proposing a patch.</div>
                  </div>
                  <select
                    className="rg-select"
                    aria-label="Default strictness"
                    value={settings.default_strictness}
                    onChange={(e) => void onSaveSettings({ default_strictness: e.target.value as Strictness })}
                  >
                    <option value="quick">Quick — faster replies</option>
                    <option value="balanced">Balanced — recommended</option>
                    <option value="strict">Strict — highest certainty</option>
                  </select>
                </div>
              </div>
            )}

            {tab === 'model' && (
              <form className="rg-card" onSubmit={saveModel}>
                <div className="rg-card-head" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                  <div>
                    <h2 style={{ margin: 0, fontSize: 17 }}>Inference Routing</h2>
                    <span style={{ fontSize: 13.5, color: 'var(--muted)' }}>
                      Remote Colab endpoint is tried first, with automatic local fallback when enabled.
                    </span>
                  </div>
                  <span className="rg-badge verified" style={{ background: m.state === 'ready' ? 'var(--verified-bg)' : 'var(--unverified-bg)', color: m.state === 'ready' ? 'var(--verified)' : 'var(--unverified)' }}>
                    <CheckCircle2 size={13} />
                    {m.state === 'ready' ? 'Ready' : m.state}
                  </span>
                </div>

                <div className="rg-stat-bar">
                  <div><span>Model</span><strong>{m.model_id}</strong></div>
                  <div><span>Route</span><strong>{m.backend === 'remote' ? 'Remote Colab' : m.backend === 'qwen' ? 'Local GPU' : 'Offline Dev'}</strong></div>
                  {m.vram_used_mb != null && m.vram_total_mb != null && (
                    <div><span>VRAM</span><strong>{(m.vram_used_mb / 1024).toFixed(1)} / {(m.vram_total_mb / 1024).toFixed(1)} GB</strong></div>
                  )}
                  {m.ram_used_mb != null && m.ram_total_mb != null && (
                    <div><span>System RAM</span><strong>{(m.ram_used_mb / 1024).toFixed(1)} / {(m.ram_total_mb / 1024).toFixed(1)} GB</strong></div>
                  )}
                </div>

                {m.last_error && <div className="rg-notice error">{m.last_error}</div>}

                <label className="rg-field" style={{ maxWidth: '100%' }}>
                  <span>Primary Remote Endpoint URL (Google Colab)</span>
                  <input
                    type="url"
                    autoComplete="off"
                    spellCheck={false}
                    placeholder="https://your-tunnel.trycloudflare.com"
                    value={remoteUrl}
                    onChange={(e) => setRemoteUrl(e.target.value)}
                  />
                </label>

                <label className="rg-field" style={{ maxWidth: '100%' }}>
                  <span>Bearer Token (optional)</span>
                  <input
                    type="password"
                    autoComplete="off"
                    placeholder={settings.has_remote_token ? 'Saved — leave blank to keep' : 'Optional access token'}
                    value={remoteToken}
                    onChange={(e) => setRemoteToken(e.target.value)}
                  />
                </label>

                <label style={{ display: 'flex', alignItems: 'flex-start', gap: 10, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={autoFallback}
                    onChange={(e) => setAutoFallback(e.target.checked)}
                    style={{ marginTop: 4 }}
                  />
                  <span>
                    <strong style={{ display: 'block', fontSize: 14, fontWeight: 500 }}>
                      Fall back to local Qwen2.5-Coder-7B if Colab is unreachable
                    </strong>
                    <span style={{ fontSize: 13, color: 'var(--muted)' }}>
                      Always tries the remote Colab endpoint first. Downloads and loads the local model only if remote access fails.
                    </span>
                  </span>
                </label>

                <div className="rg-card-foot" style={{ display: 'flex', gap: 10 }}>
                  <button type="submit" className="rg-btn primary" disabled={saving}>
                    {saving ? 'Saving…' : 'Save connection'}
                  </button>
                  <button type="button" className="rg-btn" onClick={reconnect} disabled={saving}>
                    <RefreshCw size={14} />
                    Test endpoint
                  </button>
                </div>
              </form>
            )}

            {tab === 'data' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
                <div className="rg-card">
                  <div className="rg-card-head">
                    <h2 style={{ margin: 0, fontSize: 17 }}>Project Test Permissions</h2>
                    <span style={{ fontSize: 13.5, color: 'var(--muted)' }}>
                      Tests execute project code in a temporary copy with blocked network sockets and a timeout (not full isolation).
                    </span>
                  </div>
                  {projects.length === 0 ? (
                    <span style={{ fontSize: 14, color: 'var(--muted)' }}>No projects uploaded yet.</span>
                  ) : (
                    <div className="rg-list">
                      {projects.map((p) => (
                        <div key={p.id} className="rg-list-item">
                          <span style={{ fontWeight: 500 }}>{p.name}</span>
                          <select
                            className="rg-select"
                            aria-label={`Test permission for ${p.name}`}
                            value={p.test_permission}
                            onChange={async (e) => {
                              await api.setProjectPermission(p.id, e.target.value as TestPermission)
                              await onRefreshProjects()
                              onToast(`Updated permission for ${p.name}.`)
                            }}
                          >
                            <option value="ask">Ask first</option>
                            <option value="allow">Allow tests</option>
                            <option value="deny">Skip tests</option>
                          </select>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="rg-card">
                  <div className="rg-card-head">
                    <h2 style={{ margin: 0, fontSize: 17 }}>Workspace Data</h2>
                    <span style={{ fontSize: 13.5, color: 'var(--muted)' }}>
                      Export conversations as JSON or remove all stored projects and chats.
                    </span>
                  </div>
                  <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                    <button type="button" className="rg-btn" onClick={exportChats}>
                      <Download size={14} />
                      Export history
                    </button>
                    <button type="button" className="rg-btn danger" onClick={deleteAll}>
                      <Trash2 size={14} />
                      Clear all data
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
