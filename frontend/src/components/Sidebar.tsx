import { useMemo } from 'react'
import { NavLink } from 'react-router-dom'
import {
  BarChart3,
  FolderGit2,
  Info,
  PanelLeftClose,
  PanelLeftOpen,
  Pencil,
  Plus,
  Search,
  Settings,
  Trash2,
  X,
} from 'lucide-react'
import type { ChatSummary } from '../types'

function groupChatsByDate(chats: ChatSummary[]) {
  const now = new Date()
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  const startYesterday = startToday - 86400_000
  const startWeek = startToday - 7 * 86400_000

  const groups: Array<{ label: string; items: ChatSummary[] }> = [
    { label: 'Today', items: [] },
    { label: 'Yesterday', items: [] },
    { label: 'Previous 7 days', items: [] },
    { label: 'Older', items: [] },
  ]
  for (const c of chats) {
    const ms = c.updated_at * 1000
    if (ms >= startToday) groups[0].items.push(c)
    else if (ms >= startYesterday) groups[1].items.push(c)
    else if (ms >= startWeek) groups[2].items.push(c)
    else groups[3].items.push(c)
  }
  return groups.filter((g) => g.items.length > 0)
}

export function Sidebar({
  chats,
  activeChatId,
  searchQuery,
  onSearchChange,
  onNewChat,
  onRenameChat,
  onDeleteChat,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  profileName,
  profileInitials,
  profileRole,
}: {
  chats: ChatSummary[]
  activeChatId?: string
  searchQuery: string
  onSearchChange: (q: string) => void
  onNewChat: () => void
  onRenameChat: (chat: ChatSummary) => void
  onDeleteChat: (chat: ChatSummary) => void
  collapsed: boolean
  onToggleCollapse: () => void
  mobileOpen: boolean
  onCloseMobile: () => void
  profileName: string
  profileInitials: string
  profileRole?: string
}) {
  const groups = useMemo(() => groupChatsByDate(chats), [chats])

  return (
    <aside className="rg-sidebar" aria-label="Main navigation">
      <div className="rg-brand-row">
        {!collapsed && (
          <div className="rg-brand">
            <span className="rg-brand-mark">RG</span>
            <span>RepoGuard</span>
          </div>
        )}
        <button
          type="button"
          className="rg-icon-btn rg-desktop-only"
          onClick={onToggleCollapse}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? <PanelLeftOpen size={18} /> : <PanelLeftClose size={18} />}
        </button>
        {mobileOpen && (
          <button
            type="button"
            className="rg-icon-btn rg-mobile-only"
            onClick={onCloseMobile}
            aria-label="Close sidebar"
          >
            <X size={18} />
          </button>
        )}
      </div>

      <button
        type="button"
        className="rg-new-chat"
        onClick={onNewChat}
        title="New chat"
        style={{ justifyContent: collapsed ? 'center' : 'flex-start' }}
      >
        <Plus size={16} />
        {!collapsed && <span>New chat</span>}
      </button>

      {!collapsed && (
        <>
          <div className="rg-search-wrap">
            <Search size={14} aria-hidden="true" />
            <input
              type="search"
              className="rg-search-input"
              placeholder="Search chats…"
              aria-label="Search chats"
              value={searchQuery}
              onChange={(e) => onSearchChange(e.target.value)}
            />
          </div>

          <div className="rg-history">
            {groups.length === 0 ? (
              <div style={{ fontSize: 13, color: 'var(--muted)', padding: '14px 8px' }}>
                {searchQuery ? 'No matching chats.' : 'Your conversations will appear here.'}
              </div>
            ) : (
              groups.map((g) => (
                <div key={g.label}>
                  <div className="rg-group-label">{g.label}</div>
                  {g.items.map((c) => (
                    <div
                      key={c.id}
                      className={`rg-chat-row ${activeChatId === c.id ? 'active' : ''}`}
                    >
                      <NavLink
                        to={`/chat/${c.id}`}
                        className="rg-chat-link"
                        onClick={onCloseMobile}
                      >
                        <span className="rg-chat-title">{c.title}</span>
                        {c.project_name && (
                          <span className="rg-chat-proj">{c.project_name}</span>
                        )}
                      </NavLink>
                      <div className="rg-chat-actions">
                        <button
                          type="button"
                          className="rg-icon-btn"
                          style={{ width: 26, height: 26 }}
                          aria-label={`Rename ${c.title}`}
                          onClick={() => onRenameChat(c)}
                        >
                          <Pencil size={13} />
                        </button>
                        <button
                          type="button"
                          className="rg-icon-btn"
                          style={{ width: 26, height: 26 }}
                          aria-label={`Delete ${c.title}`}
                          onClick={() => onDeleteChat(c)}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              ))
            )}
          </div>
        </>
      )}

      {collapsed && <div style={{ flex: 1 }} />}

      <nav className="rg-side-nav" aria-label="Workspace pages">
        <NavLink to="/projects" className="rg-nav-link" title="Projects" onClick={onCloseMobile} style={{ justifyContent: collapsed ? 'center' : 'flex-start' }}>
          <FolderGit2 size={17} />
          {!collapsed && <span>Projects</span>}
        </NavLink>
        <NavLink to="/analytics" className="rg-nav-link" title="Analytics" onClick={onCloseMobile} style={{ justifyContent: collapsed ? 'center' : 'flex-start' }}>
          <BarChart3 size={17} />
          {!collapsed && <span>Analytics</span>}
        </NavLink>
        <NavLink to="/about" className="rg-nav-link" title="About" onClick={onCloseMobile} style={{ justifyContent: collapsed ? 'center' : 'flex-start' }}>
          <Info size={17} />
          {!collapsed && <span>About</span>}
        </NavLink>
        <NavLink to="/settings" className="rg-nav-link" title="Settings" onClick={onCloseMobile} style={{ justifyContent: collapsed ? 'center' : 'flex-start' }}>
          <Settings size={17} />
          {!collapsed && <span>Settings</span>}
        </NavLink>
      </nav>

      <NavLink
        to="/settings"
        className="rg-profile-link"
        title={profileName}
        onClick={onCloseMobile}
        style={{ justifyContent: collapsed ? 'center' : 'flex-start' }}
      >
        <span className="rg-avatar">{profileInitials || 'DV'}</span>
        {!collapsed && (
          <div style={{ minWidth: 0 }}>
            <div style={{ fontSize: 13.5, fontWeight: 500, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {profileName}
            </div>
            <div style={{ fontSize: 11.5, color: 'var(--muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {profileRole || 'Developer'}
            </div>
          </div>
        )}
      </NavLink>
    </aside>
  )
}
