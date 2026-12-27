import type {
  AnalyticsData,
  ChatSummary,
  DeleteProjectFilesResult,
  HealthData,
  MessageItem,
  ModelStatus,
  PendingPrompt,
  ProjectSummary,
  SettingsData,
  StepItem,
  Strictness,
  TestPermission,
  ThemeMode,
  UnwantedFileCandidate,
} from '../types'

const BASE = '/api/gui'

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let msg = `Request failed (${res.status})`
    try {
      const body = await res.json()
      if (body?.detail) msg = String(body.detail)
    } catch {
      /* ignore */
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export interface StreamHandlers {
  onUserMessage?: (msg: MessageItem) => void
  onStatus?: (label: string, route?: string) => void
  onStep?: (step: StepItem) => void
  onToken?: (text: string) => void
  onNotice?: (text: string) => void
  onPrompt?: (prompt: PendingPrompt) => void
  onResult?: (msg: MessageItem) => void
  onStopped?: () => void
  onError?: (message: string) => void
}

export const api = {
  health: () => req<HealthData>(`${BASE}/health`),

  getSettings: () => req<SettingsData>(`${BASE}/settings`),
  updateSettings: (payload: Partial<{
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
  }>) => req<SettingsData>(`${BASE}/settings`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }),
  reconnectModel: () => req<{ model: ModelStatus }>(`${BASE}/model/reconnect`, { method: 'POST' }),
  exportData: () => req<unknown>(`${BASE}/export`),
  deleteAllData: () => req<{ status: string }>(`${BASE}/data`, { method: 'DELETE' }),

  listProjects: async () => (await req<{ projects: ProjectSummary[] }>(`${BASE}/projects`)).projects,
  uploadProjectZip: (file: File, name?: string) => {
    const fd = new FormData()
    fd.append('archive', file)
    if (name) fd.append('name', name)
    return req<ProjectSummary>(`${BASE}/projects`, { method: 'POST', body: fd })
  },
  uploadProjectFolder: (files: FileList | File[], name?: string) => {
    const fd = new FormData()
    const list = Array.from(files)
    const folderName = name || (list[0] && 'webkitRelativePath' in list[0] && (list[0] as File & { webkitRelativePath: string }).webkitRelativePath.split('/')[0]) || 'project'
    fd.append('name', folderName)
    for (const f of list) {
      const rel = ('webkitRelativePath' in f && (f as File & { webkitRelativePath: string }).webkitRelativePath) || f.name
      fd.append('files', f)
      fd.append('paths', rel)
    }
    return req<ProjectSummary>(`${BASE}/projects`, { method: 'POST', body: fd })
  },
  reuploadProjectZip: (projectId: string, file: File) => {
    const fd = new FormData()
    fd.append('archive', file)
    return req<ProjectSummary>(`${BASE}/projects/${projectId}/reupload`, { method: 'POST', body: fd })
  },
  getProjectFiles: async (projectId: string) =>
    (await req<{ files: string[] }>(`${BASE}/projects/${projectId}/files`)).files,
  getProjectFile: (projectId: string, path: string) =>
    req<{ path: string; text: string }>(`${BASE}/projects/${projectId}/file?path=${encodeURIComponent(path)}`),
  getUnwantedFiles: async (projectId: string) =>
    (await req<{ files: UnwantedFileCandidate[] }>(`${BASE}/projects/${projectId}/unwanted`)).files,
  deleteProjectFile: (projectId: string, path: string) =>
    req<DeleteProjectFilesResult>(`${BASE}/projects/${projectId}/file?path=${encodeURIComponent(path)}`, {
      method: 'DELETE',
    }),
  deleteProjectFiles: (projectId: string, paths: string[]) =>
    req<DeleteProjectFilesResult>(`${BASE}/projects/${projectId}/files/delete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paths }),
    }),
  setProjectPermission: (projectId: string, permission: TestPermission) =>
    req<ProjectSummary>(`${BASE}/projects/${projectId}/permission`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ permission }),
    }),
  deleteProject: (projectId: string) =>
    req<{ deleted: boolean }>(`${BASE}/projects/${projectId}`, { method: 'DELETE' }),

  listChats: async (q = '') =>
    (await req<{ chats: ChatSummary[] }>(`${BASE}/chats${q ? `?q=${encodeURIComponent(q)}` : ''}`)).chats,
  createChat: (title = 'New chat', project_id: string | null = null) =>
    req<ChatSummary>(`${BASE}/chats`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, project_id }),
    }),
  getChat: (chatId: string) =>
    req<{
      chat: ChatSummary
      messages: MessageItem[]
      investigation: { awaiting_kind: PendingPrompt['kind']; candidates: PendingPrompt['candidates'] } | null
    }>(`${BASE}/chats/${chatId}`),
  updateChat: (chatId: string, patch: { title?: string; project_id?: string | null }) =>
    req<ChatSummary>(`${BASE}/chats/${chatId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }),
  deleteChat: (chatId: string) =>
    req<{ deleted: boolean }>(`${BASE}/chats/${chatId}`, { method: 'DELETE' }),
  stopChat: (chatId: string) =>
    req<{ stopped: boolean }>(`${BASE}/chats/${chatId}/stop`, { method: 'POST' }),

  patchDownloadUrl: (messageId: string) => `${BASE}/messages/${messageId}/patch`,

  getAnalytics: () => req<AnalyticsData>(`${BASE}/analytics`),

  getGate3Benchmarks: () => req<Record<string, unknown>>('/api/v3/benchmarks/gate3'),

  async streamMessage(
    chatId: string,
    payload: {
      content?: string
      strictness?: Strictness
      confirmed_symbol?: string
      reject_suggestion?: boolean
      permission_response?: 'allow' | 'deny'
      edit_from_message_id?: string
      retry_from_message_id?: string
    },
    handlers: StreamHandlers,
    signal?: AbortSignal,
  ): Promise<void> {
    const res = await fetch(`${BASE}/chats/${chatId}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    })
    if (!res.ok || !res.body) {
      let msg = `Stream failed (${res.status})`
      try {
        const b = await res.json()
        if (b?.detail) msg = String(b.detail)
      } catch {
        /* ignore */
      }
      throw new Error(msg)
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split('\n\n')
      buffer = blocks.pop() ?? ''

      for (const block of blocks) {
        if (!block.trim()) continue
        let event = 'message'
        let dataStr = ''
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) event = line.slice(6).trim()
          else if (line.startsWith('data:')) dataStr += line.slice(5).trim()
        }
        if (!dataStr) continue
        const data = JSON.parse(dataStr)
        switch (event) {
          case 'user_message':
            handlers.onUserMessage?.(data as MessageItem)
            break
          case 'status':
            handlers.onStatus?.(String(data.label ?? ''), data.route ? String(data.route) : undefined)
            break
          case 'step':
            handlers.onStep?.(data as StepItem)
            break
          case 'token':
            handlers.onToken?.(String(data.text ?? ''))
            break
          case 'notice':
            handlers.onNotice?.(String(data.text ?? ''))
            break
          case 'prompt':
            handlers.onPrompt?.(data as PendingPrompt)
            break
          case 'result':
            handlers.onResult?.(data as MessageItem)
            break
          case 'stopped':
            handlers.onStopped?.()
            break
          case 'error':
            handlers.onError?.(String(data.message ?? 'Unexpected error'))
            break
          default:
            break
        }
      }
    }
  },
}
