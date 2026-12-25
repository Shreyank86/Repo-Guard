import { useEffect, useRef, useState } from 'react'
import { Bug, FileCode2, FolderUp, Terminal } from 'lucide-react'
import { api } from '../api/client'
import { Composer } from '../components/Composer'
import { MessageItemView } from '../components/MessageItem'
import { StatusLine } from '../components/StatusLine'
import type {
  ChatSummary,
  MessageItem,
  PendingPrompt,
  ProjectSummary,
  StepItem,
  Strictness,
} from '../types'

export function ChatPage({
  chat,
  projects,
  defaultStrictness,
  onEnsureChat,
  onRefreshChats,
  onRefreshProjects,
  onToast,
}: {
  chat: ChatSummary | null
  projects: ProjectSummary[]
  defaultStrictness: Strictness
  onEnsureChat: (projectId?: string | null) => Promise<ChatSummary>
  onRefreshChats: () => Promise<void>
  onRefreshProjects: () => Promise<void>
  onToast: (msg: string) => void
}) {
  const [messages, setMessages] = useState<MessageItem[]>([])
  const [pendingPrompt, setPendingPrompt] = useState<PendingPrompt | null>(null)
  const [input, setInput] = useState('')
  const [strictness, setStrictness] = useState<Strictness>(defaultStrictness)
  const [streaming, setStreaming] = useState(false)
  const [liveStatus, setLiveStatus] = useState<string | null>(null)
  const [liveSteps, setLiveSteps] = useState<StepItem[]>([])
  const [liveTokens, setLiveTokens] = useState('')
  const [liveNotice, setLiveNotice] = useState('')
  const [uploading, setUploading] = useState(false)
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(chat?.project_id ?? null)
  const abortRef = useRef<AbortController | null>(null)
  const endRef = useRef<HTMLDivElement>(null)
  const activeChatIdRef = useRef<string | null>(chat?.id ?? null)

  useEffect(() => {
    setStrictness(defaultStrictness)
  }, [defaultStrictness])

  useEffect(() => {
    activeChatIdRef.current = chat?.id ?? null
    setSelectedProjectId(chat?.project_id ?? null)
    if (!chat) {
      setMessages([])
      setPendingPrompt(null)
      return
    }
    api.getChat(chat.id)
      .then((res) => {
        setMessages(res.messages)
        if (res.investigation) {
          setPendingPrompt({
            kind: res.investigation.awaiting_kind,
            candidates: res.investigation.candidates,
          })
        } else {
          setPendingPrompt(null)
        }
      })
      .catch((err) => onToast(err.message))
  }, [chat?.id])

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages.length, liveTokens, liveStatus])

  const activeProject = projects.find((p) => p.id === selectedProjectId) ?? null

  async function handleSelectProject(pid: string | null) {
    setSelectedProjectId(pid)
    if (chat) {
      try {
        await api.updateChat(chat.id, { project_id: pid })
        await onRefreshChats()
      } catch (err) {
        onToast((err as Error).message)
      }
    }
  }

  async function handleUploadZip(file: File) {
    setUploading(true)
    try {
      const p = await api.uploadProjectZip(file)
      await onRefreshProjects()
      setSelectedProjectId(p.id)
      if (chat) {
        await api.updateChat(chat.id, { project_id: p.id })
        await onRefreshChats()
      }
      onToast(`Indexed ${p.name} (${p.file_count} files).`)
    } catch (err) {
      onToast((err as Error).message)
    } finally {
      setUploading(false)
    }
  }

  async function handleUploadFolder(files: FileList) {
    setUploading(true)
    try {
      const p = await api.uploadProjectFolder(files)
      await onRefreshProjects()
      setSelectedProjectId(p.id)
      if (chat) {
        await api.updateChat(chat.id, { project_id: p.id })
        await onRefreshChats()
      }
      onToast(`Indexed ${p.name} (${p.file_count} files).`)
    } catch (err) {
      onToast((err as Error).message)
    } finally {
      setUploading(false)
    }
  }

  async function runSend(payload: {
    content?: string
    confirmed_symbol?: string
    reject_suggestion?: boolean
    permission_response?: 'allow' | 'deny'
    edit_from_message_id?: string
    retry_from_message_id?: string
  }) {
    const targetChat = chat ?? (await onEnsureChat(selectedProjectId))
    activeChatIdRef.current = targetChat.id
    if (selectedProjectId && targetChat.project_id !== selectedProjectId) {
      await api.updateChat(targetChat.id, { project_id: selectedProjectId })
    }

    setStreaming(true)
    setLiveStatus('Starting…')
    setLiveSteps([])
    setLiveTokens('')
    setLiveNotice('')
    setPendingPrompt(null)

    const ac = new AbortController()
    abortRef.current = ac

    try {
      await api.streamMessage(
        targetChat.id,
        { ...payload, strictness },
        {
          onUserMessage: (msg) => {
            setMessages((prev) => {
              if (payload.edit_from_message_id) {
                const idx = prev.findIndex((m) => m.id === payload.edit_from_message_id)
                return idx >= 0 ? [...prev.slice(0, idx), msg] : [...prev, msg]
              }
              if (payload.retry_from_message_id) {
                const idx = prev.findIndex((m) => m.id === payload.retry_from_message_id)
                return idx >= 0 ? [...prev.slice(0, idx), msg] : [...prev, msg]
              }
              return [...prev, msg]
            })
          },
          onStatus: (label) => setLiveStatus(label),
          onStep: (step) => setLiveSteps((prev) => [...prev, step]),
          onToken: (text) => setLiveTokens((prev) => prev + text),
          onNotice: (text) => setLiveNotice(text),
          onPrompt: (prompt) => setPendingPrompt(prompt),
          onResult: (msg) => {
            setMessages((prev) => [...prev, msg])
            setLiveTokens('')
            setLiveStatus(null)
            setLiveSteps([])
            setLiveNotice('')
          },
          onError: (message) => {
            onToast(message)
            setLiveStatus(null)
          },
        },
        ac.signal,
      )
      await onRefreshChats()
      await onRefreshProjects()
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        onToast((err as Error).message)
      }
    } finally {
      setStreaming(false)
      setLiveStatus(null)
      setLiveTokens('')
      abortRef.current = null
    }
  }

  function handleSendText() {
    const text = input.trim()
    if (!text) return
    setInput('')
    void runSend({ content: text })
  }

  async function handleStop() {
    if (activeChatIdRef.current) {
      await api.stopChat(activeChatIdRef.current).catch(() => {})
    }
    abortRef.current?.abort()
    setStreaming(false)
    setLiveStatus(null)
  }

  const starters = activeProject
    ? [
        { Icon: Bug, label: 'Find and fix a failing test', text: 'Run the tests, find what fails, and fix it.' },
        { Icon: FileCode2, label: 'Explain how this project works', text: 'Explain the structure and main functions in this project.' },
        { Icon: Terminal, label: 'Paste a traceback to debug', text: 'I hit this error — help me trace and fix it:\n' },
        { Icon: FolderUp, label: 'Check a specific function', text: 'Where is the main business logic defined and what edge cases exist?' },
      ]
    : [
        { Icon: Bug, label: 'Ask about a Python bug', text: 'Help me debug a function that returns negative totals on large discounts.' },
        { Icon: FileCode2, label: 'Learn how RepoGuard works', text: 'How do you verify bug fixes safely without guessing?' },
        { Icon: Terminal, label: 'Paste a traceback', text: 'Help me understand this Python traceback:\n' },
        { Icon: FolderUp, label: 'Attach a project to start', text: '' },
      ]

  return (
    <div className="rg-chat-shell">
      <div className="rg-messages-scroll">
        <div className="rg-messages-col">
          {messages.length === 0 && !streaming ? (
            <section className="rg-empty-chat">
              <h1>What are we debugging today?</h1>
              <p>
                {activeProject
                  ? `Project ${activeProject.name} is attached (${activeProject.file_count} files). Describe a bug, paste a traceback, or ask a question.`
                  : 'Attach a Python project (ZIP or folder) to investigate bugs, verify patches with tests, or ask about your code.'}
              </p>
              <div className="rg-starter-grid">
                {starters.map((s) => (
                  <button
                    key={s.label}
                    type="button"
                    className="rg-starter"
                    onClick={() => {
                      if (s.text) setInput(s.text)
                      else onToast('Use the Attach button below or drop a ZIP onto the input box.')
                    }}
                  >
                    <s.Icon size={17} />
                    <span>{s.label}</span>
                  </button>
                ))}
              </div>
            </section>
          ) : (
            <>
              {messages.map((m, i) => (
                <MessageItemView
                  key={m.id}
                  msg={m}
                  isLast={i === messages.length - 1 && !streaming}
                  pendingPrompt={pendingPrompt}
                  onEditResend={(id, newContent) =>
                    void runSend({ content: newContent, edit_from_message_id: id })
                  }
                  onRetry={(id) => void runSend({ retry_from_message_id: id })}
                  onPromptReply={(p) => void runSend(p)}
                />
              ))}

              {streaming && (
                <article className="rg-msg-assistant">
                  <div className="rg-msg-head">
                    <span>RepoGuard</span>
                  </div>
                  <StatusLine steps={liveSteps} liveLabel={liveStatus || 'Thinking…'} />
                  {liveNotice && <div className="rg-notice">{liveNotice}</div>}
                  {liveTokens && (
                    <div className="rg-md" style={{ whiteSpace: 'pre-wrap' }}>
                      {liveTokens}
                    </div>
                  )}
                </article>
              )}
            </>
          )}
          <div ref={endRef} />
        </div>
      </div>

      <Composer
        value={input}
        onChange={setInput}
        onSend={handleSendText}
        onStop={handleStop}
        streaming={streaming}
        activeProject={activeProject}
        projects={projects}
        onSelectProject={handleSelectProject}
        onUploadZip={handleUploadZip}
        onUploadFolder={handleUploadFolder}
        strictness={strictness}
        onStrictnessChange={setStrictness}
        uploading={uploading}
      />
    </div>
  )
}
