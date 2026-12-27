export type Strictness = 'quick' | 'balanced' | 'strict'
export type ThemeMode = 'light' | 'dark' | 'system'
export type TestPermission = 'ask' | 'allow' | 'deny'
export type OutcomeBadgeKind = 'verified' | 'not_verified' | 'declined'

export interface ModelStatus {
  state: 'ready' | 'loading' | 'unavailable' | 'error'
  backend: 'simulated' | 'remote' | 'qwen'
  model_id: string
  revision: string
  prompt_version: string
  load_time_s?: number | null
  vram_used_mb?: number | null
  vram_total_mb?: number | null
  ram_used_mb?: number | null
  ram_total_mb?: number | null
  remote_url?: string | null
  last_error?: string | null
  is_simulated: boolean
}

export interface ProjectSummary {
  id: string
  name: string
  root_path: string
  stats: Record<string, number>
  size_bytes: number
  file_count: number
  test_permission: TestPermission
  has_tests: boolean
  created_at: number
  updated_at: number
}

export type UnwantedReason = 'empty' | 'backup_or_temp' | 'parse_error' | 'non_python'

export interface UnwantedFileCandidate {
  path: string
  reasons: UnwantedReason[]
  size_bytes: number
  language: string
}

export interface DeleteProjectFilesResult {
  project: ProjectSummary
  files: string[]
  deleted: string[]
}

export interface ChatSummary {
  id: string
  project_id: string | null
  project_name: string | null
  title: string
  created_at: number
  updated_at: number
}

export interface StepItem {
  step: number
  action: string
  title: string
  detail: string
  evidence_summary?: Record<string, unknown>
  timestamp?: number
}

export interface MessageItem {
  id: string
  chat_id: string
  role: 'user' | 'assistant'
  content: string
  route?: string | null
  status?: string | null
  outcome_badge?: OutcomeBadgeKind | null
  warning_text?: string | null
  diff_text?: string | null
  patched_file_path?: string | null
  has_patch_download?: boolean
  model_id?: string | null
  trimmed_notice?: string | null
  error_text?: string | null
  latency_ms?: number | null
  tokens_in?: number
  tokens_out?: number
  created_at: number
  steps: StepItem[]
}

export interface SuggestCandidate {
  qualname: string
  file: string
  line?: number
  name?: string
  combined_score?: number
}

export interface PendingPrompt {
  kind: 'test_permission' | 'ask' | 'suggest'
  message?: string
  question?: string
  candidates?: SuggestCandidate[]
  message_id?: string
}

export interface SettingsData {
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
  has_remote_token: boolean
  auto_fallback_local: boolean
  model: ModelStatus
}

export interface HealthData {
  status: 'ok' | 'degraded'
  ready: boolean
  live_llm?: boolean
  model_mode?: 'online' | 'offline' | 'simulated'
  checks: {
    api: boolean
    database: boolean
    controller: boolean
    model: boolean
  }
  model: ModelStatus
  dqn_loaded: boolean
}

export interface AnalyticsData {
  total_requests: number
  total_responses: number
  fixes_proposed: number
  verified: number
  not_verified: number
  declined: number
  avg_latency_ms: number
  avg_steps: number
  by_project: Array<{
    project: string
    requests: number
    verified: number
    not_verified: number
    declined: number
  }>
  over_time: Array<{
    date: string
    requests: number
    verified: number
    not_verified: number
    declined: number
  }>
}
