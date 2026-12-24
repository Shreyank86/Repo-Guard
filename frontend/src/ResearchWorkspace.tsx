import { Replay } from './Replay'
import { useEffect, useRef, useState } from 'react'
import { FolderGit2, Upload, ShieldCheck, Scale } from 'lucide-react'
import { Brand, Citation, Dialog, Markdown, SourceCode } from './ui'
import type { Evidence } from './model'

type Repo = { id: string; name: string; files: string[]; stats: { symbols: number; chunks: number } }
type Health = { generator: string; dqn_available: boolean; cognito: boolean }
type LevelSide = {
  level: number | null; status: string; answer: string; claims_total: number;
  claims_verified: number; claims_refuted: number; claims_uncertain: number;
  verified_ratio: number; verdicts: string[]; abstained?: boolean
}
type Comparison = {
  without_model: LevelSide;
  with_model: LevelSide;
  improvement: { hallucination_avoided: boolean; refuted_reduced: number; verified_gained: number; verdict_summary: string };
}
type WebCheck = { title: string; summary: string; url: string }
type Answer = {
  id: string; question: string; answer: string; actions: string[]; verdicts: string[];
  evidence: Evidence[]; policy: string; risk: number; model: string; status: string;
  comparison?: Comparison; justification?: string[]; web_check?: WebCheck | null;
}

function statusPill(status: string) {
  if (status === 'verified') return <span className="pill pill-good">Verified</span>
  if (status === 'abstained') return <span className="pill pill-good">Abstained safely</span>
  if (status === 'hallucination') return <span className="pill pill-bad">Hallucination</span>
  return <span className="pill pill-warn">Unverified</span>
}

function cardTone(status: string) {
  if (status === 'verified' || status === 'abstained') return 'compare-card good'
  if (status === 'hallucination') return 'compare-card bad'
  return 'compare-card'
}

async function api<T>(path: string, method = 'GET', body?: BodyInit): Promise<T> {
  const res = await fetch('/api/' + path, {
    method, body, headers: {
      'x-repoguard': 'workspace',
      ...(typeof body === 'string' ? { 'Content-Type': 'application/json' } : {})
    }
  })
  if (res.status === 401) { window.location.assign('/auth/login'); throw Error('Sign-in required.') }
  if (!res.ok) {
    const msg = await res.json().catch(() => ({}))
    throw Error(typeof msg.detail === 'string' ? msg.detail : 'The request failed. Try again.')
  }
  return res.json()
}

export function ResearchWorkspace() {
  const [health, setHealth] = useState<Health>(), [repos, setRepos] = useState<Repo[]>([])
  const [id, select] = useState(''), [answers, setAnswers] = useState<Answer[]>([])
  const [question, setQuestion] = useState(''), [policy, setPolicy] = useState('dqn'), [risk, setRisk] = useState('1')
  const [busy, setBusy] = useState(false), [error, setError] = useState('')
  const [source, setSource] = useState<{ path: string; text: string; highlight?: Evidence }>()
  const picker = useRef<HTMLInputElement>(null)
  const repo = repos.find(r => r.id === id)
  useEffect(() => {
    let active = true
    async function init() {
      const h = await api<Health>('session', 'POST')
      const rows = await api<Repo[]>('repositories')
      if (active) {
        setHealth(h)
        if (!h.dqn_available) setPolicy('rule_based')
        setRepos(rows); select(rows[0]?.id ?? '')
      }
    }
    init().catch(e => setError(e.message))
    return () => { active = false }
  }, [])
  useEffect(() => {
    setAnswers([])
    setQuestion('')
  }, [id])
  async function task(fn: () => Promise<void>) {
    setBusy(true); setError('')
    try { await fn() } catch (e) { setError(e instanceof Error ? e.message : 'Request failed.') } finally { setBusy(false) }
  }
  const openFile = (path: string, highlight?: Evidence) => task(async () => {
    const file = await api<{ path: string; text: string }>('repositories/' + id + '/files?path=' + encodeURIComponent(path))
    setSource({ ...file, highlight })
  })
  const compared = answers.filter(a => a.comparison)
  const l0Issues = compared.filter(a => {
    const s = a.comparison!.without_model.status
    return s === 'hallucination' || s === 'unverified'
  }).length
  const avoided = compared.filter(a => a.comparison!.improvement.hallucination_avoided).length
  const improved = compared.filter(a => {
    const c = a.comparison!
    return c.improvement.hallucination_avoided || c.improvement.verified_gained > 0 ||
      (c.with_model.status === 'abstained' && (c.without_model.status === 'hallucination' || c.without_model.status === 'unverified'))
  }).length

  return <main className="main"><header className="topbar"><Brand />{health?.cognito && <button onClick={async () => { await fetch('/auth/logout', { method: 'POST', headers: { 'x-repoguard': 'workspace' } }); location.reload() }}>Sign out</button>}<span className="previewbadge">{health?.generator === 'qwen' ? 'Qwen configured' : health?.generator === 'ollama' ? 'Ollama · qwen2.5:3b' : 'Research workspace'}</span></header>
    <div className="content"><div className="pagehead"><div><div className="kicker"><FolderGit2 size={16} /> RepoGuard v2</div>
      <h1>Repository research workspace</h1><p>Inspect a repository, compare with vs. without RepoGuard, and review per-input justifications.</p></div>
      <button className="btn primary" disabled={busy || !health} onClick={() => picker.current?.click()}><Upload size={16} /> Upload ZIP</button></div>
      <input hidden ref={picker} type="file" accept=".zip" onChange={e => {
        const file = e.target.files?.[0]; e.target.value = ''
        if (file) void task(async () => {
          const row = await api<Repo>('repositories?name=' + encodeURIComponent(file.name), 'POST', file)
          setRepos(prev => [row, ...prev]); select(row.id); setQuestion('')
        })
      }} />
      {error && <p role="alert" className="error">{error}</p>}{busy && <p role="status">Processing request…</p>}
      {health && <p className="muted">Generator · {health.generator === 'qwen' ? 'Live Qwen' : health.generator === 'ollama' ? 'Ollama (local LLM)' : 'Simulated code model (CPU demo)'}</p>}
      <section className="impact-bar">
        <h2><Scale size={17} /> With vs. Without Our Model (Held-Out Qwen Benchmark, n = 90, λ = 1.0)</h2>
        <p>Every new question below compares direct LLM generation (<strong>without RepoGuard</strong>) against our retrieval + AST verification + RL controller (<strong>with RepoGuard</strong>) and explains the decision.</p>
        <div className="kpi-row">
          <div className="kpi-box"><small>Hallucination rate</small><strong>69.05% → 10.20%</strong><span>-58.85 pp (85.2% drop, 5-seed: 8.4%)</span></div>
          <div className="kpi-box"><small>Answered accuracy</small><strong>19.05% → 79.59%</strong><span>+60.54 pp (4.18× higher)</span></div>
          <div className="kpi-box"><small>Trap abstention</small><strong>18.75% → 100.0%</strong><span>+81.25 pp (32/32 traps caught)</span></div>
          {compared.length > 0 && <div className="kpi-box"><small>This session ({compared.length} inputs)</small><strong>{improved}/{compared.length} improved</strong><span>{avoided} hallucination(s) avoided · {l0Issues} direct risk(s)</span></div>}
        </div>
      </section>
      {!repo ? <section className="panel"><h2>Open your first repository</h2><p>Upload a Python project ZIP up to 4 MiB to build its source index.</p></section> : <>
        <section className="panel"><label>Repository <select disabled={busy} value={id} onChange={e => select(e.target.value)}>{repos.map(r => <option key={r.id} value={r.id}>{r.name}</option>)}</select></label>
          <p>{repo.files.length} files · {repo.stats.symbols} symbols · {repo.stats.chunks} source passages</p>
          <details><summary>Browse indexed files</summary><div className="picklist">{repo.files.map(f => <button key={f} disabled={busy} onClick={() => openFile(f)}>{f}</button>)}</div></details></section>
        <form className="panel" onSubmit={e => {
          e.preventDefault(); if (!question.trim()) return; void task(async () => {
            const reply = await api<Answer>('repositories/' + id + '/query', 'POST', JSON.stringify({ question, policy, risk: Number(risk) }))
            setAnswers([reply])
          })
        }}><div className="actions"><label>Controller <select value={policy} onChange={e => setPolicy(e.target.value)}><option disabled={!health?.dqn_available} value="dqn">Trained DQN</option><option value="rule_based">Rule-based</option></select></label>
            <label>Risk penalty λ <select value={risk} onChange={e => setRisk(e.target.value)}>{[0.25, 0.5, 1, 2, 4].map(v => <option key={v}>{v}</option>)}</select></label></div>
          <label>Repository question<textarea required maxLength={2000} value={question} onChange={e => setQuestion(e.target.value)} placeholder="Which file defines …?" /></label><button disabled={busy || !question.trim()} className="btn primary">Run controller &amp; compare</button></form>
        {[...answers].reverse().map(a => <article className="panel" key={a.id}><small>{a.policy} · λ {a.risk} · {a.model}</small><h2>{a.question}</h2><Markdown text={a.answer} /><h3><ShieldCheck size={16} /> Decision trace</h3><p>{a.actions.join(' → ')}</p>
          {a.comparison && <div className="compare-grid">
            <div className={cardTone(a.comparison.without_model.status)}>
              <div className="compare-head"><strong>Without Our Model (LLM Only · L0)</strong>{statusPill(a.comparison.without_model.status)}</div>
              <small>{a.comparison.without_model.claims_verified}/{a.comparison.without_model.claims_total} claims verified · {a.comparison.without_model.claims_refuted} refuted · {a.comparison.without_model.claims_uncertain} uncertain</small>
              <p>{a.comparison.without_model.answer}</p>
            </div>
            <div className={cardTone(a.comparison.with_model.status)}>
              <div className="compare-head"><strong>With Our Model ({a.policy === 'dqn' ? 'Trained DQN' : 'Rule-based'}{a.comparison.with_model.level !== null ? ' · L' + a.comparison.with_model.level : ' · Abstained'})</strong>{statusPill(a.comparison.with_model.status)}</div>
              <small>{a.comparison.with_model.claims_verified}/{a.comparison.with_model.claims_total} claims verified · {a.comparison.with_model.claims_refuted} refuted · {a.comparison.with_model.claims_uncertain} uncertain</small>
              <p>{a.comparison.with_model.answer}</p>
            </div>
          </div>}
          {(a.comparison || a.justification) && <div className="just-box">
            <p>{a.comparison?.improvement.verdict_summary}</p>
            {a.justification && <ul className="just-list">{a.justification.map((line, i) => <li key={i}>{line}</li>)}</ul>}
          </div>}
          {a.web_check && <div className="compare-card">
            <div className="compare-head"><strong>Web Verification (Out-of-Repo General Knowledge)</strong><span className="pill pill-good">Wikipedia</span></div>
            <p><strong>{a.web_check.title}:</strong> {a.web_check.summary}</p>
            {a.web_check.url && <small><a href={a.web_check.url} target="_blank" rel="noreferrer">{a.web_check.url}</a></small>}
          </div>}
          <details><summary>Evidence and claim checks</summary><p>{a.actions.includes('VERIFY') ? 'Verification was selected by the policy.' : 'The policy did not select VERIFY. Any verdicts below are diagnostic checks.'}</p>
            {a.verdicts.map((v, i) => <p key={i}>{v}</p>)}{a.evidence.map(item => <Citation key={item.path + item.first + item.last} item={item} open={() => openFile(item.path, item)} />)}</details></article>)}</>}
      <details className="panel"><summary>Real-Qwen benchmark demo</summary><Replay /></details>
      {source && <Dialog title={source.path} close={() => setSource(undefined)} side><SourceCode text={source.text} highlight={source.highlight} /></Dialog>}
    </div></main>
}
