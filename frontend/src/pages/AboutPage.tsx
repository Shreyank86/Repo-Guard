import { useEffect, useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import { api } from '../api/client'

interface PolicyRow {
  fixed_rate: number
  wrong_fix_rate: number
  abstain_rate: number
  mean_reward: number
  mean_steps: number
  coverage: number
}

interface Gate3Payload {
  main?: {
    provenance?: { model_id?: string; revision?: string; prompt_version?: string; date?: string }
    post_hoc_disclosure?: string
    n_unique_cases?: number
    n_unsolvable?: number
    standard_split?: {
      val_selected_gate?: string
      summary?: Record<string, Record<string, PolicyRow>>
    }
    lopo_5fold?: {
      summary?: Record<string, Record<string, PolicyRow>>
    }
  }
  rule_gated_supp?: {
    standard_split?: { summary?: Record<string, PolicyRow> }
  }
}

function pct(v?: number) {
  return v == null ? '—' : `${(v * 100).toFixed(1)}%`
}

export function AboutPage() {
  const [data, setData] = useState<Gate3Payload | null>(null)
  const [err, setErr] = useState('')

  useEffect(() => {
    api.getGate3Benchmarks()
      .then((res) => setData(res as Gate3Payload))
      .catch((e) => setErr((e as Error).message))
  }, [])

  const std = data?.main?.standard_split?.summary
  const ruleGated = data?.rule_gated_supp?.standard_split?.summary

  return (
    <div className="rg-page-scroll">
      <div className="rg-page">
        <div className="rg-page-head">
          <div>
            <h1>About RepoGuard</h1>
            <p>How the RL controller, retrieval, sandbox verifier, and LLM work together.</p>
          </div>
        </div>

        <section className="rg-section">
          <h2>System architecture</h2>
          <div style={{ border: '1px solid var(--border)', borderRadius: 10, background: 'var(--surface)', padding: 20, overflowX: 'auto' }}>
            <svg viewBox="0 0 920 120" width="100%" style={{ minWidth: 680, display: 'block' }} role="img" aria-label="RepoGuard architecture diagram">
              <defs>
                <marker id="rg-arrow" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse">
                  <path d="M1,1 L9,5 L1,9 z" fill="var(--accent)" />
                </marker>
              </defs>
              {[
                { x: 10, label: 'Developer', sub: 'Chat & project' },
                { x: 198, label: 'Router', sub: 'Bugfix / Explain / Chat' },
                { x: 386, label: 'DQN Controller', sub: '8 actions + safety gate' },
                { x: 574, label: 'Sandbox & Verifier', sub: 'Copy + pytest + AST' },
                { x: 762, label: 'Reply', sub: 'Diff + honest badge' },
              ].map((b, i, arr) => {
                const w = 146
                return (
                  <g key={b.label}>
                    <rect x={b.x} y="22" width={w} height="74" rx="10" fill="var(--soft)" stroke="var(--border)" strokeWidth="1.2" />
                    <text x={b.x + w / 2} y="53" textAnchor="middle" fill="var(--ink)" fontSize="13.5" fontWeight="600">{b.label}</text>
                    <text x={b.x + w / 2} y="73" textAnchor="middle" fill="var(--muted)" fontSize="11.5">{b.sub}</text>
                    {i < arr.length - 1 && (
                      <line
                        x1={b.x + w + 4}
                        y1="59"
                        x2={arr[i + 1].x - 5}
                        y2="59"
                        stroke="var(--accent)"
                        strokeWidth="2"
                        strokeLinecap="round"
                        markerEnd="url(#rg-arrow)"
                      />
                    )}
                  </g>
                )
              })}
            </svg>
          </div>
          <p style={{ margin: 0, color: 'var(--muted)', fontSize: 14.5 }}>
            The Double DQN controller decides whether to search, inspect surrounding code, run tests in the sandbox, ask a clarifying question, suggest a similar symbol, verify a draft patch, submit a verified fix, or decline honestly. The <code>verify_pass</code> safety gate runs at every strictness level (Quick, Balanced, Strict).
          </p>
        </section>

        <section className="rg-section">
          <h2>Gate 3 benchmark results (exact zero-fallback)</h2>
          {err && <div className="rg-notice error">{err}</div>}
          {!data && !err && <p style={{ color: 'var(--muted)' }}>Loading benchmark report…</p>}
          {data?.main && std && (
            <>
              <p style={{ margin: 0, color: 'var(--muted)', fontSize: 14 }}>
                Model: <code>{data.main.provenance?.model_id}</code> at revision{' '}
                <code>{data.main.provenance?.revision?.slice(0, 12)}</code>, prompt{' '}
                <code>{data.main.provenance?.prompt_version}</code>. Dataset: {data.main.n_unique_cases} unique cases
                ({data.main.n_unsolvable} unsolvable) on held-out projects.
              </p>

              <div className="rg-table-wrap">
                <table className="rg-table">
                  <thead>
                    <tr>
                      <th>Policy</th>
                      <th>Strictness (λ)</th>
                      <th>Fixed rate</th>
                      <th>Wrong fix rate</th>
                      <th>Abstain rate</th>
                      <th>Mean reward</th>
                      <th>Mean steps</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(['0.5', '1.0', '4.0'] as const).map((lam) => {
                      const lbl = lam === '0.5' ? 'Quick (0.5)' : lam === '1.0' ? 'Balanced (1.0)' : 'Strict (4.0)'
                      const dqn = std.dqn_val_selected_gate?.[lam]
                      const rule = std.rule_based?.[lam]
                      const rGated = ruleGated?.[lam]
                      return [
                        dqn && (
                          <tr key={`dqn-${lam}`}>
                            <td><strong>DQN (safety gate all)</strong></td>
                            <td>{lbl}</td>
                            <td>{pct(dqn.fixed_rate)}</td>
                            <td>{pct(dqn.wrong_fix_rate)}</td>
                            <td>{pct(dqn.abstain_rate)}</td>
                            <td>{dqn.mean_reward.toFixed(3)}</td>
                            <td>{dqn.mean_steps.toFixed(2)}</td>
                          </tr>
                        ),
                        rGated && (
                          <tr key={`rg-${lam}`}>
                            <td>Rule-based (safety gate all)</td>
                            <td>{lbl}</td>
                            <td>{pct(rGated.fixed_rate)}</td>
                            <td>{pct(rGated.wrong_fix_rate)}</td>
                            <td>{pct(rGated.abstain_rate)}</td>
                            <td>{rGated.mean_reward.toFixed(3)}</td>
                            <td>{rGated.mean_steps.toFixed(2)}</td>
                          </tr>
                        ),
                        rule && (
                          <tr key={`r-${lam}`}>
                            <td style={{ color: 'var(--muted)' }}>Rule-based (original)</td>
                            <td style={{ color: 'var(--muted)' }}>{lbl}</td>
                            <td style={{ color: 'var(--muted)' }}>{pct(rule.fixed_rate)}</td>
                            <td style={{ color: 'var(--muted)' }}>{pct(rule.wrong_fix_rate)}</td>
                            <td style={{ color: 'var(--muted)' }}>{pct(rule.abstain_rate)}</td>
                            <td style={{ color: 'var(--muted)' }}>{rule.mean_reward.toFixed(3)}</td>
                            <td style={{ color: 'var(--muted)' }}>{rule.mean_steps.toFixed(2)}</td>
                          </tr>
                        ),
                      ]
                    })}
                  </tbody>
                </table>
              </div>

              {data.main.post_hoc_disclosure && (
                <div className="rg-notice">
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <span>
                    <strong>Disclosure:</strong> {data.main.post_hoc_disclosure}
                  </span>
                </div>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  )
}
