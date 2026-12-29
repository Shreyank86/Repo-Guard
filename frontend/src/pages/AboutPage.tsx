import { useEffect, useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import { api } from '../api/client'

interface PolicyRow {
  n: number
  n_solvable?: number
  n_unsolvable?: number
  answered: number
  fixed: number
  wrong_fixes: number
  abstained: number
  fixed_rate: number
  wrong_fix_rate: number
  abstain_rate: number
  fix_precision?: number | null
  solvable_fixed?: number
  solvable_fixed_rate?: number
  solvable_wrong?: number
  solvable_declined?: number
  false_abstain_rate: number
  unsolvable_abstained?: number
  unsolvable_abstain_rate?: number
  unsolvable_wrong?: number
  mean_reward: number
  reward_ci95?: [number, number]
  mean_steps: number
  mean_tokens?: number
  coverage: number
}

interface Gate4Payload {
  provenance?: { model_id?: string; revision?: string; prompt_version?: string; date?: string }
  evaluated_date?: string
  selection_metric?: string
  episode_zero_excluded?: boolean
  post_hoc_disclosure?: string
  n_unique_cases?: number
  n_solvable?: number
  n_unsolvable?: number
  n_repos?: number
  standard_split?: {
    val_selected_gate?: string
    val_gate_scores?: Record<string, number>
    summary?: Record<string, Record<string, PolicyRow>>
  }
  lopo?: {
    fold_selected_gates?: Record<string, string>
    summary?: Record<string, Record<string, PolicyRow>>
  }
}

function pct(v?: number | null) {
  return v == null || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(1)}%`
}

function renderPolicyRow(
  key: string,
  label: string,
  lamLabel: string,
  row: PolicyRow,
  opts?: { bold?: boolean; muted?: boolean; showReward?: boolean },
) {
  const precision = row.fix_precision != null ? row.fix_precision : row.answered > 0 ? row.fixed / row.answered : null
  const nSolv = row.n_solvable
  const nUnsolv = row.n_unsolvable
  const solvFixed = row.solvable_fixed ?? row.fixed
  const solvFixedRate = row.solvable_fixed_rate ?? (nSolv && nSolv > 0 ? solvFixed / nSolv : null)
  const unsolvAbs = row.unsolvable_abstained
  const unsolvAbsRate = row.unsolvable_abstain_rate ?? (nUnsolv && nUnsolv > 0 && unsolvAbs != null ? unsolvAbs / nUnsolv : null)
  const solvDecl = row.solvable_declined
  const style = opts?.muted ? { color: 'var(--muted)' } : undefined

  return (
    <tr key={key} style={style}>
      <td>{opts?.bold ? <strong>{label}</strong> : label}</td>
      <td>{lamLabel}</td>
      <td>
        <strong>{pct(precision)}</strong>
        <div style={{ fontSize: 12, color: 'var(--muted)' }}>
          {row.fixed}/{row.answered} proposed
        </div>
      </td>
      <td>
        {nSolv != null ? (
          <>
            <span>{pct(solvFixedRate)}</span>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>
              {solvFixed}/{nSolv} solvable
            </div>
          </>
        ) : (
          pct(row.fixed_rate)
        )}
      </td>
      <td>
        {nUnsolv != null && unsolvAbs != null && solvDecl != null && nSolv != null ? (
          <>
            <span>
              {unsolvAbs}/{nUnsolv} unsolvable ({pct(unsolvAbsRate)})
            </span>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>
              + {solvDecl}/{nSolv} solvable declined ({pct(row.false_abstain_rate)})
            </div>
          </>
        ) : (
          pct(row.abstain_rate)
        )}
      </td>
      <td>
        {pct(row.wrong_fix_rate)}
        <div style={{ fontSize: 12, color: 'var(--muted)' }}>
          {row.wrong_fixes}/{row.n} total
        </div>
      </td>
      <td>{row.mean_steps.toFixed(2)}</td>
      {opts?.showReward && (
        <td>
          <strong>{row.mean_reward.toFixed(3)}</strong>
          {row.reward_ci95 && (
            <div style={{ fontSize: 11.5, color: 'var(--muted)' }}>
              [{row.reward_ci95[0].toFixed(2)}, {row.reward_ci95[1].toFixed(2)}]
            </div>
          )}
        </td>
      )}
    </tr>
  )
}

export function AboutPage() {
  const [data, setData] = useState<Gate4Payload | null>(null)
  const [err, setErr] = useState('')

  useEffect(() => {
    api.getGate4Benchmarks()
      .then((res) => setData(res as Gate4Payload))
      .catch((e) => setErr((e as Error).message))
  }, [])

  const std = data?.standard_split?.summary
  const lopo = data?.lopo?.summary
  const baseRow = std?.rule_based?.['1.0']
  const baseN = baseRow?.n
  const baseSolv = baseRow?.n_solvable
  const baseUnsolv = baseRow?.n_unsolvable
  const totalCases = data?.n_unique_cases
  const totalSolv = data?.n_solvable ?? (totalCases != null && data?.n_unsolvable != null ? totalCases - data.n_unsolvable : undefined)
  const totalUnsolv = data?.n_unsolvable
  const nRepos = data?.n_repos
  const dqnGate = data?.standard_split?.val_selected_gate ?? 'val-selected'
  const foldGates = data?.lopo?.fold_selected_gates ?? {}
  const foldGateCounts = Object.values(foldGates).reduce<Record<string, number>>((acc, g) => {
    acc[g] = (acc[g] ?? 0) + 1
    return acc
  }, {})
  const foldGateSummary = ['all', 'bal_str', 'strict_only', 'none']
    .filter((k) => foldGateCounts[k])
    .map((k) => `${foldGateCounts[k]} ${k}`)
    .join(', ')
  const dqnBal = std?.dqn_val_selected_gate?.['1.0']
  const dqnLopoBal = lopo?.dqn_val_selected_gate?.['1.0']
  const dqnLabel = dqnGate === 'all' ? 'DQN (safety gate all)' : `DQN (val gate: ${dqnGate})`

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
          <h2>Gate 4 benchmark results (balanced validation selection)</h2>
          {err && <div className="rg-notice error">{err}</div>}
          {!data && !err && <p style={{ color: 'var(--muted)' }}>Loading benchmark report…</p>}
          {data && std && (
            <>
              <p style={{ margin: 0, color: 'var(--muted)', fontSize: 14 }}>
                Model: <code>{data.provenance?.model_id}</code> at revision{' '}
                <code>{data.provenance?.revision?.slice(0, 12)}</code>, prompt{' '}
                <code>{data.provenance?.prompt_version}</code>
                {data.evaluated_date ? ` · evaluated ${data.evaluated_date}` : ''}.
              </p>

              <div className="rg-stat-bar">
                {baseN != null && baseSolv != null && baseUnsolv != null && (
                  <>
                    <div>
                      <span>Held-out test split (per seed)</span>
                      <strong>{baseN} cases ({baseSolv} solvable · {baseUnsolv} unsolvable)</strong>
                    </div>
                    <div>
                      <span>Expected abstentions</span>
                      <strong>{baseUnsolv}/{baseN} ({pct(baseUnsolv / baseN)}) should decline</strong>
                    </div>
                  </>
                )}
                {totalCases != null && totalSolv != null && totalUnsolv != null && (
                  <div>
                    <span>Full Gate 4 corpus</span>
                    <strong>
                      {totalCases} cases{nRepos ? ` · ${nRepos} repos` : ''} ({totalSolv} solvable · {totalUnsolv} unsolvable)
                    </strong>
                  </div>
                )}
              </div>

              <h3 style={{ margin: '12px 0 6px', fontSize: 15.5 }}>Held-out test split (5 seeds)</h3>
              <div className="rg-table-wrap">
                <table className="rg-table">
                  <thead>
                    <tr>
                      <th>Policy</th>
                      <th>Strictness (λ)</th>
                      <th>Fix precision<br /><span style={{ fontWeight: 400, fontSize: 11.5 }}>correct / proposed</span></th>
                      <th>Solvable fixed<br /><span style={{ fontWeight: 400, fontSize: 11.5 }}>fixed / solvable</span></th>
                      <th>Abstentions<br /><span style={{ fontWeight: 400, fontSize: 11.5 }}>got / expected unsolvable</span></th>
                      <th>Wrong fixes<br /><span style={{ fontWeight: 400, fontSize: 11.5 }}>wrong / all runs</span></th>
                      <th>Avg steps</th>
                      <th>Mean reward<br /><span style={{ fontWeight: 400, fontSize: 11.5 }}>95% CI</span></th>
                    </tr>
                  </thead>
                  <tbody>
                    {(['0.5', '1.0', '4.0'] as const).map((lam) => {
                      const lbl = lam === '0.5' ? 'Quick (0.5)' : lam === '1.0' ? 'Balanced (1.0)' : 'Strict (4.0)'
                      const dqn = std.dqn_val_selected_gate?.[lam]
                      const rGated = std.rule_based_gated_all?.[lam]
                      const rule = std.rule_based?.[lam]
                      return [
                        dqn && renderPolicyRow(`std-dqn-${lam}`, dqnLabel, lbl, dqn, { bold: true, showReward: true }),
                        rGated && renderPolicyRow(`std-rg-${lam}`, 'Rule-based (safety gate all)', lbl, rGated, { showReward: true }),
                        rule && renderPolicyRow(`std-r-${lam}`, 'Rule-based (original)', lbl, rule, { muted: true, showReward: true }),
                      ]
                    })}
                  </tbody>
                </table>
              </div>

              {lopo && (
                <>
                  <h3 style={{ margin: '18px 0 6px', fontSize: 15.5 }}>
                    Leave-one-project-out ({nRepos ?? Object.keys(foldGates).length} unseen-repo folds, 3 seeds/fold)
                  </h3>
                  <p style={{ margin: '0 0 8px', color: 'var(--muted)', fontSize: 13 }}>
                    DQN selects a safety gate per fold on that fold&apos;s validation repo
                    {foldGateSummary ? ` (${foldGateSummary})` : ''}.
                  </p>
                  <div className="rg-table-wrap">
                    <table className="rg-table">
                      <thead>
                        <tr>
                          <th>Policy</th>
                          <th>Strictness (λ)</th>
                          <th>Fix precision<br /><span style={{ fontWeight: 400, fontSize: 11.5 }}>correct / proposed</span></th>
                          <th>Solvable fixed<br /><span style={{ fontWeight: 400, fontSize: 11.5 }}>fixed / solvable</span></th>
                          <th>Abstentions<br /><span style={{ fontWeight: 400, fontSize: 11.5 }}>got / expected unsolvable</span></th>
                          <th>Wrong fixes<br /><span style={{ fontWeight: 400, fontSize: 11.5 }}>wrong / all runs</span></th>
                          <th>Avg steps</th>
                          <th>Mean reward<br /><span style={{ fontWeight: 400, fontSize: 11.5 }}>95% CI</span></th>
                        </tr>
                      </thead>
                      <tbody>
                        {(['0.5', '1.0', '4.0'] as const).map((lam) => {
                          const lbl = lam === '0.5' ? 'Quick (0.5)' : lam === '1.0' ? 'Balanced (1.0)' : 'Strict (4.0)'
                          const dqn = lopo.dqn_val_selected_gate?.[lam]
                          const rGated = lopo.rule_based_gated_all?.[lam]
                          const rule = lopo.rule_based?.[lam]
                          return [
                            dqn && renderPolicyRow(`lopo-dqn-${lam}`, 'DQN (val-selected gate)', lbl, dqn, { bold: true, showReward: true }),
                            rGated && renderPolicyRow(`lopo-rg-${lam}`, 'Rule-based (safety gate all)', lbl, rGated, { showReward: true }),
                            rule && renderPolicyRow(`lopo-r-${lam}`, 'Rule-based (original)', lbl, rule, { muted: true, showReward: true }),
                          ]
                        })}
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              {(dqnBal || dqnLopoBal) && (
                <p style={{ margin: 0, color: 'var(--muted)', fontSize: 13 }}>
                  Balanced model selection scores each validation checkpoint as the average of mean reward on solvable and unsolvable cases, and never selects episode 0.
                  {dqnBal && (
                    <> On held-out test at Balanced (λ=1.0), DQN achieves <strong>{pct(dqnBal.fix_precision)}</strong> fix precision ({dqnBal.fixed}/{dqnBal.answered}) and <strong>{pct(dqnBal.solvable_fixed_rate)}</strong> solvable recall ({dqnBal.solvable_fixed}/{dqnBal.n_solvable}).</>
                  )}
                  {dqnLopoBal && (
                    <> Across unseen-repo LOPO at Balanced, DQN averages <strong>{dqnLopoBal.mean_reward.toFixed(3)}</strong> reward in <strong>{dqnLopoBal.mean_steps.toFixed(2)}</strong> steps.</>
                  )}
                </p>
              )}

              {data.post_hoc_disclosure && (
                <div className="rg-notice">
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <span>
                    <strong>Disclosure:</strong> {data.post_hoc_disclosure}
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
