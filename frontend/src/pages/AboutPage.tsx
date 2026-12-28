import { useEffect, useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import { api } from '../api/client'

interface PolicyRow {
  n: number
  answered: number
  fixed: number
  wrong_fixes: number
  abstained: number
  fixed_rate: number
  wrong_fix_rate: number
  abstain_rate: number
  false_abstain_rate: number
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

function pct(v?: number | null) {
  return v == null || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(1)}%`
}

/** Derive solvable fraction of the held-out test split from zero-wrong-fix rows. */
function deriveSolvableFraction(std?: Record<string, Record<string, PolicyRow>>, ruleGated?: Record<string, PolicyRow>): {
  solvFrac: number | null
  baseN: number | null
  baseSolv: number | null
  baseUnsolv: number | null
} {
  const candidates: PolicyRow[] = []
  if (ruleGated) candidates.push(...Object.values(ruleGated))
  if (std?.search_test_verify) candidates.push(...Object.values(std.search_test_verify))
  if (std?.rule_based) candidates.push(...Object.values(std.rule_based))
  const exact = candidates.find((r) => r.n > 0 && r.wrong_fixes === 0 && r.fixed > 0 && r.false_abstain_rate < 1)
  if (!exact) return { solvFrac: null, baseN: null, baseSolv: null, baseUnsolv: null }
  const baseSolv = Math.round(exact.fixed / (1 - exact.false_abstain_rate))
  const baseUnsolv = exact.n - baseSolv
  return {
    solvFrac: baseSolv / exact.n,
    baseN: exact.n,
    baseSolv,
    baseUnsolv,
  }
}

function renderPolicyRow(
  key: string,
  label: string,
  lamLabel: string,
  row: PolicyRow,
  solvFrac: number | null,
  opts?: { bold?: boolean; muted?: boolean },
) {
  const precision = row.answered > 0 ? row.fixed / row.answered : null
  const nSolv = solvFrac != null ? Math.round(row.n * solvFrac) : null
  const nUnsolv = nSolv != null ? row.n - nSolv : null
  const solvFixedRate = nSolv && nSolv > 0 ? row.fixed / nSolv : null
  const missedSolv = nSolv != null ? Math.round(row.false_abstain_rate * nSolv) : null
  const unsolvAbstained = missedSolv != null ? Math.max(0, row.abstained - missedSolv) : null
  const unsolvAbstainRate = nUnsolv && nUnsolv > 0 && unsolvAbstained != null ? unsolvAbstained / nUnsolv : null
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
              {row.fixed}/{nSolv} solvable
            </div>
          </>
        ) : (
          pct(row.fixed_rate)
        )}
      </td>
      <td>
        {nUnsolv != null && unsolvAbstained != null && missedSolv != null && nSolv != null ? (
          <>
            <span>
              {unsolvAbstained}/{nUnsolv} unsolvable ({pct(unsolvAbstainRate)})
            </span>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>
              + {missedSolv}/{nSolv} solvable declined ({pct(row.false_abstain_rate)})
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
    </tr>
  )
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
  const split = deriveSolvableFraction(std, ruleGated)
  const totalCases = data?.main?.n_unique_cases
  const totalUnsolv = data?.main?.n_unsolvable
  const totalSolv = totalCases != null && totalUnsolv != null ? totalCases - totalUnsolv : null
  const dqnBal = std?.dqn_val_selected_gate?.['1.0']
  const dqnBalSolv = dqnBal && split.solvFrac != null ? Math.round(dqnBal.n * split.solvFrac) : null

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
                <code>{data.main.provenance?.prompt_version}</code>.
              </p>

              <div className="rg-stat-bar">
                {split.baseN != null && split.baseSolv != null && split.baseUnsolv != null && (
                  <>
                    <div>
                      <span>Held-out test split (per seed)</span>
                      <strong>{split.baseN} cases ({split.baseSolv} solvable · {split.baseUnsolv} unsolvable)</strong>
                    </div>
                    <div>
                      <span>Expected abstentions</span>
                      <strong>{split.baseUnsolv}/{split.baseN} ({pct(split.baseUnsolv / split.baseN)}) should decline</strong>
                    </div>
                  </>
                )}
                {totalCases != null && totalSolv != null && totalUnsolv != null && (
                  <div>
                    <span>Full Gate 3 corpus</span>
                    <strong>{totalCases} cases ({totalSolv} solvable · {totalUnsolv} unsolvable)</strong>
                  </div>
                )}
              </div>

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
                    </tr>
                  </thead>
                  <tbody>
                    {(['0.5', '1.0', '4.0'] as const).map((lam) => {
                      const lbl = lam === '0.5' ? 'Quick (0.5)' : lam === '1.0' ? 'Balanced (1.0)' : 'Strict (4.0)'
                      const dqn = std.dqn_val_selected_gate?.[lam]
                      const rule = std.rule_based?.[lam]
                      const rGated = ruleGated?.[lam]
                      return [
                        dqn && renderPolicyRow(`dqn-${lam}`, 'DQN (safety gate all)', lbl, dqn, split.solvFrac, { bold: true }),
                        rGated && renderPolicyRow(`rg-${lam}`, 'Rule-based (safety gate all)', lbl, rGated, split.solvFrac),
                        rule && renderPolicyRow(`r-${lam}`, 'Rule-based (original)', lbl, rule, split.solvFrac, { muted: true }),
                      ]
                    })}
                  </tbody>
                </table>
              </div>

              {dqnBal && (
                <p style={{ margin: 0, color: 'var(--muted)', fontSize: 13 }}>
                  Raw JSON note: overall <code>fixed_rate</code> divides by all runs including unsolvable cases — for DQN at Balanced,{' '}
                  <code>{dqnBal.fixed}/{dqnBal.n} = {pct(dqnBal.fixed_rate)}</code> overall equals{' '}
                  <strong>{pct(dqnBal.answered > 0 ? dqnBal.fixed / dqnBal.answered : null)} fix precision</strong> when proposing a patch
                  {dqnBalSolv ? <> and <strong>{pct(dqnBal.fixed / dqnBalSolv)}</strong> of solvable bugs fixed</> : null} (evaluated across 5 seeds = {dqnBal.n} runs).
                </p>
              )}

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
