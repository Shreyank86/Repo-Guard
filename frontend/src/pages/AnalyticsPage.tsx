import { useEffect, useState } from 'react'
import { BarChart3 } from 'lucide-react'
import { api } from '../api/client'
import type { AnalyticsData } from '../types'

function StackedBarChart({
  rows,
  labelKey,
}: {
  rows: Array<{ label: string; verified: number; not_verified: number; declined: number; requests: number }>
  labelKey: string
}) {
  const maxVal = Math.max(1, ...rows.map((r) => Math.max(r.requests, r.verified + r.not_verified + r.declined)))
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      {rows.map((r) => {
        const total = r.verified + r.not_verified + r.declined
        const vw = (r.verified / maxVal) * 100
        const uw = (r.not_verified / maxVal) * 100
        const dw = (r.declined / maxVal) * 100
        const ow = (Math.max(0, r.requests - total) / maxVal) * 100
        return (
          <div key={`${labelKey}-${r.label}`} style={{ display: 'grid', gridTemplateColumns: '150px minmax(0, 1fr) 48px', gap: 10, alignItems: 'center', fontSize: 13 }}>
            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{r.label}</span>
            <div style={{ height: 14, background: 'var(--soft)', borderRadius: 4, overflow: 'hidden', display: 'flex' }}>
              {vw > 0 && <div style={{ width: `${vw}%`, background: 'var(--verified)' }} title={`Verified: ${r.verified}`} />}
              {uw > 0 && <div style={{ width: `${uw}%`, background: 'var(--unverified)' }} title={`Not verified: ${r.not_verified}`} />}
              {dw > 0 && <div style={{ width: `${dw}%`, background: 'var(--declined)' }} title={`Couldn't fix: ${r.declined}`} />}
              {ow > 0 && <div style={{ width: `${ow}%`, background: 'var(--accent)', opacity: 0.45 }} title={`Other: ${r.requests - total}`} />}
            </div>
            <span style={{ color: 'var(--muted)', textAlign: 'right' }}>{r.requests}</span>
          </div>
        )
      })}
      <div style={{ display: 'flex', gap: 16, fontSize: 12, color: 'var(--muted)', marginTop: 4, flexWrap: 'wrap' }}>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}><i style={{ width: 10, height: 10, borderRadius: 2, background: 'var(--verified)', display: 'inline-block' }} /> Verified</span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}><i style={{ width: 10, height: 10, borderRadius: 2, background: 'var(--unverified)', display: 'inline-block' }} /> Not verified</span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}><i style={{ width: 10, height: 10, borderRadius: 2, background: 'var(--declined)', display: 'inline-block' }} /> Couldn&apos;t fix</span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}><i style={{ width: 10, height: 10, borderRadius: 2, background: 'var(--accent)', opacity: 0.45, display: 'inline-block' }} /> Q&amp;A / Chat</span>
      </div>
    </div>
  )
}

export function AnalyticsPage({ onToast }: { onToast: (msg: string) => void }) {
  const [data, setData] = useState<AnalyticsData | null>(null)

  useEffect(() => {
    api.getAnalytics()
      .then(setData)
      .catch((err) => onToast(err.message))
  }, [])

  if (!data) {
    return (
      <div className="rg-page-scroll">
        <div className="rg-page"><p style={{ color: 'var(--muted)' }}>Loading analytics…</p></div>
      </div>
    )
  }

  return (
    <div className="rg-page-scroll">
      <div className="rg-page">
        <div className="rg-page-head">
          <div>
            <h1>Analytics</h1>
            <p>Your own local usage recorded in SQLite (separate from Gate 3 benchmark results).</p>
          </div>
        </div>

        {data.total_requests === 0 ? (
          <div className="rg-prompt-card" style={{ padding: 32, textAlign: 'center', alignItems: 'center' }}>
            <BarChart3 size={32} style={{ color: 'var(--muted)' }} />
            <strong>No usage data yet</strong>
            <span style={{ color: 'var(--muted)' }}>
              Start a chat or ask RepoGuard to fix a bug and your metrics will appear here.
            </span>
          </div>
        ) : (
          <>
            <div className="rg-kpi-strip">
              <div className="rg-kpi"><strong>{data.total_requests}</strong><span>Requests sent</span></div>
              <div className="rg-kpi"><strong>{data.fixes_proposed}</strong><span>Fixes proposed</span></div>
              <div className="rg-kpi"><strong style={{ color: 'var(--verified)' }}>{data.verified}</strong><span>Verified by tests</span></div>
              <div className="rg-kpi"><strong style={{ color: 'var(--unverified)' }}>{data.not_verified}</strong><span>Not verified</span></div>
              <div className="rg-kpi"><strong style={{ color: 'var(--declined)' }}>{data.declined}</strong><span>Couldn&apos;t fix</span></div>
              <div className="rg-kpi"><strong>{(data.avg_latency_ms / 1000).toFixed(1)}s</strong><span>Avg response time</span></div>
              <div className="rg-kpi"><strong>{data.avg_steps}</strong><span>Avg steps</span></div>
            </div>

            <section className="rg-section">
              <h2>Results by project</h2>
              <p style={{ color: 'var(--muted)', margin: 0, fontSize: 13.5 }}>
                Shows how requests and bug-fix verdicts break down across each uploaded project.
              </p>
              <StackedBarChart
                labelKey="proj"
                rows={data.by_project.map((p) => ({
                  label: p.project,
                  requests: p.requests,
                  verified: p.verified,
                  not_verified: p.not_verified,
                  declined: p.declined,
                }))}
              />
            </section>

            <section className="rg-section">
              <h2>Activity over time</h2>
              <p style={{ color: 'var(--muted)', margin: 0, fontSize: 13.5 }}>
                Tracks daily assistant responses and verification outcomes stored locally.
              </p>
              <StackedBarChart
                labelKey="day"
                rows={data.over_time.map((d) => ({
                  label: d.date,
                  requests: d.requests,
                  verified: d.verified,
                  not_verified: d.not_verified,
                  declined: d.declined,
                }))}
              />
            </section>
          </>
        )}
      </div>
    </div>
  )
}
