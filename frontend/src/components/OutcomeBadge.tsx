import { AlertTriangle, CheckCircle2, XCircle } from 'lucide-react'
import type { OutcomeBadgeKind } from '../types'

const META: Record<OutcomeBadgeKind, { label: string; Icon: typeof CheckCircle2 }> = {
  verified: { label: 'Verified by tests', Icon: CheckCircle2 },
  not_verified: { label: 'Not verified', Icon: AlertTriangle },
  declined: { label: "Couldn't fix", Icon: XCircle },
}

export function OutcomeBadge({ kind }: { kind: OutcomeBadgeKind }) {
  const { label, Icon } = META[kind]
  return (
    <span className={`rg-badge ${kind}`}>
      <Icon size={14} aria-hidden="true" />
      {label}
    </span>
  )
}
