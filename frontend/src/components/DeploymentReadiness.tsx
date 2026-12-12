import { AlertTriangle, CheckCircle2, RefreshCw, XCircle } from 'lucide-react'

import type { ReadinessCheckStatus, ReadinessStatus } from '../types/api'

const CHECK_STYLE: Record<ReadinessCheckStatus, { label: string; className: string }> = {
  pass: { label: 'PASS', className: 'text-emerald-400' },
  warn: { label: 'WARN', className: 'text-amber-300' },
  fail: { label: 'FAIL', className: 'text-red-400' },
}

const OVERALL: Record<ReadinessStatus['status'], { label: string; className: string }> = {
  ready: { label: 'Ready', className: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300' },
  degraded: { label: 'Degraded', className: 'border-amber-500/40 bg-amber-500/10 text-amber-200' },
  not_ready: { label: 'Not ready', className: 'border-red-500/40 bg-red-500/10 text-red-300' },
}

function CheckIcon({ status }: { status: ReadinessCheckStatus }) {
  if (status === 'pass') return <CheckCircle2 aria-hidden className="h-3.5 w-3.5 text-emerald-400" />
  if (status === 'warn') return <AlertTriangle aria-hidden className="h-3.5 w-3.5 text-amber-300" />
  return <XCircle aria-hidden className="h-3.5 w-3.5 text-red-400" />
}

interface Props {
  readiness: ReadinessStatus | null
  error?: string | null
  loading?: boolean
  onRefresh?: () => void
}

/** Phase 10: live deployment readiness (config, Supabase tables, inference service). */
export function DeploymentReadiness({ readiness, error, loading, onRefresh }: Props) {
  return (
    <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-5">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-slate-100">Deployment Readiness</h2>
        <div className="flex items-center gap-2">
          {readiness && (
            <span
              data-testid="readiness-overall"
              className={`rounded border px-2 py-0.5 text-[11px] font-semibold ${OVERALL[readiness.status].className}`}
            >
              {OVERALL[readiness.status].label}
            </span>
          )}
          {onRefresh && (
            <button
              type="button"
              onClick={onRefresh}
              disabled={loading}
              aria-label="Re-run readiness checks"
              className="rounded border border-slate-700 p-1 text-slate-300 hover:bg-slate-800 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            </button>
          )}
        </div>
      </div>

      {error && <p className="text-xs text-red-300">{error}</p>}
      {!error && !readiness && <p className="text-xs text-slate-400">Running checks…</p>}

      {readiness && (
        <>
          <p className="mb-3 text-xs text-slate-400">
            Model:{' '}
            <span className="font-mono text-slate-200">
              {readiness.inference_service
                ? `${readiness.inference_service.inference_mode ?? 'unknown'} · ${
                    readiness.inference_service.model_version ?? 'no trained weights'
                  }`
                : 'inference service not checked'}
            </span>
          </p>
          <ul className="space-y-1.5 text-xs">
            {readiness.checks.map((check) => (
              <li key={check.name} className="flex items-start gap-2">
                <CheckIcon status={check.status} />
                <span className={`w-10 shrink-0 font-mono ${CHECK_STYLE[check.status].className}`}>
                  {CHECK_STYLE[check.status].label}
                </span>
                <span className="w-36 shrink-0 font-mono text-slate-300">{check.name}</span>
                <span className="text-slate-400">{check.detail}</span>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-[11px] text-slate-500">
            Checked {new Date(readiness.timestamp).toLocaleString()} · environment {readiness.environment}
          </p>
        </>
      )}
    </div>
  )
}
