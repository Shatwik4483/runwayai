import React, { useEffect, useState } from 'react'
import { CheckCircle2, Cpu, KeyRound, Save, ShieldCheck } from 'lucide-react'

import { DeploymentReadiness } from '../components/DeploymentReadiness'
import { RoleBadge } from '../components/StatusBadge'
import { useAuth } from '../hooks/useAuth'
import { api } from '../services/api'
import type { HealthStatus, Profile, ReadinessStatus, UserRole } from '../types/api'

const ROLES: UserRole[] = ['inspector', 'researcher', 'viewer', 'admin']

export function SettingsPage() {
  const { profile, refreshProfile, updatePassword } = useAuth()
  const [fullName, setFullName] = useState(profile?.full_name ?? '')
  const [newPassword, setNewPassword] = useState('')
  const [health, setHealth] = useState<HealthStatus | null>(null)
  const [readiness, setReadiness] = useState<ReadinessStatus | null>(null)
  const [readinessError, setReadinessError] = useState<string | null>(null)
  const [readinessLoading, setReadinessLoading] = useState(false)
  const [users, setUsers] = useState<Profile[]>([])
  const [busyUserId, setBusyUserId] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setFullName(profile?.full_name ?? '')
  }, [profile])

  useEffect(() => {
    api
      .getHealth()
      .then(setHealth)
      .catch(() => setHealth(null))
  }, [])

  const loadReadiness = () => {
    setReadinessLoading(true)
    setReadinessError(null)
    api
      .getReadiness()
      .then(setReadiness)
      .catch((err: unknown) => {
        setReadiness(null)
        setReadinessError(err instanceof Error ? err.message : 'Readiness checks unavailable')
      })
      .finally(() => setReadinessLoading(false))
  }

  useEffect(() => {
    loadReadiness()
  }, [])

  useEffect(() => {
    if (profile?.role === 'admin') {
      api
        .listUsers()
        .then(setUsers)
        .catch(() => setUsers([]))
    }
  }, [profile?.role])

  const handleRoleChange = async (userId: string, role: UserRole) => {
    setBusyUserId(userId)
    setError(null)
    setMessage(null)
    try {
      const updated = await api.updateUserRole(userId, role)
      setUsers((prev) => prev.map((u) => (u.id === userId ? updated : u)))
      setMessage(`Updated role for ${updated.email} to ${updated.role}.`)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to update user role')
    } finally {
      setBusyUserId(null)
    }
  }

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    setMessage(null)
    try {
      await api.updateMe(fullName)
      await refreshProfile()
      setMessage('Profile updated.')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to update profile')
    }
  }

  const handlePasswordChange = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    setMessage(null)
    try {
      await updatePassword(newPassword)
      setNewPassword('')
      setMessage('Password updated via Supabase Auth.')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to change password')
    }
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Settings & Diagnostics</h1>
        <p className="text-sm text-slate-400">
          Manage your Supabase operator profile and inspect Vercel + FastAPI service health.
        </p>
      </div>

      {message && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3 text-xs text-emerald-200">
          <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          <span>{message}</span>
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-200">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        <form
          onSubmit={handleSaveProfile}
          className="space-y-4 rounded-xl border border-slate-800 bg-[#0F172A] p-5"
        >
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-100">Operator Profile</h2>
            {profile?.role && <RoleBadge role={profile.role} />}
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">Email</label>
            <input
              type="email"
              disabled
              value={profile?.email ?? ''}
              className="w-full rounded-lg border border-slate-800 bg-[#070D19] px-3 py-2 text-sm text-slate-400"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">Full Name</label>
            <input
              type="text"
              required
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#070D19] px-3 py-2 text-sm text-slate-100"
            />
          </div>

          <button
            type="submit"
            className="inline-flex items-center gap-2 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400"
          >
            <Save className="h-3.5 w-3.5" />
            Save Profile
          </button>
        </form>

        <div className="space-y-6">
          <form
            onSubmit={handlePasswordChange}
            className="space-y-4 rounded-xl border border-slate-800 bg-[#0F172A] p-5"
          >
            <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <KeyRound className="h-4 w-4 text-sky-400" />
              Update Password
            </h2>
            <input
              type="password"
              required
              minLength={6}
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              placeholder="New password (min 6 characters)"
              className="w-full rounded-lg border border-slate-700 bg-[#070D19] px-3 py-2 text-sm text-slate-100"
            />
            <button
              type="submit"
              className="rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-xs font-semibold text-slate-100 hover:bg-slate-700"
            >
              Change Password
            </button>
          </form>

          <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-5">
            <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Cpu className="h-4 w-4 text-sky-400" />
              Backend Runtime Diagnostics
            </h2>
            {health ? (
              <dl className="space-y-2 text-xs">
                <div className="flex justify-between">
                  <dt className="text-slate-400">API Status</dt>
                  <dd className="font-mono text-emerald-400">{health.status.toUpperCase()}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Platform</dt>
                  <dd className="font-mono text-slate-200">{health.deployment_platform}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Supabase Wired</dt>
                  <dd className="font-mono text-slate-200">
                    {health.supabase_configured ? 'Yes' : 'Not configured'}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">AI Inference Mode</dt>
                  <dd className="font-mono text-amber-300">{health.ai_inference_mode}</dd>
                </div>
              </dl>
            ) : (
              <p className="text-xs text-slate-400">
                Backend API unreachable locally. Start FastAPI or deploy to Vercel.
              </p>
            )}
          </div>

          <DeploymentReadiness
            readiness={readiness}
            error={readinessError}
            loading={readinessLoading}
            onRefresh={loadReadiness}
          />
        </div>
      </div>

      {profile?.role === 'admin' && (
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                <ShieldCheck className="h-4 w-4 text-sky-400" />
                Operator Role Management (RBAC)
              </h2>
              <p className="text-xs text-slate-400">
                Assign team roles across Supabase operator profiles.
              </p>
            </div>
          </div>

          {users.length === 0 ? (
            <p className="text-xs text-slate-500">No operator profiles found.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="pb-2 font-medium">Operator</th>
                    <th className="pb-2 font-medium">Email</th>
                    <th className="pb-2 font-medium">Current Role</th>
                    <th className="pb-2 text-right font-medium">Assign Role</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {users.map((u) => {
                    const isSelf = u.id === profile.id
                    return (
                      <tr key={u.id}>
                        <td className="py-2.5 text-slate-100">{u.full_name || '—'}</td>
                        <td className="py-2.5 font-mono text-slate-300">{u.email}</td>
                        <td className="py-2.5">
                          <RoleBadge role={u.role} />
                        </td>
                        <td className="py-2.5 text-right">
                          <select
                            aria-label={`Role for ${u.email}`}
                            value={u.role}
                            disabled={isSelf || busyUserId === u.id}
                            onChange={(e) => handleRoleChange(u.id, e.target.value as UserRole)}
                            className="rounded border border-slate-700 bg-[#070D19] px-2 py-1 text-xs text-slate-100 disabled:opacity-50"
                          >
                            {ROLES.map((r) => (
                              <option key={r} value={r}>
                                {r}
                              </option>
                            ))}
                          </select>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
