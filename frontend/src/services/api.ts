import { supabase } from './supabase'
import type {
  Airport,
  Defect,
  DefectCategory,
  DefectHistoryPage,
  DetectionSource,
  EffectiveCriteria,
  HealthStatus,
  ImageAnalysis,
  ImageSignedUrls,
  Inspection,
  InspectionComparison,
  InspectionDetail,
  InspectionImage,
  InspectionReport,
  ManualDefectInput,
  Profile,
  QualitySummary,
  ReadinessStatus,
  ReassessResult,
  ReviewStatus,
  Runway,
  Severity,
  SeverityCriteria,
  SeverityLevel,
  SeveritySummary,
  UserRole,
} from '../types/api'

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '/api/v1').replace(/\/$/, '')

async function getAccessToken(): Promise<string> {
  if (!supabase) {
    throw new Error('Supabase is not configured.')
  }
  const { data, error } = await supabase.auth.getSession()
  if (error || !data.session?.access_token) {
    throw new Error('Active session not found. Please sign in again.')
  }
  return data.session.access_token
}

async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  requireAuth = true,
): Promise<T> {
  const headers = new Headers(options.headers)
  if (!headers.has('Content-Type') && options.body) {
    headers.set('Content-Type', 'application/json')
  }
  if (requireAuth) {
    const token = await getAccessToken()
    headers.set('Authorization', `Bearer ${token}`)
  }

  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  })

  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const errBody = (await response.json()) as { detail?: string }
      if (errBody.detail) message = errBody.detail
    } catch {
      // Ignore JSON parse error
    }
    throw new Error(message)
  }

  if (response.status === 204) {
    return undefined as T
  }
  return (await response.json()) as T
}

/** Readiness answers 503 with a full body when a check fails, so read it either way. */
async function getReadiness(): Promise<ReadinessStatus> {
  const response = await fetch(`${API_BASE}/health/ready`)
  if (response.status !== 200 && response.status !== 503) {
    throw new Error(`Readiness check failed (${response.status})`)
  }
  return (await response.json()) as ReadinessStatus
}

export const api = {
  getHealth: () => apiRequest<HealthStatus>('/health', {}, false),
  getReadiness,

  getMe: () => apiRequest<Profile>('/auth/me'),
  updateMe: (fullName: string) =>
    apiRequest<Profile>('/auth/me', {
      method: 'PATCH',
      body: JSON.stringify({ full_name: fullName }),
    }),
  listUsers: () => apiRequest<Profile[]>('/auth/users'),
  updateUserRole: (userId: string, role: UserRole) =>
    apiRequest<Profile>(`/auth/users/${userId}/role`, {
      method: 'PATCH',
      body: JSON.stringify({ role }),
    }),

  listAirports: () => apiRequest<Airport[]>('/airports'),
  createAirport: (payload: { airport_name: string; airport_code?: string; location?: string }) =>
    apiRequest<Airport>('/airports', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateAirport: (
    airportId: string,
    payload: { airport_name?: string; airport_code?: string; location?: string },
  ) =>
    apiRequest<Airport>(`/airports/${airportId}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  deleteAirport: (airportId: string) =>
    apiRequest<void>(`/airports/${airportId}`, { method: 'DELETE' }),

  listRunways: (airportId: string) => apiRequest<Runway[]>(`/airports/${airportId}/runways`),
  createRunway: (
    airportId: string,
    payload: { runway_identifier: string; runway_length?: number; runway_width?: number },
  ) =>
    apiRequest<Runway>(`/airports/${airportId}/runways`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateRunway: (
    airportId: string,
    runwayId: string,
    payload: { runway_identifier?: string; runway_length?: number; runway_width?: number },
  ) =>
    apiRequest<Runway>(`/airports/${airportId}/runways/${runwayId}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  deleteRunway: (airportId: string, runwayId: string) =>
    apiRequest<void>(`/airports/${airportId}/runways/${runwayId}`, { method: 'DELETE' }),

  listInspections: (filters?: {
    search?: string
    mine_only?: boolean
    airport_id?: string
    runway_id?: string
    status?: string
    date_from?: string
    date_to?: string
    limit?: number
    offset?: number
  }) => {
    const params = new URLSearchParams()
    if (filters?.search) params.set('search', filters.search)
    if (filters?.mine_only) params.set('mine_only', 'true')
    if (filters?.airport_id) params.set('airport_id', filters.airport_id)
    if (filters?.runway_id) params.set('runway_id', filters.runway_id)
    if (filters?.status) params.set('status', filters.status)
    if (filters?.date_from) params.set('date_from', filters.date_from)
    if (filters?.date_to) params.set('date_to', filters.date_to)
    if (filters?.limit !== undefined) params.set('limit', String(filters.limit))
    if (filters?.offset !== undefined) params.set('offset', String(filters.offset))
    const qs = params.toString()
    return apiRequest<Inspection[]>(`/inspections${qs ? `?${qs}` : ''}`)
  },

  createInspection: (payload: {
    airport_id?: string
    runway_id?: string
    airport_name?: string
    airport_code?: string
    runway_identifier?: string
    inspection_date: string
    runway_section: string
    notes?: string
  }) =>
    apiRequest<InspectionDetail>('/inspections', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getInspection: (inspectionId: string) =>
    apiRequest<InspectionDetail>(`/inspections/${inspectionId}`),

  updateInspection: (
    inspectionId: string,
    payload: { inspection_date?: string; runway_section?: string; notes?: string },
  ) =>
    apiRequest<InspectionDetail>(`/inspections/${inspectionId}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),

  deleteInspection: (inspectionId: string) =>
    apiRequest<void>(`/inspections/${inspectionId}`, { method: 'DELETE' }),

  registerInspectionImage: (
    inspectionId: string,
    payload: {
      storage_path: string
      original_filename: string
      content_type: string
      file_size_bytes: number
      width_px?: number
      height_px?: number
    },
  ) =>
    apiRequest<InspectionImage>(`/inspections/${inspectionId}/images`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  analyzeInspectionImage: (inspectionId: string, imageId: string) =>
    apiRequest<ImageAnalysis>(`/inspections/${inspectionId}/images/${imageId}/analyze`, {
      method: 'POST',
    }),

  deleteInspectionImage: (inspectionId: string, imageId: string) =>
    apiRequest<void>(`/inspections/${inspectionId}/images/${imageId}`, {
      method: 'DELETE',
    }),

  refreshImageSignedUrls: (inspectionId: string, imageId: string) =>
    apiRequest<ImageSignedUrls>(`/inspections/${inspectionId}/images/${imageId}/signed-urls`, {
      method: 'POST',
    }),

  listDefects: (filters?: {
    inspection_id?: string
    airport_id?: string
    runway_id?: string
    defect_category?: DefectCategory
    severity?: Severity
    review_status?: ReviewStatus
    detection_source?: DetectionSource
    date_from?: string
    date_to?: string
    include_demo?: boolean
    limit?: number
    offset?: number
  }) => {
    const params = new URLSearchParams()
    if (filters?.inspection_id) params.set('inspection_id', filters.inspection_id)
    if (filters?.airport_id) params.set('airport_id', filters.airport_id)
    if (filters?.runway_id) params.set('runway_id', filters.runway_id)
    if (filters?.defect_category) params.set('defect_category', filters.defect_category)
    if (filters?.severity) params.set('severity', filters.severity)
    if (filters?.review_status) params.set('review_status', filters.review_status)
    if (filters?.detection_source) params.set('detection_source', filters.detection_source)
    if (filters?.date_from) params.set('date_from', filters.date_from)
    if (filters?.date_to) params.set('date_to', filters.date_to)
    if (filters?.include_demo) params.set('include_demo', 'true')
    if (filters?.limit !== undefined) params.set('limit', String(filters.limit))
    if (filters?.offset !== undefined) params.set('offset', String(filters.offset))
    const qs = params.toString()
    return apiRequest<DefectHistoryPage>(`/defects${qs ? `?${qs}` : ''}`)
  },

  // Phase 4: review of detections (field false-positive / false-negative analysis)
  reviewDefect: (inspectionId: string, defectId: string, reviewStatus: ReviewStatus, reviewNote?: string) =>
    apiRequest<Defect>(`/inspections/${inspectionId}/defects/${defectId}/review`, {
      method: 'PATCH',
      body: JSON.stringify({ review_status: reviewStatus, review_note: reviewNote || null }),
    }),

  addMissedDefect: (inspectionId: string, imageId: string, payload: ManualDefectInput) =>
    apiRequest<Defect>(`/inspections/${inspectionId}/images/${imageId}/defects`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  deleteMissedDefect: (inspectionId: string, defectId: string) =>
    apiRequest<void>(`/inspections/${inspectionId}/defects/${defectId}`, { method: 'DELETE' }),

  getQualitySummary: (filters?: { inspection_id?: string; model_version?: string; include_demo?: boolean }) => {
    const params = new URLSearchParams()
    if (filters?.inspection_id) params.set('inspection_id', filters.inspection_id)
    if (filters?.model_version) params.set('model_version', filters.model_version)
    if (filters?.include_demo) params.set('include_demo', 'true')
    const qs = params.toString()
    return apiRequest<QualitySummary>(`/analysis/quality${qs ? `?${qs}` : ''}`)
  },

  // Phase 5: preliminary severity
  overrideSeverity: (inspectionId: string, defectId: string, severity: SeverityLevel | null, note?: string) =>
    apiRequest<Defect>(`/inspections/${inspectionId}/defects/${defectId}/severity`, {
      method: 'PATCH',
      body: JSON.stringify({ severity, note: note || null }),
    }),

  reassessSeverity: (inspectionId: string) =>
    apiRequest<ReassessResult>(`/inspections/${inspectionId}/severity/reassess`, { method: 'POST' }),

  getSeverityCriteria: (airportId?: string) =>
    apiRequest<EffectiveCriteria>(`/severity/criteria${airportId ? `?airport_id=${airportId}` : ''}`),

  saveSeverityCriteria: (airportId: string, criteria: SeverityCriteria, approvalReference?: string) =>
    apiRequest<EffectiveCriteria>(`/severity/criteria/${airportId}`, {
      method: 'PUT',
      body: JSON.stringify({ criteria, approval_reference: approvalReference || null }),
    }),

  deleteSeverityCriteria: (airportId: string) =>
    apiRequest<void>(`/severity/criteria/${airportId}`, { method: 'DELETE' }),

  getSeveritySummary: (filters?: {
    inspection_id?: string
    airport_id?: string
    runway_id?: string
    date_from?: string
    date_to?: string
    include_demo?: boolean
  }) => {
    const params = new URLSearchParams()
    if (filters?.inspection_id) params.set('inspection_id', filters.inspection_id)
    if (filters?.airport_id) params.set('airport_id', filters.airport_id)
    if (filters?.runway_id) params.set('runway_id', filters.runway_id)
    if (filters?.date_from) params.set('date_from', filters.date_from)
    if (filters?.date_to) params.set('date_to', filters.date_to)
    if (filters?.include_demo) params.set('include_demo', 'true')
    const qs = params.toString()
    return apiRequest<SeveritySummary>(`/severity/summary${qs ? `?${qs}` : ''}`)
  },

  // Phase 8: historical comparisons & ReportLab PDF reports
  listComparisons: (inspectionId?: string) =>
    apiRequest<InspectionComparison[]>(
      `/comparisons${inspectionId ? `?inspection_id=${inspectionId}` : ''}`,
    ),

  createComparison: (payload: {
    previous_inspection_id: string
    current_inspection_id: string
    previous_image_id?: string
    current_image_id?: string
    method?: 'auto' | 'orb' | 'akaze'
  }) =>
    apiRequest<InspectionComparison>('/comparisons', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  deleteComparison: (comparisonId: string) =>
    apiRequest<void>(`/comparisons/${comparisonId}`, { method: 'DELETE' }),

  listReports: (inspectionId?: string) =>
    apiRequest<InspectionReport[]>(
      `/reports${inspectionId ? `?inspection_id=${inspectionId}` : ''}`,
    ),

  generateReport: (inspectionId: string) =>
    apiRequest<InspectionReport>('/reports', {
      method: 'POST',
      body: JSON.stringify({ inspection_id: inspectionId }),
    }),

  refreshReportDownload: (reportId: string) =>
    apiRequest<InspectionReport>(`/reports/${reportId}/download`),

  deleteReport: (reportId: string) =>
    apiRequest<void>(`/reports/${reportId}`, { method: 'DELETE' }),
}
