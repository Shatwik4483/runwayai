export type UserRole = 'inspector' | 'admin' | 'researcher' | 'viewer'

export type InspectionStatus = 'draft' | 'uploaded' | 'analyzing' | 'analyzed' | 'failed'

export interface Profile {
  id: string
  email: string
  full_name: string
  role: UserRole
  created_at?: string | null
}

export interface Airport {
  id: string
  airport_name: string
  airport_code?: string | null
  location?: string | null
  created_by?: string | null
  created_at?: string | null
}

export interface Runway {
  id: string
  airport_id: string
  runway_identifier: string
  runway_length?: number | null
  runway_width?: number | null
  created_at?: string | null
}

export type DefectCategory =
  | 'surface_crack'
  | 'pothole_deterioration'
  | 'fod'
  | 'standing_water'
  | 'marking_deterioration'

export type Severity = 'critical' | 'high' | 'medium' | 'low' | 'unassessed'

export type SeverityLevel = Exclude<Severity, 'unassessed'>

export type SeveritySource = 'rules' | 'inspector'

export interface SeverityFactor {
  key: 'category' | 'size' | 'cluster' | 'zone' | string
  label: string
  value?: string | null
  points: number
  detail: string
}

export interface SizeBand {
  below: number | null
  points: number
}

export interface ClusterBand {
  min_count: number
  points: number
}

export interface CategoryRule {
  base_points: number
  base_reason: string
  size_metric: 'area_ratio' | 'extent_ratio'
  size_bands: SizeBand[]
  cluster_bands: ClusterBand[]
}

export interface ZoneRule {
  label: string
  keywords: string[]
  points: number
}

export interface SeverityCriteria {
  name: string
  levels: { medium: number; high: number; critical: number }
  categories: Record<DefectCategory, CategoryRule>
  zones: ZoneRule[]
  notes?: string | null
}

export interface EffectiveCriteria {
  airport_id?: string | null
  source: 'default' | 'airport'
  version_label: string
  is_verified: boolean
  criteria: SeverityCriteria
  version?: number | null
  approval_reference?: string | null
  approved_by?: string | null
  approved_at?: string | null
  updated_at?: string | null
  notice: string
}

export interface SeverityCounts {
  critical: number
  high: number
  medium: number
  low: number
  unassessed: number
}

export interface CategorySeverity extends SeverityCounts {
  defect_category: DefectCategory
}

export interface InspectionSeverity extends SeverityCounts {
  inspection_id: string
  inspection_date?: string | null
  label: string
}

export interface PriorityDefect {
  id: string
  inspection_id: string
  image_id: string
  defect_category: DefectCategory
  severity: Severity
  severity_score?: number | null
  severity_source?: SeveritySource | null
  is_verified_criteria: boolean
  is_demo: boolean
  detection_source: DetectionSource
  review_status: ReviewStatus
  severity_rationale?: string | null
  inspection_date?: string | null
  airport?: string | null
  runway?: string | null
  runway_section?: string | null
}

export interface SeveritySummary {
  scope: Record<string, string | null>
  includes_demo: boolean
  totals: SeverityCounts
  categories: CategorySeverity[]
  inspections: InspectionSeverity[]
  priority: PriorityDefect[]
  verified: number
  preliminary: number
  inspector_overrides: number
  false_positives_excluded: number
  criteria_versions: string[]
  note: string
}

export interface ReassessResult {
  inspection_id: string
  criteria_version: string
  is_verified_criteria: boolean
  assessed: number
  updated: number
  skipped_overrides: number
}

export type InferenceMode = 'demo' | 'yolo'

/** Phase 4: where a defect row came from. 'manual' = drawn by an inspector because the model missed it. */
export type DetectionSource = 'model' | 'demo' | 'manual'

/** Phase 4: inspector verdict on a detection. */
export type ReviewStatus = 'pending' | 'confirmed' | 'false_positive'

export interface DefectBoundingBox {
  x1: number
  y1: number
  x2: number
  y2: number
  x1_norm: number
  y1_norm: number
  x2_norm: number
  y2_norm: number
  coordinate_space?: string
}

export interface Defect {
  id: string
  image_id: string
  defect_category: DefectCategory
  class_name?: string | null
  /** Model confidence. Null for demo output. Never a severity. */
  confidence_score: number | null
  bounding_box: DefectBoundingBox
  severity: Severity
  measured_dimensions?: { area_px?: number; area_ratio?: number; units?: string } | null
  is_verified_criteria: boolean
  severity_rationale?: string | null
  is_demo: boolean
  model_version?: string | null
  detection_source: DetectionSource
  review_status: ReviewStatus
  reviewed_by?: string | null
  reviewed_at?: string | null
  review_note?: string | null
  created_at?: string | null
  /** Phase 5: rule score (0-100) behind the level. Never derived from confidence. */
  severity_score?: number | null
  severity_factors?: SeverityFactor[] | null
  severity_criteria_version?: string | null
  /** 'rules' = computed, 'inspector' = overridden by a person. Null while unassessed. */
  severity_source?: SeveritySource | null
  severity_assessed_at?: string | null
  severity_override_by?: string | null
  severity_override_note?: string | null
}

export interface QualityCounts {
  detections: number
  confirmed: number
  false_positives: number
  pending: number
  missed: number
  precision_estimate: number | null
  recall_estimate: number | null
}

export interface CategoryQuality extends QualityCounts {
  defect_category: DefectCategory
}

export interface QualitySummary {
  scope: { inspection_id?: string | null; model_version?: string | null }
  includes_demo: boolean
  model_versions: string[]
  totals: QualityCounts
  categories: CategoryQuality[]
  reviewed_fraction: number | null
  note: string
}

export interface ManualDefectInput {
  defect_category: DefectCategory
  x1_norm: number
  y1_norm: number
  x2_norm: number
  y2_norm: number
  review_note?: string
}

export interface ImageAnalysis {
  inspection_id: string
  image_id: string
  inference_mode: InferenceMode
  model_version?: string | null
  demo_notice?: string | null
  analyzed_at: string
  annotated_signed_url?: string | null
  defect_count: number
  defects: Defect[]
  warnings: string[]
  timing_ms: Record<string, number>
  analysis_params?: Record<string, unknown>
}

export interface InspectionImage {
  id: string
  inspection_id: string
  original_image_path: string
  annotated_image_path?: string | null
  original_filename: string
  content_type: string
  file_size_bytes: number
  width_px?: number | null
  height_px?: number | null
  inference_mode?: InferenceMode | null
  model_version?: string | null
  uploaded_at?: string | null
  analyzed_at?: string | null
  analysis_params?: Record<string, unknown> | null
  original_signed_url?: string | null
  annotated_signed_url?: string | null
  signed_url_expires_at?: string | null
  defects?: Defect[]
}

export interface ImageSignedUrls {
  inspection_id: string
  image_id: string
  original_signed_url?: string | null
  annotated_signed_url?: string | null
  expires_in: number
  expires_at: string
}

export interface DefectHistoryItem extends Defect {
  inspection_id: string
  inspection_date?: string | null
  airport_id?: string | null
  airport_name?: string | null
  airport_code?: string | null
  runway_id?: string | null
  runway_identifier?: string | null
  runway_section?: string | null
}

export interface DefectHistoryPage {
  total: number
  limit: number
  offset: number
  items: DefectHistoryItem[]
}

export interface Inspection {
  id: string
  user_id: string
  airport_id: string
  runway_id: string
  airport_name?: string | null
  airport_code?: string | null
  runway_identifier?: string | null
  inspection_date: string
  runway_section: string
  notes?: string | null
  status: InspectionStatus
  image_count: number
  defect_count?: number
  critical_high_count?: number
  created_at?: string | null
  updated_at?: string | null
}

export interface InspectionDetail extends Inspection {
  images: InspectionImage[]
}

export interface HealthStatus {
  status: string
  app_name: string
  environment: string
  deployment_platform: string
  supabase_configured: boolean
  ai_inference_mode: string
  ai_inference_configured?: boolean
  timestamp: string
}

export type ReadinessCheckStatus = 'pass' | 'warn' | 'fail'

export interface ReadinessCheck {
  name: string
  status: ReadinessCheckStatus
  detail: string
}

export interface ReadinessStatus {
  status: 'ready' | 'degraded' | 'not_ready'
  environment: string
  ai_inference_mode: string
  inference_service: {
    inference_mode: string | null
    model_version: string | null
    service_version: string | null
    demo: boolean
  } | null
  checks: ReadinessCheck[]
  timestamp: string
}

export type AlignmentStatus = 'aligned' | 'uncertain' | 'unreliable' | 'unavailable'
export type ProgressionStatus = 'worsened' | 'stable' | 'improved'

export interface AlignmentMetrics {
  method: string
  alignment_status: AlignmentStatus
  keypoints_baseline: number
  keypoints_current: number
  good_matches: number
  inlier_count: number
  inlier_ratio: number
  reprojection_error_px?: number | null
  luminance_delta?: number | null
  warnings: string[]
  uncertainty_notice: string
}

export interface MatchedDefectPair {
  defect_category: DefectCategory
  baseline_defect_id: string
  current_defect_id: string
  iou: number
  baseline_area_ratio?: number | null
  current_area_ratio?: number | null
  area_delta_ratio?: number | null
  area_delta_pct?: number | null
  baseline_severity: string
  current_severity: string
  progression: ProgressionStatus
  match_confidence: 'projected_alignment' | 'uncertain_alignment'
}

export interface CategoryDelta {
  defect_category: DefectCategory
  baseline_count: number
  current_count: number
  count_delta: number
  baseline_area_ratio_sum: number
  current_area_ratio_sum: number
  area_ratio_delta: number
}

export interface InspectionComparison {
  id: string
  previous_inspection_id: string
  current_inspection_id: string
  created_by?: string | null
  created_at?: string | null
  previous_inspection_date?: string | null
  current_inspection_date?: string | null
  airport_name?: string | null
  airport_code?: string | null
  runway_identifier?: string | null
  previous_section?: string | null
  current_section?: string | null
  previous_image_id?: string | null
  current_image_id?: string | null
  previous_signed_url?: string | null
  current_signed_url?: string | null
  alignment: AlignmentMetrics
  matched_pairs: MatchedDefectPair[]
  unmatched_baseline_count: number
  unmatched_current_count: number
  category_deltas: CategoryDelta[]
  summary_notes: string[]
}

export interface InspectionReport {
  id: string
  inspection_id: string
  report_storage_path: string
  generated_by?: string | null
  generated_at?: string | null
  download_signed_url?: string | null
  expires_in?: number | null
  inspection_date?: string | null
  airport_name?: string | null
  airport_code?: string | null
  runway_identifier?: string | null
  runway_section?: string | null
  includes_demo: boolean
}
