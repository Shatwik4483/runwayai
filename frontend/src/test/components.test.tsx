import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { AirportRunwaySelects } from '../components/AirfieldFilterBar'
import { CategoryFilter, applyFilter, defaultFilter } from '../components/CategoryFilter'
import { DeploymentReadiness } from '../components/DeploymentReadiness'
import { DemoBanner } from '../components/DetectionOverlay'
import { SeverityBadge, severityFootnote } from '../components/SeverityBadge'
import { RoleBadge, StatusBadge } from '../components/StatusBadge'
import type { Defect } from '../types/api'

const sampleDefects: Defect[] = [
  {
    id: 'd1',
    image_id: 'img1',
    defect_category: 'fod',
    confidence_score: 0.91,
    bounding_box: {
      x1: 10,
      y1: 10,
      x2: 50,
      y2: 50,
      x1_norm: 0.1,
      y1_norm: 0.1,
      x2_norm: 0.5,
      y2_norm: 0.5,
    },
    severity: 'critical',
    is_verified_criteria: false,
    is_demo: false,
    detection_source: 'model',
    review_status: 'confirmed',
  },
  {
    id: 'd2',
    image_id: 'img1',
    defect_category: 'surface_crack',
    confidence_score: null,
    bounding_box: {
      x1: 20,
      y1: 20,
      x2: 60,
      y2: 60,
      x1_norm: 0.2,
      y1_norm: 0.2,
      x2_norm: 0.6,
      y2_norm: 0.6,
    },
    severity: 'medium',
    is_verified_criteria: true,
    is_demo: false,
    detection_source: 'manual',
    review_status: 'confirmed',
  },
]

describe('SeverityBadge & honesty indicators', () => {
  it('marks unverified severity with an asterisk and verified without one', () => {
    const { rerender } = render(<SeverityBadge severity="high" verified={false} score={72} />)
    expect(screen.getByText(/High\*/i)).toBeInTheDocument()
    expect(screen.getByText('72')).toBeInTheDocument()

    rerender(<SeverityBadge severity="high" verified={true} source="inspector" />)
    expect(screen.getByText('High')).toBeInTheDocument()
    expect(screen.queryByText(/High\*/i)).not.toBeInTheDocument()
    expect(screen.getByText('inspector')).toBeInTheDocument()
  })

  it('provides clear footnotes and demo warning banner', () => {
    expect(severityFootnote(false)).toContain('Preliminary / unverified')
    expect(severityFootnote(true)).toContain('approved by an admin')
    render(<DemoBanner />)
    expect(screen.getByText(/DEMO MODE/i)).toBeInTheDocument()
  })
})

describe('CategoryFilter & applyFilter', () => {
  it('filters by category, manual missed toggle, and confidence threshold', () => {
    const base = defaultFilter()
    expect(applyFilter(sampleDefects, base)).toHaveLength(2)

    const noManual = { ...base, showMissed: false }
    expect(applyFilter(sampleDefects, noManual).map((d) => d.id)).toEqual(['d1'])

    const highConf = { ...base, minConfidence: 0.95 }
    // Manual box has null confidence so it stays visible when showMissed=true; model box is filtered out
    expect(applyFilter(sampleDefects, highConf).map((d) => d.id)).toEqual(['d2'])
  })

  it('toggles category chips on click', () => {
    const onChange = vi.fn()
    render(<CategoryFilter defects={sampleDefects} value={defaultFilter()} onChange={onChange} />)
    fireEvent.click(screen.getByRole('button', { name: /FOD/i }))
    expect(onChange).toHaveBeenCalledTimes(1)
    expect(onChange.mock.calls[0][0].categories.has('fod')).toBe(false)
  })
})

describe('AirfieldFilterBar & Status/Role badges', () => {
  it('disables runway selector until an airport is chosen and resets runway on change', () => {
    const onAirportChange = vi.fn()
    const onRunwayChange = vi.fn()
    render(
      <AirportRunwaySelects
        airports={[{ id: 'a1', airport_name: 'Metro Field', airport_code: 'KMTR' }]}
        runways={[{ id: 'r1', airport_id: 'a1', runway_identifier: '09L/27R' }]}
        airportId=""
        runwayId=""
        onAirportChange={onAirportChange}
        onRunwayChange={onRunwayChange}
      />,
    )
    const airportSelect = screen.getByLabelText('Filter by airport')
    const runwaySelect = screen.getByLabelText('Filter by runway')
    expect(runwaySelect).toBeDisabled()

    fireEvent.change(airportSelect, { target: { value: 'a1' } })
    expect(onAirportChange).toHaveBeenCalledWith('a1')
    expect(onRunwayChange).toHaveBeenCalledWith('')
  })

  it('renders role and inspection status badges', () => {
    render(
      <div>
        <RoleBadge role="researcher" />
        <StatusBadge status="analyzed" />
      </div>,
    )
    expect(screen.getByText('researcher')).toBeInTheDocument()
    expect(screen.getByText('analyzed')).toBeInTheDocument()
  })
})

describe('DeploymentReadiness (Phase 10)', () => {
  const base = {
    environment: 'production',
    ai_inference_mode: 'yolo',
    timestamp: '2026-12-12T08:00:00Z',
  }

  it('shows each check and the loaded model', () => {
    render(
      <DeploymentReadiness
        readiness={{
          ...base,
          status: 'ready',
          inference_service: {
            inference_mode: 'yolo',
            model_version: 'yolo11n-640-20261210',
            service_version: '0.4.0',
            demo: false,
          },
          checks: [
            { name: 'supabase_reachable', status: 'pass', detail: 'tables answered' },
            { name: 'inference_reachable', status: 'pass', detail: 'model loaded' },
          ],
        }}
      />,
    )
    expect(screen.getByTestId('readiness-overall')).toHaveTextContent('Ready')
    expect(screen.getByText(/yolo11n-640-20261210/)).toBeInTheDocument()
    expect(screen.getByText('supabase_reachable')).toBeInTheDocument()
  })

  it('flags demo mode and failures honestly', () => {
    const onRefresh = vi.fn()
    render(
      <DeploymentReadiness
        onRefresh={onRefresh}
        readiness={{
          ...base,
          status: 'not_ready',
          inference_service: { inference_mode: 'demo', model_version: null, service_version: null, demo: true },
          checks: [{ name: 'inference_reachable', status: 'fail', detail: 'every analysis would be rejected' }],
        }}
      />,
    )
    expect(screen.getByTestId('readiness-overall')).toHaveTextContent('Not ready')
    expect(screen.getByText(/no trained weights/)).toBeInTheDocument()
    expect(screen.getByText('FAIL')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /re-run readiness/i }))
    expect(onRefresh).toHaveBeenCalledOnce()
  })

  it('shows the error when the API is unreachable', () => {
    render(<DeploymentReadiness readiness={null} error="Readiness check failed (500)" />)
    expect(screen.getByText('Readiness check failed (500)')).toBeInTheDocument()
  })
})
