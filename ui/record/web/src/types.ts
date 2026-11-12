export interface VocabItem {
  code: string
  short?: string
  label: string
}

export interface Vocabulary {
  boxhoehe: VocabItem[]
  bauteil: VocabItem[]
  position: VocabItem[]
  folienlage: VocabItem[]
}

export interface RecordingPreset {
  collection: string
  boxhoehe: string | null
  bauteil: string | null
  position: string | null
  folienlage: string | null
  notes: string
  updated_at?: string
}

export interface CollectionSummary {
  name: string
  source: string
  total: number
  success: number
  failed: number
  open: number
  labelled: number
  missing_labels: number
  mtime: number
}

export interface ConfigResponse {
  ok: boolean
  preset: RecordingPreset
  vocabulary: Vocabulary
  collections: CollectionSummary[]
}

export interface RecorderChecks {
  arm_ready?: boolean
  wrist_live?: boolean
  ft_live?: boolean
  hand_joints_live?: boolean
  hand_action_live?: boolean
  arm_action_live?: boolean
}

export interface RecorderStatus {
  online: boolean
  mode?: 'hardware' | 'mock'
  pid?: number
  state: 'IDLE' | 'SETUP' | 'RECORDING' | 'CONFIRMING' | 'OFFLINE'
  collection?: string
  root_dir?: string
  episode_idx?: number
  pending_episode?: string | null
  last_episode_dir?: string | null
  last_episode_status?: string | null
  preset?: RecordingPreset
  checks?: RecorderChecks
  updated_at?: string
}

export interface AppStateResponse {
  ok: boolean
  preset: RecordingPreset
  recorder: RecorderStatus
  proc: { running: boolean; mode: string | null; seq: number }
  last_episode: {
    collection: string
    episode: string
    status: string
    has_start: boolean
    has_end: boolean
  } | null
}

export interface EpisodeLabelsData {
  schema_version?: number
  slot?: number | null
  slot_no?: number | null
  in_plan?: boolean
  code?: string | null
  boxhoehe?: string | null
  boxhoehe_label?: string | null
  bauteil?: string | null
  bauteil_label?: string | null
  position?: string | null
  position_label?: string | null
  folienlage?: string | null
  folienlage_label?: string | null
  scene?: string | null
  block?: number | null
  collection?: string | null
  episode_dir?: string | null
  episode_idx?: number | null
  episode_status?: string | null
  notes?: string
  recorded_at?: string
  updated_at?: string
}

export interface EpisodeListItem {
  name: string
  index: number
  status: 'success' | 'failed' | 'open'
  complete_labels: boolean
  has_start_preview: boolean
  has_end_preview: boolean
  has_svo2: boolean
  extracted: boolean
  labels: EpisodeLabelsData
}

export interface CollectionStats {
  total: number
  success: number
  failed: number
  open: number
  labelled: number
  missing_labels: number
}

export interface EpisodeDetailResponse {
  ok: boolean
  collection: string
  episode: string
  status: 'success' | 'failed' | 'open'
  complete_labels: boolean
  labels: EpisodeLabelsData
  qa_report: Record<string, unknown> | null
  wrist_camera: Record<string, unknown> | null
  extracted: boolean
  has_svo2: boolean
  svo2_mb: number | null
  has_start_preview: boolean
  has_end_preview: boolean
}
