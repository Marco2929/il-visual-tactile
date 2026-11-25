export interface PositionOpt {
  code: string
  label: string
}

export interface VocabItem {
  code: string
  short?: string
  label: string
}

export interface ConditionVocabulary {
  boxhoehen: VocabItem[]
  bauteile: VocabItem[]
  positionen: VocabItem[]
  folienlagen: VocabItem[]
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

export interface RecorderChecks {
  arm_ready?: boolean
  wrist_live?: boolean
  ft_live?: boolean
  hand_joints_live?: boolean
  hand_action_live?: boolean
  arm_action_live?: boolean
  policy_arm_action_live?: boolean
}

export interface RecorderStatus {
  online: boolean
  mode?: string
  pid?: number
  state: string
  collection?: string
  root_dir?: string
  episode_idx?: number
  pending_episode?: string | null
  active_episode?: string | null
  active_controller?: string
  transition_busy?: boolean
  gate_status?: string
  gate_detail?: string
  pause_reason?: string
  interventions?: number
  frames_by_mode?: { policy?: number; paused?: number; teleop?: number }
  last_episode_dir?: string | null
  last_episode_status?: string | null
  checks?: RecorderChecks
}

export interface CollectionSummary {
  name: string
  source: 'mock' | 'external' | 'local'
  total: number
  success: number
  failed: number
  open: number
  dagger?: number
  labelled: number
  missing_labels: number
  mtime: number
}

export interface EpisodeListItem {
  name: string
  index: number
  status: 'success' | 'failed' | 'open'
  is_dagger?: boolean
  dagger_meta?: {
    interventions?: number
    frames_by_mode?: Record<string, number>
    recording_mode?: string
  } | null
  complete_labels: boolean
  has_start_preview: boolean
  has_end_preview: boolean
  has_svo2: boolean
  has_intervention_npy?: boolean
  extracted: boolean
  labels: Record<string, unknown>
}

export interface EpisodeDetailResponse {
  ok: boolean
  collection: string
  episode: string
  status: 'success' | 'failed' | 'open'
  is_dagger?: boolean
  dagger_meta?: {
    interventions?: number
    frames_by_mode?: Record<string, number>
    last_pause_reason?: string
  } | null
  complete_labels: boolean
  labels: Record<string, unknown>
  qa_report: Record<string, unknown> | null
  wrist_camera: Record<string, unknown> | null
  extracted: boolean
  has_svo2: boolean
  has_intervention_npy?: boolean
  svo2_mb: number | null
  has_start_preview: boolean
  has_end_preview: boolean
}

export interface CuratedCheckpoint {
  id: string
  name: string
  mode: 'deploy' | 'deploy_relative'
  run_dir: string
  ckpt_file: string
  default_label: string
  inference_steps: number
  use_progress: boolean
  progress_head: string
  description: string
  exists: boolean
}

export interface CkptMeta {
  stem: string
  epoch: number | null
  metric: number | null
}

export interface DiscoveredRun {
  group: string
  run_name: string
  run_dir: string
  task_name: string
  suggested_mode: 'deploy' | 'deploy_relative'
  checkpoints: CkptMeta[]
  eval: { best_ckpt?: string; best_val_action_mse?: number }
}

export interface ProgressHeadOpt {
  name: string
  path: string
  is_recommended: boolean
}

export interface ConfigResponse {
  ok: boolean
  mock_mode?: boolean
  positions: PositionOpt[]
  heights: string[]
  verdicts: string[]
  failure_modes: string[]
  behavior_keys: string[]
  vocabulary?: ConditionVocabulary
  preset?: RecordingPreset
  collections?: CollectionSummary[]
  catalog: {
    defaults: { rollout_root: string; progress_head: string }
    curated: CuratedCheckpoint[]
    runs: DiscoveredRun[]
    progress_heads: ProgressHeadOpt[]
  }
}

export interface ProcessStatus {
  slot: string
  running: boolean
  exit_code: number | null
  started_at: number | null
  uptime_s: number | null
  meta: Record<string, unknown>
  log_seq: number
}

export interface ProgressSample {
  t: number
  dt: number
  progress: number
  state_id: number | null
  state_name: string | null
  raw_state_id: number | null
  raw_state_name: string | null
  probs: number[] | null
  ema_alpha?: number
  gate_threshold?: number
  consecutive?: number
  patience?: number
  would_stop?: boolean
  stop_enabled?: boolean
  stopped?: boolean
  transitions?: number
}

export interface EePoseSample {
  t: number
  dt: number
  x: number
  y: number
  z: number
  dz: number
  qx: number
  qy: number
  qz: number
  qw: number
  tx: number | null
  ty: number | null
  tz: number | null
  source: 'TF' | 'MOCK'
}

export interface TelemetryState {
  ok: boolean
  mock_local?: boolean
  ts?: number
  latest: ProgressSample | null
  history: ProgressSample[]
  transitions?: number
  ee_latest: EePoseSample | null
  ee_history: EePoseSample[]
  target_latest?: { x: number; y: number; z: number } | null
  action_pose_latest?: { x: number; y: number; z: number } | null
  gate?: {
    status: string
    detail: string
    age_s: number | null
    policy_gate_last: boolean | null
  }
  buffer?: {
    depth: number | null
    cursor: number | null
    next_step: number | null
    age_s: number | null
  }
  policy?: {
    status: string
    age_s: number | null
    done: boolean
    progress_age_s: number | null
  }
  cameras?: {
    wrist?: { source: string; age_s: number | null }
    front?: { source: string; age_s: number | null }
  }
}

export interface AppStateResponse {
  ok: boolean
  mock_mode?: boolean
  processes: Record<'bridge' | 'policy' | 'logger' | 'recorder' | 'dagger' | 'bg_build' | 'bg_viewer', ProcessStatus>
  last_stop_ms: number | null
  last_gate_action: string | null
  ros: TelemetryState
  preset?: RecordingPreset
  recorder?: RecorderStatus
  last_episode?: {
    collection: string
    episode: string
    status: 'success' | 'failed' | 'open'
    has_start: boolean
    has_end: boolean
  } | null
}

export interface DeployFormState {
  mode: 'deploy_relative' | 'deploy' | 'mock'
  runDir: string
  ckptFile: string
  inferenceSteps: number
  useProgress: boolean
  progressCheckpoint: string
  progressThreshold: number
  emaAlpha: number
  enableStop: boolean
  mockEpisode: number
  mockStore: 'demos' | 'rollouts'
  mockHz: number
  mockLoop: boolean
  loggerLabel: string
  loggerNotes: string
  loggerBagWrist: boolean
  loggerLogPc: boolean
}

export interface RolloutGroupSummary {
  name: string
  total: number
  complete: number
  unlabelled: number
  scored: number
  counts: Record<string, number>
  success_rate: number | null
  mtime: number
}

export interface RolloutOutcome {
  rollout: string
  rollout_index: number | null
  checkpoint: string
  verdict: string | null
  success: boolean | null
  failure_mode: string | null
  comment: string
  behavior: Record<string, number | null>
  tags: string[]
  conditions: string
  start_mode?: string | null
  start_position?: string | null
  start_height?: string | null
  part?: string | null
  foil_layer?: string | null
  scene?: string | null
  plan_code?: string | null
  duration_s: number | null
  stop_reason: string | null
  num_inference_steps: number | null
  started_wall: string | null
  chunks: number | null
  annotator: string | null
  annotated_wall: string | null
}

export interface RolloutListItem {
  name: string
  index: number | null
  complete: boolean
  has_wrist_bag: boolean
  outcome: RolloutOutcome
  meta: {
    checkpoint?: string
    notes?: string
    started_wall?: string
    git_commit?: string
    num_inference_steps?: number
    start_position?: string
    start_height?: string
    part?: string
    foil_layer?: string
  }
  summary: Record<string, unknown>
}

export interface RolloutDetailResponse {
  ok: boolean
  group: string
  rollout: string
  complete: boolean
  has_wrist_bag: boolean
  has_npz: boolean
  meta: Record<string, unknown>
  summary: Record<string, unknown>
  outcome: RolloutOutcome
  series: {
    target_pose: Array<{ t: number; x: number; y: number; z: number }>
    closure: Array<{ t: number; deg: number }>
    buffer: Array<{ t: number; depth: number }>
    progress: Array<{ t: number; progress: number }>
    status_events: Array<{ t: number; value: string }>
  }
}

export interface BehaviorGraphRunItem {
  name: string
  path: string
  mtime: number
}

export interface BehaviorGraphGroupStatus extends RolloutGroupSummary {
  online_embeddings_count: number
  exported: boolean
  exported_layers: string[]
  exported_videos: number
  built_runs: BehaviorGraphRunItem[]
}

export interface BehaviorGraphsStatusResponse {
  ok: boolean
  venv_ready: boolean
  dinov3_ready: boolean
  total_built_runs: number
  viewer_port: number
  viewer_url: string
  viewer_ready: boolean
  data_root: string
  groups: BehaviorGraphGroupStatus[]
  build_process: ProcessStatus
  viewer_process: ProcessStatus
}
