export interface PositionOpt {
  code: string
  label: string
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
  positions: PositionOpt[]
  heights: string[]
  verdicts: string[]
  failure_modes: string[]
  behavior_keys: string[]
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
  processes: Record<'bridge' | 'policy' | 'logger', ProcessStatus>
  last_stop_ms: number | null
  last_gate_action: string | null
  ros: TelemetryState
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
