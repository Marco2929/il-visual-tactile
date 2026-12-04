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

export type GateStatus = 'PASS' | 'WARN' | 'FAIL'

export interface EvalGate {
  status: GateStatus
  tiles: {
    safety: GateStatus
    smoothness: GateStatus
    accuracy: GateStatus
    latency: GateStatus
  }
  reasons: string[]
}

export interface EvalDryrunModeSummary {
  n_episodes: number
  z_min_err_p50_mm: number | null
  z_min_err_min_mm: number | null
  z_min_err_max_mm?: number | null
  z_cmd_min_err_min_mm?: number | null
  seam_jump_p50_mm?: number | null
  seam_pullback_p50_mm: number | null
  seam_pullback_frac?: number | null
  cv_target?: number | null
  cv_actual: number | null
  speed_ratio: number | null
  descent_vz_mms?: number | null
  descent_vz_demo_mms?: number | null
  descent_vz_ratio?: number | null
  descent_time_s?: number | null
  sawtooth_dip_pct?: number | null
  hand_desync_deg: number | null
  workspace_violations: number
  quat_invalid?: number
  starved_pct: number
  per_episode?: Array<Record<string, number | null>>
}

export interface EvalCheckpointRow {
  epoch: number
  ckpt_name: string
  ckpt_stem: string
  ckpt_path: string
  val_action_mse: number | null
  xy_search_mse: number | null
  pos_mae_mm: number | null
  z_mae_mm: number | null
  rot_mae_deg: number | null
  hand_mae_deg: number | null
  phase_mse: Record<string, number | null>
  phase_pos_mae_mm: Record<string, number | null>
}

export interface EvalModalityVariant {
  val_action_mse: number | null
  xy_search_mse: number | null
  pos_mae_mm: number | null
  z_mae_mm: number | null
  rot_mae_deg: number | null
  hand_mae_deg: number | null
  ratio_vs_full?: number | null
  xy_search_ratio_vs_full?: number | null
  pos_mae_ratio_vs_full?: number | null
  phase_mse?: Record<string, number | null>
}

export interface EvalSummary {
  schema_version?: number
  evaluated_at?: string
  elapsed_sec?: number
  run_dir: string
  run_name?: string
  zarr_path?: string
  task_name?: string
  is_relative?: boolean
  action_type?: string
  n_obs_steps?: number
  n_action_steps?: number
  horizon?: number
  use_ema?: boolean
  best_epoch: number | null
  best_ckpt: string | null
  best_ckpt_stem?: string | null
  best_val_action_mse: number | null
  best_pos_mae_mm?: number | null
  best_z_mae_mm?: number | null
  best_rot_mae_deg?: number | null
  best_hand_mae_deg?: number | null
  best_xy_search_epoch?: number | null
  best_xy_search_mse?: number | null
  checkpoints?: EvalCheckpointRow[]
  modality_ablation_on_best?: Record<string, EvalModalityVariant>
  sample_consistency?: {
    k_samples: number
    n_windows?: number
    seed_std_pos_mean_mm: number | null
    seed_std_pos_p95_mm: number | null
    seed_std_pos_step0_mm?: number | null
    seed_std_hand_mean_deg: number | null
  }
  latency?: {
    n_runs: number
    infer_p50_ms: number | null
    infer_p95_ms: number | null
    infer_mean_ms: number | null
  }
  dryrun?: {
    fzi_gain?: number
    sim_infer_ms?: number
    closed_loop?: EvalDryrunModeSummary
    open_loop?: EvalDryrunModeSummary
  }
  gate?: EvalGate
}

export interface RealRolloutItem {
  group: string
  rollout_id: string
  run_dir: string
  run_name: string
  ckpt_stem: string
  epoch: number | null
  verdict: string
  success: boolean | null
  failure_mode: string | null
  behavior: Record<string, number | null>
  comment: string
  duration_s: number | null
  timestamp: string
}

export interface RealRolloutAggregate {
  n_rollouts: number
  n_judged: number
  n_success: number
  n_partial: number
  n_fail: number
  n_void: number
  n_unlabelled: number
  success_rate: number | null
  failure_modes: Record<string, number>
  behavior_means: Record<string, number | null>
  descent_vz_mms?: number | null
  descent_time_s?: number | null
  groups: string[]
  epoch?: number | null
  rollouts: RealRolloutItem[]
  by_ckpt?: Record<string, RealRolloutAggregate>
}

export interface DiscoveredRun {
  group: string
  run_name: string
  display_name?: string
  short_label?: string
  action_type?: string
  modalities?: string
  dataset_tag?: string
  run_dir: string
  task_name: string
  suggested_mode: 'deploy' | 'deploy_relative'
  checkpoints: CkptMeta[]
  eval: {
    best_ckpt?: string | null
    best_epoch?: number | null
    best_val_action_mse?: number | null
    best_pos_mae_mm?: number | null
    best_z_mae_mm?: number | null
    best_hand_mae_deg?: number | null
    action_type?: string | null
    is_relative?: boolean | null
    gate?: EvalGate | null
    dryrun_closed?: EvalDryrunModeSummary | null
    dryrun_open?: EvalDryrunModeSummary | null
    latency?: EvalSummary['latency'] | null
    has_traces?: boolean
    timestamp?: string | null
  }
}

export interface EvalConfigDetails {
  exp_name?: string | null
  task_name?: string | null
  architecture?: {
    n_layer?: number | null
    n_head?: number | null
    n_emb?: number | null
    horizon?: number | null
    n_obs_steps?: number | null
    n_action_steps?: number | null
    state_history?: boolean | null
    proprio_dropout_prob?: number | null
    state_mlp_size?: number[] | null
    pc_conditioned?: boolean | null
    denoise_timesteps?: number | null
    num_inference_steps?: number | null
    flow_ratio?: number | null
    ct_ratio?: number | null
  }
  vision?: {
    rgb_encoder_type?: string | null
    rgb_model?: string | null
    rgb_frozen?: boolean | null
    rgb_keys?: string[] | null
    color_jitter?: string | null
    random_crop_ratio?: number | null
    wrist_encoder_lr?: number | null
  }
  dataset?: {
    class?: string | null
    zarr_name?: string | null
    height_mode?: string | null
    val_ratio?: number | null
    max_train_episodes?: number | null
    noise_aug?: boolean | null
    agent_pos_noise_std?: number | null
  }
  training?: {
    num_epochs?: number | null
    batch_size?: number | null
    lr?: number | null
    weight_decay?: number | null
    lr_scheduler?: string | null
    seed?: number | null
    use_ema?: boolean | null
    grad_accum?: number | null
    wandb_group?: string | null
  }
  extra_flags?: Array<{ scope: string; key: string; value: string }>
  clearml?: {
    task_id?: string | null
    task_name?: string | null
    tags?: string[] | null
    pulled_at?: string | null
  } | null
}

export interface EvalOverviewRun extends DiscoveredRun {
  archived?: boolean
  has_eval: boolean
  has_traces: boolean
  has_report: boolean
  has_config?: boolean
  config_details?: EvalConfigDetails | null
  pinned_rank?: number | null
  pinned_name?: string | null
  pinned_description?: string | null
  eval_summary: EvalSummary | null
  real_rollouts: RealRolloutAggregate | null
}

export interface EvalOverviewResponse {
  ok: boolean
  runs: EvalOverviewRun[]
  n_total: number
  n_active?: number
  n_archived?: number
  n_evaluated: number
  n_with_real_rollouts: number
  eval_process: ProcessStatus
}

export interface EvalTraceModeData {
  metrics: Record<string, number | null>
  t_s: number[]
  z_demo_mm: number[]
  z_target_mm: number[]
  z_exec_mm: number[]
  v_demo_mms: number[]
  v_exec_mms: number[]
  hand_demo_deg: number[]
  hand_exec_deg: number[]
  chunk_t_s: number[]
  pinch_demo_t_s: number | null
  pinch_exec_t_s: number | null
  z_demo_min_mm: number
}

export interface EvalTracesResponse {
  ok: boolean
  data: {
    run_dir: string
    ckpt_name: string
    ckpt_stem: string
    is_relative: boolean
    action_type: string
    fzi_gain: number
    episodes: Array<{
      episode_id: number
      closed_loop: EvalTraceModeData
      open_loop: EvalTraceModeData
    }>
  }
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
    customer?: { source: string; age_s: number | null }
  }
  hand?: {
    error_code: number
    connected: boolean | null
    max_temp_c: number | null
    hottest_joint: string | null
    age_s: number | null
  }
}

export interface AppStateResponse {
  ok: boolean
  mock_mode?: boolean
  processes: Record<'bridge' | 'policy' | 'logger' | 'recorder' | 'dagger' | 'bg_build' | 'bg_viewer' | 'eval', ProcessStatus>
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
  loggerCustomerClip: boolean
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
    scene?: string
    plan_code?: string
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
