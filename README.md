# Imitation learning for flexible object grasping

Imitation learning on a UR10e workcell with interchangeable
multi-finger hands (Tesollo DG5F, Inspire), SenseGlove-based teleoperation and
policy deployment.

This document is a task-oriented reference: each section covers one stage of the
workflow, from bringing up hardware to training and deploying a policy.

## Contents

1. [Hardware drivers](#1-hardware-drivers)
2. [Robot model, MoveIt and controllers](#2-robot-model-moveit-and-controllers)
3. [Camera calibration](#3-camera-calibration)
4. [Teleoperation](#4-teleoperation)
5. [Recording and dataset preparation](#5-recording-and-dataset-preparation)
6. [Training](#6-training)
7. [Deployment](#7-deployment)
8. [Rollout logging and analysis](#8-rollout-logging-and-analysis)
9. [Documentation and Experiments](#9-documentation-and-experiments)

---

## 1. Hardware drivers

### Tesollo DG5F (right hand)

Communicates over Modbus TCP.

```bash
ros2 launch dg5f_driver dg5f_right_driver.launch.py \
  delto_ip:=192.168.56.102 delto_port:=502 fingertip_sensor:=true
```

`fingertip_sensor:=true` enables the fingertip force/torque topics, which the
recording scripts consume.

Send a test trajectory to verify the hand responds:

```bash
ros2 topic pub --once /dg5f_right/dg5f_right_controller/joint_trajectory \
  trajectory_msgs/msg/JointTrajectory "{
  joint_names: [
    rj_dg_1_1, rj_dg_1_2, rj_dg_1_3, rj_dg_1_4,
    rj_dg_2_1, rj_dg_2_2, rj_dg_2_3, rj_dg_2_4,
    rj_dg_3_1, rj_dg_3_2, rj_dg_3_3, rj_dg_3_4,
    rj_dg_4_1, rj_dg_4_2, rj_dg_4_3, rj_dg_4_4,
    rj_dg_5_1, rj_dg_5_2, rj_dg_5_3, rj_dg_5_4],
  points: [{
    positions: [0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0],
    velocities: [0.0, 0.0, 0.0, 0.0,
                 0.0, 0.0, 0.0, 0.0,
                 0.0, 0.0, 0.0, 0.0,
                 0.0, 0.0, 0.0, 0.0,
                 0.0, 0.0, 0.0, 0.0],
    time_from_start: {sec: 2, nanosec: 500000000}}]}"
```

### Inspire hand

```bash
ros2 run inspire_hand_modbus_ros2 hand_modbus_control_node
ros2 run inspire_hand_modbus_ros2 inspire_hand_modbus_topic.py
ros2 run inspire_hand_modbus_ros2 touch_data.py
```

Send a test pose to verify the hand responds:

```bash
ros2 topic pub --once /set_angle_data service_interfaces/msg/SetAngle1 \
  "{finger_ids: [1, 2, 3, 4, 5, 6], angles: [1000, 1000, 1000, 1000, 1000, 000]}"
```

### SenseGlove (R1 glove + Tesollo mapper)

Run in containers via the distribution launcher. Start the glove first, then the
hand:

```bash
uv run start.py r1 --num-gloves 1
uv run start.py tesollo --delto-ip 192.168.56.102 --hand right --glove-id 70
```

See [`src/senseglove/distribution/README.md`](src/senseglove/distribution/README.md)
for the lab-specific setup and the reasoning behind each argument.

---

## 2. Robot model, MoveIt and controllers

### Inspecting and generating the robot description

The workcell URDF is assembled from an arm, a hand and a flange adapter.
Visualise a combination before committing to it:

```bash
ros2 launch moveit_ur_hand_config view_robot.launch.py \
  ur_type:=ur10e hand_type:=inspire_strong_hand flange_type:=ring
```

Generate the flattened URDF used by the launch files and the policy code:

```bash
./src/moveit_ur_hand_config/scripts/generate_urdf.sh ur10e inspire_strong_hand ring
```

### Full stack with MoveIt

Each launch file brings up the arm, the selected hand and MoveIt together:

```bash
ros2 launch il_main ur_tesollo_moveit.launch.py
ros2 launch il_main ur_inspire_moveit.launch.py
```

### Switching controllers

Trajectory control and direct position streaming are mutually exclusive, so
switching requires deactivating one while activating the other:

```bash
# To trajectory control (MoveIt, teleop)
ros2 control switch_controllers \
  --deactivate forward_position_controller \
  --activate scaled_joint_trajectory_controller

# To direct position streaming
ros2 control switch_controllers \
  --deactivate scaled_joint_trajectory_controller \
  --activate forward_position_controller
```

---

## 3. Camera calibration

Two camera mountings are supported and each uses a different calibration model:
the ZED is fixed in the scene (hand-to-eye), the RealSense is mounted on the
wrist (eye-in-hand).

### Starting the calibration node

```bash
ros2 launch calibration_camera calibration.launch.py camera:=zed
ros2 launch calibration_camera calibration.launch.py camera:=realsense
```

### Workflow

**Step 1 - collect samples.** Move the robot to a new pose and log it. Repeat
8-20 times, spreading the poses across the workspace and varying orientation:

```bash
ros2 service call /calibration/log_data interfaces/srv/LogCalibrationData "{}"
```

**Step 2 - check progress** at any point:

```bash
ros2 service call /calibration/get_status interfaces/srv/GetCalibrationStatus "{}"
```

**Step 3 - save the collected data** under a named run:

```bash
ros2 service call /calibration/save_data interfaces/srv/SaveCalibrationData \
  "{folder_name: 'run01'}"
```

**Step 4 - solve.** The `hand_in_eye` flag selects the model, so it must match
the camera being calibrated:

```bash
# RealSense: eye-in-hand
ros2 service call /calibration/run_calibration interfaces/srv/RunCalibration \
  "{hand_in_eye: true, method: '', data_dir: ''}"

# ZED: hand-to-eye
ros2 service call /calibration/run_calibration interfaces/srv/RunCalibration \
  "{hand_in_eye: false, method: '', data_dir: '/ros2_ws/data/calibration/realsense_eye_in_hand'}"
```

---

## 4. Teleoperation

### Bring-up

Start the robot stack and the glove tracking:

```bash
ros2 launch il_main ur_tesollo_moveit.launch.py
ros2 launch r1_bringup r1.launch.py
ros2 launch senseglove_bringup senseglove.launch.py
```

### Running

Move the arm to a defined starting pose, then start the teleop node:

```bash
python3 src/il_main/il_main/utils/move_utils/move_robot_pose.py
ros2 run il_main teleop_ur
```

`teleop_ur` stays idle until it is enabled - the recorder publishes the enable
signal, so during data collection it is armed automatically.

### SenseGlove + Tesollo

```bash
cd ~/dev/il-visual-tactile/src/senseglove/distribution && uv run start.py r1 --tag cyclone-latest --num-gloves 1
cd ~/dev/il-visual-tactile/src/senseglove/distribution && uv run start.py tesollo --tag cyclone-latest --hand right --glove-id 70 --delto-ip 192.168.56.102
bash src/senseglove/guard/run_watchdog.sh
```

---

## 5. Recording and dataset preparation

### Environment

These variables select the output folder and the kinematic model, and must be set
in every shell that runs the recording or post-processing scripts:

```bash
export FOLDER_NAME="dataset_collection"
export URDF_PATH="/ros2_ws/src/moveit_ur_hand_config/urdf/inspire_strong_hand_ur10e_flange_workcell.urdf"
export ROBOT_TIP_FRAME="right_inspire_base_link"
```

`FOLDER_NAME` is set per collection campaign, for example:

```bash
export FOLDER_NAME="foil_lifting_collection_tesollo_middle"
export FOLDER_NAME="box_opening_collection"
```

### Recording

```bash
# Teleop demonstrations (random start poses, Vive Tracker triggered)
python data/recording/record_utils/record.py

# HG-DAgger intervention recording (SVO2 + Wrist Bag, driven via Operate or /rollout_gate_cmd)
python data/recording/record_utils/record_dagger.py
```

### Operate Cockpit & Shared Conditions (`http://127.0.0.1:8790`)

The unified **Operate** cockpit combines rollout evaluation, model deployment, teleop demo recording, HG-DAgger recording, and labeling in one UI (`ui/deploy/server.py`, shared store in `data/recording/record_utils/episode_store.py`):

```bash
./scripts/workbench.sh              # live ROS2 hardware / ros2_dev stack
./scripts/workbench.sh --mock       # UI simulator mode (ui/deploy/mock_dagger.py)
```

- **Shared Conditions (`/rollout_condition` + `ConditionBar`):** Box height (`mitte` / `oben` / `unten`), part (`a_saeule` / `b_saeule` / `heckleuchte` + custom parts), slot position (`P1`–`P5`), foil layer (`L1`–`L3`), and notes are persisted centrally and consumed across **Eval & Gate**, **Record Demos**, **HG-DAgger**, and **Labeling**.
- **Record Demos (`Record Demos` tab):** Set target collection and conditions above the recorder, launch mock/hardware `record.py`, and record Vive-triggered demos writing `meta.json`, `labels.json`, and `preview_start.jpg` / `preview_end.jpg`.
- **Labeling (`Labeling` tab → `Demos & HG-DAgger Episodes` & `Rollout Eval`):** Filter collections (`All`, `HG-DAgger`, `Incomplete`, `Success`, `Failed`), inspect start/end frames and intervention counts, relabel episodes, or grade hardware rollouts (`S`/`P`/`F`/`V`).

> *Legacy standalone Record Dashboard fallback on `:8792`:* `./scripts/record_dashboard.sh` (`ui/record/server.py`).

### Post-processing & Extraction

Clean unwanted takes, extract synchronized point clouds / proprioception / wrist RGB (with automatic `PAUSED` filtering and `intervention.npy` export for HG-DAgger SVO2 takes), then build datasets:

```bash
python data/recording/record_utils/clean_episodes.py
python data/recording/record_extractor/extract_episodes.py
```

### Building configured datasets

```bash
python data/datasets/dataset_builder/cli.py --config box_opening_baseline.yaml
python data/datasets/dataset_builder/cli.py --config foil_lifting.yaml
```

### Inspecting data

```bash
# Single point-cloud frame
python data/recording/record_utils/visualize/visualize_pointcloud.py \
  --path /ros2_ws/data/episodes/foil_lifting_collection/episode_001_success/point_cloud/frame_0001.npy

# A LeRobot dataset episode
lerobot-dataset-viz --repo-id Marco2929/box_opening_baseline --episode-index 0 \
  --root /root/.cache/huggingface/lerobot/Marco2929/box_opening_baseline --mode local

# Interactive progress label viewer (with camera feeds and grasp signals)
python data/recording/record_utils/label_viewer.py --review
python data/recording/record_utils/label_viewer.py --only folien_unten_b_sauele/episode_041_success
```

*Controls:* `Arrow keys` (frame +/-1), `Shift + Arrows` (+/-10), `a`/`d` (next/previous event), `n`/`p` (episode), `q` (quit).

---

## 6. Training

### Multi-GPU Training Queue & Night-Window Dispatcher (Standard)

All multi-run training campaigns are managed by the always-on Multi-GPU Queue (`ops/gpu_queue/gpu_queue.py` + `ops/gpu_queue/gpu_queue.yaml`), which runs permanently as a `systemd --user` background service (`gpu-queue.service`):

- **Local GPU (`local_pc`):** Dispatches inside the `ros2_dev` Docker container **24/7 (`schedule: "always"`)** whenever free VRAM and GPU utilization thresholds are met.
- **Remote colleague GPUs (e.g. `monty`):** Dispatches over SSH **only during the night window (`schedule: "18:00-05:00"`) and on weekends**, after verifying via `nvidia-smi` that no one else is using the GPU. Automatically syncs code and missing `.zarr` datasets before training and pulls finished checkpoints back to `data/training/models/` via `rsync`.

```bash
# Live status of all GPUs, time windows, and queued/running jobs
python3 ops/gpu_queue/gpu_queue.py status   # or python3 scripts/gpu_queue.py status

# Enqueue a new training run (picked up automatically within 30s)
python3 ops/gpu_queue/gpu_queue.py add \
  --id 0031_my_experiment \
  --alg ablation/abl_rel_wrist_height_delta_to4 \
  --task ablation/abl_rel_wrist_height_delta_to4 \
  --dataset foil_lifting_box_recorded_action.zarr \
  --extra-args "policy.state_history=true"

# Reset a job (or 'all') back to pending
python3 ops/gpu_queue/gpu_queue.py reset 0031_my_experiment

# Manage the always-on background service
systemctl --user status gpu-queue.service
systemctl --user restart gpu-queue.service
```

To add another remote GPU machine, copy the `monty` worker block in [`ops/gpu_queue/gpu_queue.yaml`](ops/gpu_queue/gpu_queue.yaml) and set `target: <ssh-host>`.

### Single manual ManiFlow policy run

For a single manual run outside the queue, start it inside a tmux session and detach with
`Ctrl+b d`:

```bash
tmux new -s training
bash scripts/train_policy.sh maniflow_multimodal_policy foil_lifting_wrist 0112 0 0
```

Reattach later with:

```bash
tmux attach -t training
```

### Evaluating checkpoints

The run ranks checkpoints by `val_loss` (flow/velocity loss), which does not
necessarily match the action error after the full ODE rollout. This script
computes the action MSE on held-out episodes for every saved checkpoint and
prints the best one:

```bash
python third_party/ManiFlow_Policy/ManiFlow/scripts/sweep_checkpoints.py \
  --ckpt-dir /ros2_ws/data/outputs/<run>/checkpoints --n-batches 5
```

### Progress estimation head (DINOv3)

Trained completely independently of the policy on offline cached DINOv3 wrist features.

#### 1. Generate or update progress labels (optional)

```bash
python third_party/ManiFlow_Policy/ManiFlow/scripts/generate_progress_labels.py \
  --zarr_path /ros2_ws/data/zarr_datasets/foil_lifting_baseline_cleaned.zarr
```

#### 2. Cache raw DINOv3 wrist patch tokens (one-time offline run)

```bash
python third_party/ManiFlow_Policy/ManiFlow/scripts/cache_wrist_dinov3.py \
  --zarr_path /ros2_ws/data/zarr_datasets/foil_lifting_baseline_cleaned.zarr \
  --key_out wrist_dinov3_tokens \
  --batch_size 64
```

#### 3. Train the progress head

```bash
python third_party/ManiFlow_Policy/ManiFlow/scripts/train_progress_head.py \
  --zarr_path /ros2_ws/data/zarr_datasets/foil_lifting_baseline_cleaned.zarr \
  --token_key wrist_dinov3_tokens \
  --save_dir checkpoints/progress_head \
  --epochs 30 --lr 1e-3
```

Generates `best_progress_head.pt` and `val_predictions.png` in `--save_dir`.

#### 4. Configure policy & deploy

Deploy with progress monitoring / threshold:

```bash
python third_party/ManiFlow_Policy/ManiFlow/deploy.py \
  --use-progress \
  --progress-head data/training/models/progress_heads/prg_0008_mt_sqrt_inv/best_progress_head.pt \
  --progress-threshold 0.80
```

#### 5. Progress Head Ablations & Recommended Champion

A 9-model ablation study evaluated architectures and loss weighting schemes on 194 validation episodes (67,939 frames):
- **Architekturen:** Multi-Task (`mt`, Regression + Grasp-State), Classification-Only (`cls`, 4 Grasp-States), Regression-Only (`reg`, Progress $[0..1]$).
- **Class Weightings:** Baseline (ungewichtet), Inverse Frequency (`inv_freq`), Square-Root Inverse Frequency (`sqrt_inv`), Mission-Prioritized (`prioritized`).
- **Definitiver Sieger für Deployment:** [`prg_0008_mt_sqrt_inv`](data/training/models/progress_heads/prg_0008_mt_sqrt_inv/best_progress_head.pt) mit **99,48% End-of-Run-Genauigkeit** (26/27 Rollouts, 167/167 Demos) und synchronem kontinuierlichem Fortschritt $[0..1]$.
- **Spezialist für schnellen Micro-Slip-Reflex:** [`prg_0011_cls_sqrt_inv`](data/training/models/progress_heads/prg_0011_cls_sqrt_inv/best_progress_head.pt) mit 43,05% Recall auf kurzen menschlichen Rutschern ($8,7\times$ Steigerung).
- **Rerun-Visualisierung (sauber getrennte 4-Panel Zeitreihen):**
  ```bash
  rerun data/outputs/rerun/test_demos_progress_ablation.rrd
  ```
  *Details siehe [`docs/experiments.md`](docs/experiments.md#experiment-6-progress-head-architektur--class-weighting-ablation-prg_0004prg_0012) und den [Untersuchungsbericht](data/rollouts/analysis/investigations/progress_head_ablation/progress_head_ablation_and_outcome_analysis.md).*



---

## 7. Deployment

### Launching the stack

Four terminals, in this order:

| Terminal | Purpose | Command |
|---|---|---|
| 1 | Robot hardware | `ros2 launch il_main ur_tesollo_cartesian.launch.py` |
| 2 | ZED camera | `ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2i` |
| 3 | Control node | `ros2 run il_main cartesian_inference_control` |
| 4 | Policy inference | `python third_party/ManiFlow_Policy/ManiFlow/deploy.py` |
| 5 | Temperature watchdog | `bash src/senseglove/guard/run_watchdog.sh --table` |

The control node starts inactive: the policy runs inference continuously, but no
motion is executed until the policy gate is opened.

### Operate (Deploy, Gate, Record, HG-DAgger & Labeling)

This is the default workflow for hardware runs without switching between terminals. Launch Operate (after bringing up the robot drivers and cameras) and open `http://127.0.0.1:8790`:

```bash
./scripts/workbench.sh              # live hardware stack
./scripts/workbench.sh --mock       # UI simulator (Mock DAgger & Mock Policy/Record)
```

- **Deploy & Models:** Select curated presets from [`ui/deploy/checkpoints.yaml`](ui/deploy/checkpoints.yaml) or any run under `data/training/models/` (and pin new ones), then start/stop `deploy_relative.py` / `deploy.py`, Progress Head (`--enable-stop`), and `log_rollout.py` with live logs.
- **Eval & Gate:** View Regression/Classifier heads, EE pose (`TF` + target Z), and wrist/front camera streams; trigger start-pose gated rollouts (`P1..P5`, `unten`/`mitte`/`oben`, part, `L1`–`L3`, notes) and `STOP GATE (ESC)`. `log_rollout.py` stays running across rollouts and only restarts automatically when export parameters change.
- **Record Demos & HG-DAgger:** Both recording workflows share the structured condition preset above the workflow controls. In **HG-DAgger**, pick `1. Scene Condition & Collection` first, then follow the horizontal **`2. HG-DAgger Workflow Tree`** (`Setup`: `1. Approach Start` / `2. Start Policy` / `▶ Approach & Start` → `Intervention Loop`: `POLICY ⇄ PAUSED ⇄ TELEOP`, where `PAUSED ⇄ TELEOP` is driven physically via Vive Tracker Btn 3 and UI supports `⏸ Pause` / `▶ Resume` plus `⚡ Mock Vive` in mock mode → `Finish & Save`: `✓ Success` / `✕ Failed` / `Discard Episode`).
- **Labeling:** Switch between `Rollout Eval` (grades hardware rollouts under `data/rollouts/runs/`, writes `outcome.json`, and updates `results.jsonl`, `index.csv`, and `REPORT.md`) and `Demos & HG-DAgger Episodes` (inspects start/end frames, HG-DAgger intervention counts, and edits `labels.json` / success status).

### Standalone control

Without the DAgger recorder, the gate is toggled manually:

```bash
# Start moving
ros2 topic pub --once /policy_gate std_msgs/msg/Bool "{data: true}"

# Stop moving
ros2 topic pub --once /policy_gate std_msgs/msg/Bool "{data: false}"
```

### HG-DAgger recording mode

`record_dagger.py` drives the rollout start-pose gate (`/rollout_gate_cmd` `goto` / `start`, opening all 20 hand joints to `0.0`), manages `/controller_manager/switch_controller` cleanly between `cartesian_motion_controller` and `forward_position_controller`, listens to Vive Tracker Button 3 (`POLICY → PAUSED` and `PAUSED ⇄ TELEOP`), records ZED SVO2 + wrist ROS 2 bag, and stamps structured condition labels into `meta.json` / `labels.json`:

```bash
python data/recording/record_utils/record_dagger.py
```

---

## 8. Rollout logging and analysis

### Recording a rollout

Start the logger **before** opening the policy gate: `ros2 topic pub --once`
is volatile, so a subscriber that joins afterwards never sees the message.

```bash
python data/rollouts/tools/log_rollout.py \
  --ckpt  "epoch=0040-val_action_mse=0.022836" \
  --label "foil_lifting_relative_e40" \
  --run-dir /ros2_ws/data/training/outputs/foil_lifting_relative-maniflow_multimodal_policy-0112_seed0 \
  --inference-steps 10 \
  --notes "Palette Nominalhoehe"
```

`log_rollout.py` subscribes to `/rollout_gate_cmd` and latched `/rollout_condition`, writing structured fields (`start_mode`, `start_position`, `start_height`, `part`, `foil_layer`, `scene`, `plan_code`) into each rollout's `meta.json` automatically alongside `--notes`.

Each gate open/close pair writes one `rollout_NNN/` directory. `Ctrl-C` closes
a rollout that is still open.

```bash
# Approach start pose & open hand to [0.0]*20, then immediately open policy gate
./data/rollouts/tools/rollout_gate.sh start P1 --height unten

# Approach start pose & open hand to [0.0]*20, then hold ready (gate stays closed)
./data/rollouts/tools/rollout_gate.sh goto P1 --height unten

# Stop rollout: deactivates policy and holds pose (or press [ENTER] in gate terminal)
./data/rollouts/tools/rollout_gate.sh stop

# Direct gate toggle (manual fallback):
# ros2 topic pub --once /policy_gate std_msgs/msg/Bool "{data: true}"
# ros2 topic pub --once /policy_gate std_msgs/msg/Bool "{data: false}"
```

### Labeling success and behaviour

To label success and qualitative behaviour (propagating structured condition fields from `meta.json` into `outcome.json`, auto-tags, and `index.csv`):

```bash
python3 data/rollouts/tools/annotate_rollouts.py --ckpt "foil_lifting_relative_e40"
```

### Analysing rollouts

Note the interpreter: the logger needs `rclpy` (system `python`), the viewer
needs `plotly`/`rerun` (venv only).

```bash
python data/rollouts/tools/rollout_viz.py table              # per-rollout numbers + aggregates
python data/rollouts/tools/rollout_viz.py dash               # -> analysis/reports/<ckpt>.html, opens via file://
python data/rollouts/tools/rollout_viz.py filters 10         # what the executor's filters cost
python data/rollouts/tools/rollout_viz.py rerun 10 --save analysis/reports/r010.rrd
```

`dash` compares all rollouts (scatter / single rollout / sortable table),
`rerun` is for understanding one: 3D path, point cloud and all time series on
one timeline. Rerun runs headless here, so write an `.rrd` and open it on the
host with `rerun data/rollouts/analysis/reports/r010.rrd`.

Rollouts can be named `rollout_010`, `010` or `10`; without a name the last
one is used. Add `--video` to overlay the wrist camera (off by default - the
bags are ~1 GB each; `--max-frames`, default 200, spreads frames over the
run). Generated files land in `analysis/reports/` and are gitignored.

`rerun` also plots the **pinch width** (thumb tip to index tip, mm) via URDF
forward kinematics, because the closure metric sums joint angles and a sum is
not a grasp width: a curled fingertip and a flat finger can sum alike while
gripping very differently. The URDF is found automatically (installed share
dir or source checkout); override with `--urdf` / `$DG5F_URDF`, or skip the
kinematics with `--no-pinch`.

```bash
rerun - < data/rollouts/analysis/reports/r010.rrd
```

### Behavior Graphs (Rollout Failure & Flywheel Analysis)

Both `deploy.py` and `deploy_relative.py` automatically publish internal DiTX embeddings (`dit_last_hidden`, `cond_context`, `state_cond`) on `/policy_embedding` after each action chunk (disable via `--no-publish-embeddings`), and `log_rollout.py` records them into each rollout's `embeddings.npz`.

To export a rollout group into the canonical Behavior Graphs layout (`data/rollouts/behavior_graphs/`), build a graph, and explore it interactively:

```bash
# Export rollouts (state, actions, wrist MP4s, and online DiTX embeddings if present) + build graph
third_party/behavior_graphs/.venv/bin/python data/rollouts/tools/export_behavior_graph.py \
  --group foil_lifting_relative_e40 --build --k 8

# Launch the interactive Behavior Graphs Streamlit viewer (http://127.0.0.1:8793)
./scripts/behavior_graphs.sh
```

The same build and viewer controls are also available directly inside the **Operate** cockpit (`http://127.0.0.1:8790` → **Behavior Graphs** tab). For legacy rollouts without online embeddings, `--feature-mode auto` automatically uses frozen **DINOv3** (`vit_small_patch16_dinov3.lvd1689m`, 2×2 patch grid, same backbone as ManiFlow) if `torch` + `timm` are installed in `third_party/behavior_graphs/.venv`, or falls back to `state_action`.

---

## 9. Documentation and Experiments

- **Experiment Overview & Roadmap:** [`docs/experiments.md`](docs/experiments.md) (covers Baseline, Multi-Modal Ablations, Progress Heads, Pre-Training, Hardware-Rollouts).
- **Real-Robot Rollout Matrix & Evaluation Protocol:** [`docs/rollouts.md`](docs/rollouts.md) (hardware rollout tracking, protocol, metrics, and criteria).
- **FlowDAgger (Latent-Space HG-DAgger Adaptation):** [`docs/flowdagger.md`](docs/flowdagger.md) (Action Inversion, offline adaptation on HG-DAgger episodes, comparison vs. weight-space HG-DAgger, and `ManiFlow` specifics).
