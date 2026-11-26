# Inverse-Controller Action Reconstruction (`inv_ctrl`)

## Problem: Teleop vs. Deploy Controller Mismatch

The existing 306 demonstrations were teleoperated through **MoveIt Servo** (`/servo_node/delta_twist_cmds`), which exhibited a low effective closed-loop tracking gain ($k_{\text{teleop}} \approx 0.40\,\text{s}^{-1}$, largely due to `low_latency_mode: true` with `publish_period: 0.004` against a 100 Hz publisher plus Butterworth smoothing and singularity damping). As a result, the operator had to pull raw pose targets (`action`) ~22 cm ahead of the actual TCP during descent.

When replaying a policy trained on those raw Servo targets through the stiffer **FZI `cartesian_motion_controller`** ($k_{\text{deploy}} \approx 1.50\,\text{s}^{-1}$, ~3.7× faster), the arm overshoots downward by ~4 cm. Conversely, training on measured `next_state` ($p_{t+1}$) provides only a ~3.5 mm lead at 20 Hz, which severely under-drives a proportional Cartesian tracker and introduces tracking lag and start-stop behavior.

---

## 1. Empirical Closed-Loop Identification

From logged rollouts of the FZI `cartesian_motion_controller` (`pd_gains`: translation `p = 2.0`, rotation `p = 0.5`, `solver.iterations = 10`, `error_scale = 1.0`), the closed-loop TCP behaves closely like a decoupled first-order lag:

$$\dot{p}(t) \approx k_{\text{trans}}\,\big(p_{\text{cmd}}(t) - p(t)\big), \qquad \omega(t) \approx k_{\text{rot}}\,\operatorname{Log}\!\big(R_{\text{cmd}}(t)\,R(t)^\top\big)$$

Measured median closed-loop gains across real rollouts:

| Axis / Channel | Measured Gain | Spread (p25 – p75) | Value Used |
|---|---:|---:|---:|
| Translation $x$ | $1.47\,\text{s}^{-1}$ | $1.27 - 1.79\,\text{s}^{-1}$ | $k_{\text{trans}} = 1.50\,\text{s}^{-1}$ |
| Translation $y$ | $1.53\,\text{s}^{-1}$ | $1.45 - 1.59\,\text{s}^{-1}$ | $k_{\text{trans}} = 1.50\,\text{s}^{-1}$ |
| Translation $z$ | $1.49\,\text{s}^{-1}$ | $1.39 - 1.66\,\text{s}^{-1}$ | $k_{\text{trans}} = 1.50\,\text{s}^{-1}$ |
| Rotation $SO(3)$ | $0.52\,\text{s}^{-1}$ | $0.48 - 0.58\,\text{s}^{-1}$ | $k_{\text{rot}} = 0.52\,\text{s}^{-1}$ |

---

## 2. Feedforward / Inverse-Model Action Reconstruction

Instead of using the Servo-distorted teleop setpoints, we reconstruct per episode (at $f_s = 20\,\text{Hz}$, $\Delta t = 0.05\,\text{s}$) the pose reference $T_{\text{cmd}}(t)$ that the deploy controller *would have required* to track the measured physical TCP trajectory $(p(t), R(t))$:

1. **Quaternion continuity:** Enforce hemisphere sign continuity ($q_i \cdot q_{i-1} \ge 0$) within each episode.
2. **Zero-phase velocity estimation:**
   - Linear velocity $\dot{p}(t)$ via a Savitzky–Golay derivative filter (`window_length = 7` $\equiv 350\,\text{ms}$, `polyorder = 2`, `deriv = 1`) to avoid noise amplification and phase lag.
   - Spatial angular velocity $\omega(t)$ via central differences on $SO(3)$, $\omega_i = \operatorname{Log}(R_{i+1} R_{i-1}^\top) / (2\Delta t)$, smoothed with the same Savitzky–Golay filter (`window_length = 7`, `polyorder = 2`).
3. **Closed-loop inversion with outlier norm clamps:**

$$p_{\text{cmd}}(t) = p(t) + \operatorname{clip}\!\left(\frac{\dot{p}(t)}{k_{\text{trans}}},\; 0.12\,\text{m}\right)$$

$$R_{\text{cmd}}(t) = \operatorname{Exp}\!\left(\operatorname{clip}\!\left(\frac{\omega(t)}{k_{\text{rot}}},\; 0.35\,\text{rad}\right)\right) R(t)$$

4. **Hand joints (`7:15`):** Kept as original recorded joint commands (`hand_action`), because finger position error under an effort-based PD controller encodes intentional grasping force (deployed with matching teleop hand gain `p = 1.5`).

---

## 3. Dataset Comparison (`action_z - state_z` across 306 Episodes)

| Regime | `next_state` ($p_{t+1}$) | Raw `recorded` (MoveIt Servo, $k=0.40$) | **`inv_ctrl` (FZI Cartesian, $k=1.50$)** |
|---|---:|---:|---:|
| Standstill / grasp (`<10 mm/s`) | `+0.2 mm` | `-108.5 mm` | **`-4.8 mm`** |
| Moving down (`>40 mm/s`) | `-3.5 mm` | `-219.3 mm` | **`-59.5 mm`** |
| Moving up (`>40 mm/s`) | `+3.5 mm` | `+336.8 mm` | **`+65.9 mm`** |
| Median `min(action_z) - min(state_z)` | `0.0 mm` | `-122.4 mm` | **`-17.6 mm`** |

---

## 4. Compatibility & Limitations

- **Combining old and new demos:** Reconstructed arm actions from legacy MoveIt Servo demos live in the same command space as direct `/target_frame` recordings from `teleop_ur_cartesian` (provided both teleop and deploy use identical `pd_gains`), allowing old and new demonstrations to be combined in a single dataset.
- **Free-space kinematic assumption:** Inverting $\dot{p}$ cannot reconstruct steady-state contact forces where $\dot{p} = 0$. This is desirable for the arm in this task (avoiding downward pressing into the box), whereas the hand retains raw recorded joint commands to preserve pinch force.
- **Gain coupling:** Reconstructed targets are tied to the identified deploy gains ($k_{\text{trans}} = 1.50\,\text{s}^{-1}$, $k_{\text{rot}} = 0.52\,\text{s}^{-1}$). Changing `cartesian_motion_controller` gains requires re-scaling $k$ accordingly (or recording directly with matched teleop/deploy gains).
