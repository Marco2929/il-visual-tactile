#!/usr/bin/env python3
"""Closed-loop DRTC/RTC + FZI cartesian_motion_controller deployment simulator.

Uses the production `RTCProcessor.guide()` from ManiFlow together with faithful
copies of `ActionSchedule`, `ButterworthLowPass`, `JacobsonKarels`, and
`Cooldown` against a 500 Hz first-order FZI plant calibrated to measured
hardware rollouts (k_ctrl = 1.5 1/s at p=2.0, iterations=10).

Run inside ros2_dev:
    /ros2_ws/venv/bin/python /ros2_ws/data/rollouts/analysis/investigations/rtc_fzi_sim/simulate_deployment_loop.py
"""

import math
import sys
import numpy as np
import torch

sys.path.insert(0, "/ros2_ws/third_party/ManiFlow_Policy/ManiFlow")
from rtc_utils import RTCProcessor


# Exact copies of pure-Python helpers from control_ur_inspire_cartesian.py & deploy.py
def _butter2_lowpass_coeffs(cutoff_hz: float, sample_hz: float):
    k = math.tan(math.pi * cutoff_hz / sample_hz)
    k2 = k * k
    sqrt2 = math.sqrt(2.0)
    a0 = 1.0 + sqrt2 * k + k2
    return (k2 / a0, 2.0 * k2 / a0, k2 / a0), (
        (2.0 * (k2 - 1.0)) / a0,
        (1.0 - sqrt2 * k + k2) / a0,
    )


class ButterworthLowPass:
    def __init__(self, cutoff_hz: float, sample_hz: float):
        (self._b0, self._b1, self._b2), (self._a1, self._a2) = _butter2_lowpass_coeffs(
            cutoff_hz, sample_hz
        )
        self._x1 = self._x2 = self._y1 = self._y2 = None

    def filter(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).ravel()
        if self._x1 is None:
            self._x1 = x.copy()
            self._x2 = x.copy()
            self._y1 = x.copy()
            self._y2 = x.copy()
            return x.copy()
        y = (
            self._b0 * x
            + self._b1 * self._x1
            + self._b2 * self._x2
            - self._a1 * self._y1
            - self._a2 * self._y2
        )
        self._x2 = self._x1
        self._x1 = x.copy()
        self._y2 = self._y1
        self._y1 = y.copy()
        return y


class ActionSchedule:
    def __init__(self, maxlen: int = 200):
        self._data = {}
        self._cursor = 0
        self._maxlen = maxlen

    def merge_chunk(self, actions: np.ndarray, timestamp: float, anchor_step=None) -> int:
        if anchor_step is None:
            anchor_step = self._cursor
        installed = 0
        for i, action in enumerate(actions):
            step = anchor_step + i
            if step < self._cursor:
                continue
            existing = self._data.get(step)
            if existing is None or timestamp > existing[0]:
                self._data[step] = (timestamp, action.copy())
                installed += 1
        return installed

    def pop_next(self):
        entry = self._data.pop(self._cursor, None)
        if entry is not None:
            self._cursor += 1
            return entry[1]
        return None

    def queue_depth(self) -> int:
        return sum(1 for s in self._data if s >= self._cursor)

    def cursor(self) -> int:
        return self._cursor


class JacobsonKarels:
    def __init__(self, alpha=1 / 8, beta=1 / 4, k=1.5):
        self.alpha = alpha
        self.beta = beta
        self.k = k
        self._srtt = 0.0
        self._rttvar = 0.0
        self._initialized = False

    def observe(self, sample_s: float):
        if not self._initialized:
            sample_s = min(sample_s, 1.0)
            self._srtt = sample_s
            self._rttvar = sample_s / 2
            self._initialized = True
            return
        err = sample_s - self._srtt
        self._srtt += self.alpha * err
        self._rttvar += self.beta * (abs(err) - self._rttvar)

    @property
    def estimate_s(self) -> float:
        return (self._srtt + self.k * self._rttvar) if self._initialized else 0.0

    def estimate_steps(self, control_period_s: float) -> int:
        return max(0, math.ceil(self.estimate_s / control_period_s))


class Cooldown:
    def __init__(self, epsilon: int = 2):
        self._n = 0
        self._epsilon = max(1, int(epsilon))

    def arm(self, latency_steps: int = 0):
        self._n = max(1, int(latency_steps) + self._epsilon)

    def tick(self):
        if self._n > 0:
            self._n -= 1

    def ready(self) -> bool:
        return self._n == 0


def rtc_denoise_mock(target_pred, prev_leftover, rtc, rtc_delay, n_steps=10):
    T = len(target_pred)
    x1_true = torch.tensor(target_pred, dtype=torch.float32).view(1, T, 1)
    x = torch.zeros(1, T, 1)
    dt = 1.0 / n_steps
    prev_t = None
    if prev_leftover is not None and len(prev_leftover) > 0:
        prev_t = torch.tensor(prev_leftover, dtype=torch.float32).view(1, len(prev_leftover), 1)
    for i in range(n_steps):
        ti = i / n_steps

        def v_fn(x_in, _ti=ti):
            return (x1_true - x_in) / max(1.0 - _ti, 1e-6)

        if rtc is not None and prev_t is not None:
            pred_v = rtc.guide(x, ti, v_fn, prev_t, rtc_delay)
        else:
            pred_v = v_fn(x)
        x = x + pred_v * dt
    return x[0, :, 0].numpy()


# Steady-state constant-velocity ramp matching dataset median (90 mm/s = 4.5 mm/step @ 20 Hz)
V_DEMO_STEP = 0.0045


def sim_ramp(
    name,
    train_k=1,
    readout_shift=0,
    use_rtc=True,
    fix_rtc_slice=False,
    fix_anchor=False,
    adjust_rtc_for_shift=False,
    rel_off_by_one=False,
    k_ctrl=1.5,
    infer_time_s=0.22,
    min_eh=20,
    rtc_eh=18,
    n_obs=2,
    n_action=32,
    horizon=64,
    sim_steps=200,
):
    dt = 0.05
    substeps = 25  # 500 Hz FZI controller substeps per 20 Hz executor tick
    dt_sub = dt / substeps
    sched = ActionSchedule(maxlen=200)
    smoother = ButterworthLowPass(cutoff_hz=8.0, sample_hz=20.0)
    rtc = (
        RTCProcessor(
            execution_horizon=rtc_eh + (readout_shift if adjust_rtc_for_shift else 0),
            max_guidance_weight=5.0,
            prefix_attention_schedule="exp",
        )
        if use_rtc
        else None
    )
    lat = JacobsonKarels()
    cd = Cooldown(epsilon=2)

    z_actual = 1.0
    z_target = 1.0
    pub_depth = 0
    pub_cursor = 0
    infer_busy = False
    infer_finish_step = -1
    infer_obs_z = z_actual
    infer_obs_cursor = 0
    prev_pred = None
    prev_obs_cursor = None
    prev_chunk_pub = None
    prev_anchor_pub = None

    actual_hist = []
    target_hist = []
    seam_proj = []
    lead_pre = []
    lead_post = []
    strides = []
    chunk_lens = []
    depths_min = 999

    infer_steps_real = max(1, int(round(infer_time_s / dt)))

    for step in range(sim_steps):
        if step % 2 == 0:
            pub_depth = sched.queue_depth()
            pub_cursor = sched.cursor()
        cd.tick()

        if infer_busy and step >= infer_finish_step:
            infer_busy = False
            lat.observe(infer_time_s)
            delay_steps = lat.estimate_steps(dt)
            cd.arm(delay_steps)

            idx = np.arange(horizon) - (n_obs - 1)
            raw_pred = infer_obs_z - (idx + train_k) * V_DEMO_STEP

            prev_leftover = None
            rtc_delay = 0
            if rtc is not None and prev_pred is not None:
                base_d = infer_steps_real if fix_anchor else delay_steps
                rtc_delay = base_d + (readout_shift if adjust_rtc_for_shift else 0)
                if fix_rtc_slice:
                    stride = max(0, infer_obs_cursor - prev_obs_cursor)
                    sl_idx = min(stride, len(prev_pred) - 1)
                    prev_leftover = prev_pred[sl_idx:]
                    rtc_delay = min(
                        rtc_delay + (n_obs - 1), rtc.execution_horizon, len(prev_pred) - 1
                    )
                else:
                    rtc_delay = min(delay_steps, rtc.execution_horizon, len(prev_pred) - 1)
                    prev_leftover = prev_pred[rtc_delay:]
                guided_pred = rtc_denoise_mock(raw_pred, prev_leftover, rtc, rtc_delay)
            else:
                guided_pred = raw_pred

            if rel_off_by_one and not fix_rtc_slice:
                prev_pred = guided_pred[n_obs - 1 : n_obs - 1 + n_action].copy()
            else:
                prev_pred = guided_pred.copy()
            prev_obs_cursor = infer_obs_cursor

            action_queue = guided_pred[n_obs - 1 : n_obs - 1 + n_action]
            if fix_anchor:
                anchor = (
                    sched.cursor()
                    if sched.queue_depth() == 0
                    else (infer_obs_cursor + infer_steps_real)
                )
                actual_elapsed = anchor - infer_obs_cursor
                cut = min(actual_elapsed + readout_shift, len(action_queue) - 1)
            else:
                anchor = pub_cursor
                cut = min(delay_steps + readout_shift, len(action_queue) - 1)
            future_actions = action_queue[cut:]
            chunk_lens.append(len(future_actions))

            if prev_chunk_pub is not None and step > 40:
                st = anchor - prev_anchor_pub
                strides.append(st)
                if 0 <= st < len(prev_chunk_pub) and len(future_actions) > 0:
                    old_z = prev_chunk_pub[st]
                    new_z = future_actions[0]
                    seam_proj.append(-(new_z - old_z) * 1000.0)
                    lead_pre.append((z_actual - old_z) * 1000.0)
                    lead_post.append((z_actual - new_z) * 1000.0)

            sched.merge_chunk(future_actions[:, None], float(step), anchor_step=anchor)
            prev_chunk_pub = future_actions.copy()
            prev_anchor_pub = anchor

        if not infer_busy:
            d_est = lat.estimate_steps(dt)
            depth_seen = sched.queue_depth() if fix_anchor else pub_depth
            if step > 20:
                depths_min = min(depths_min, sched.queue_depth())
            if depth_seen < (d_est + min_eh) and cd.ready():
                infer_busy = True
                infer_finish_step = step + infer_steps_real
                infer_obs_z = z_actual
                infer_obs_cursor = sched.cursor()

        act = sched.pop_next()
        if act is not None:
            z_target = float(smoother.filter(act)[0])

        for _ in range(substeps):
            z_actual += k_ctrl * (z_target - z_actual) * dt_sub

        actual_hist.append(z_actual)
        target_hist.append(z_target)

    a = np.array(actual_hist[60:190])
    tg = np.array(target_hist[60:190])
    va = -np.diff(a) / dt * 1000.0
    vt = -np.diff(tg) / dt * 1000.0
    lag = np.mean((a - tg) * 1000.0)
    sp = np.array(seam_proj) if seam_proj else np.array([0.0])
    lp = np.median(lead_pre) if lead_pre else 0.0
    lq = np.median(lead_post) if lead_post else 0.0
    st_med = np.median(strides) if strides else 0.0
    cl_med = np.median(chunk_lens) if chunk_lens else 0.0
    print(
        f"{name:45s} | spd={va.mean():4.1f}mm/s | CV_t={vt.std()/max(vt.mean(),1e-6):4.2f} "
        f"CV_a={va.std()/max(va.mean(),1e-6):4.2f} | lag={lag:4.1f}mm | "
        f"lead:{lp:+5.1f}->{lq:+5.1f} (seam={np.median(sp):+5.1f}mm) | "
        f"str={st_med:4.1f} len={cl_med:4.1f} minD={depths_min:2d}"
    )


def main():
    print("=== PURE STEADY-STATE DESCENT (90mm/s demo, FZI k=1.5 1/s, infer=220ms=4.4steps) ===")
    sim_ramp("1. s+1 CURRENT (buggy RTC + 10Hz anchor)",    train_k=1, use_rtc=True,  fix_rtc_slice=False, fix_anchor=False)
    sim_ramp("2. s+1 CURRENT REL (RTC=off)",               train_k=1, use_rtc=False, fix_rtc_slice=False, fix_anchor=False)
    sim_ramp("3. s+1 CURRENT REL (RTC=rebase + To-1 bug)", train_k=1, use_rtc=True,  fix_rtc_slice=False, fix_anchor=False, rel_off_by_one=True)
    sim_ramp("4. s+1 FIXED RTC + FIXED anchor",            train_k=1, use_rtc=True,  fix_rtc_slice=True,  fix_anchor=True)
    sim_ramp("5. s+1 NO RTC + FIXED anchor",               train_k=1, use_rtc=False, fix_rtc_slice=True,  fix_anchor=True)
    sim_ramp("6. s+1 SHIFT +4 NAIVE (curr code)",          train_k=1, readout_shift=4, use_rtc=True, fix_rtc_slice=False, fix_anchor=False)
    sim_ramp("7. s+1 SHIFT +4 FIXED RTC (unadj window)",   train_k=1, readout_shift=4, use_rtc=True, fix_rtc_slice=True,  fix_anchor=True, adjust_rtc_for_shift=False)
    sim_ramp("8. s+1 SHIFT +4 FIXED RTC (adj window)",     train_k=1, readout_shift=4, use_rtc=True, fix_rtc_slice=True,  fix_anchor=True, adjust_rtc_for_shift=True)
    sim_ramp("9. s+1 SHIFT +8 FIXED RTC (adj window)",     train_k=1, readout_shift=8, use_rtc=True, fix_rtc_slice=True,  fix_anchor=True, adjust_rtc_for_shift=True)
    sim_ramp("10. s+1 SHIFT +12 FIXED RTC (adj window)",   train_k=1, readout_shift=12, use_rtc=True, fix_rtc_slice=True, fix_anchor=True, adjust_rtc_for_shift=True)
    sim_ramp("11. s+4 RETRAINED | CURRENT (buggy RTC)",    train_k=4, use_rtc=True,  fix_rtc_slice=False, fix_anchor=False)
    sim_ramp("12. s+4 RETRAINED | FIXED RTC+anchor",       train_k=4, use_rtc=True,  fix_rtc_slice=True,  fix_anchor=True)
    sim_ramp("13. s+8 RETRAINED | FIXED RTC+anchor",       train_k=8, use_rtc=True,  fix_rtc_slice=True,  fix_anchor=True)
    sim_ramp("14. s+12 RETRAINED | FIXED RTC+anchor",      train_k=12, use_rtc=True, fix_rtc_slice=True,  fix_anchor=True)
    sim_ramp("15. s+14 RETRAINED (≈inv_ctrl) | FIXED RTC", train_k=14, use_rtc=True, fix_rtc_slice=True,  fix_anchor=True)
    sim_ramp("16. s+1 CURRENT, min_eh=12",                 train_k=1, use_rtc=True,  fix_rtc_slice=False, fix_anchor=False, min_eh=12)
    sim_ramp("17. s+1 FIXED RTC+anchor, min_eh=12",        train_k=1, use_rtc=True,  fix_rtc_slice=True,  fix_anchor=True,  min_eh=12)

    print("\n=== PURE STEADY-STATE DESCENT WITH HIGH-GAIN SERVO (k=6.0 1/s) ===")
    sim_ramp("M1. s+1 CURRENT (buggy RTC + 10Hz)",         train_k=1, use_rtc=True,  fix_rtc_slice=False, fix_anchor=False, k_ctrl=6.0)
    sim_ramp("M2. s+1 FIXED RTC + FIXED anchor",           train_k=1, use_rtc=True,  fix_rtc_slice=True,  fix_anchor=True,  k_ctrl=6.0)
    sim_ramp("M3. s+1 SHIFT +4 FIXED RTC (adj window)",    train_k=1, readout_shift=4, use_rtc=True, fix_rtc_slice=True, fix_anchor=True, adjust_rtc_for_shift=True, k_ctrl=6.0)
    sim_ramp("M4. s+4 RETRAINED | FIXED RTC+anchor",       train_k=4, use_rtc=True,  fix_rtc_slice=True,  fix_anchor=True,  k_ctrl=6.0)


if __name__ == "__main__":
    main()
