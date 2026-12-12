"""
pantilt_control.py - turns a ball's pixel position into pan/tilt commands.

Coordinates
  Everything is done in rig COMMAND units (-1..1), in the "world" frame: the command
  that would point the camera straight at the ball. A detection at pixel error (ex, ey)
  from the frame centre, seen while the camera pointed at (cam_pan, cam_tilt), is at

      world = cam + (ex / W) / kx ,   (ey / H) / ky

  kx, ky = how many frame-widths/heights the image shifts per command unit (signed, so
  the sign also fixes the direction). Measured by tools/stepcal.py; the defaults come
  from the firmware's travel (pan 170 deg, tilt 110 deg) and a ~60 x 36 deg webcam.

Why the world frame: when the camera turns, a still ball moves in the image. A filter in
image coordinates would read that as ball motion and fight the controller. In the world
frame a still ball stays still, so the Kalman velocity is the BALL's velocity.

Pipeline per frame
  ServoModel   estimates where the camera really pointed when the frame was captured
               (commands -> delay -> first-order lag + speed limit -> camera latency)
  WorldKalman  constant-velocity Kalman filter on the world position: smooths
               detections, coasts through missed frames, and predicts `lead_s` ahead to
               cancel camera + servo latency
  Controller   command rate = feed-forward ball velocity + PID on (aim - command),
               with deadband, rate limit, anti-windup and clamping to -1..1

Smoothness (what stops the rig jittering)
  - innovation gate: a detection that jumps far from where the Kalman expects the ball
    is ignored (one-frame false detections never move the rig); if the ball really
    moved, the filter re-locks after `gate_frames` such detections in a row
  - deadband with hysteresis: the rig stops once the ball is inside `deadband` and only
    starts again when it leaves 1.6x that, so it does not twitch on the edge
  - feed-forward is low-passed (`ff_smooth_s`) so detection noise is not fed to servos
  - the command speed is low-passed (`smooth_s`) and acceleration-limited (`max_accel`),
    so every move is an S-shaped ramp, never a jolt
"""

import json
import os
from dataclasses import asdict, dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "rig_config.json")


@dataclass
class RigParams:
    """Rig calibration and controller settings; loaded from and saved to rig_config.json."""
    # geometry (signed: run tools/stepcal.py to measure, or flip with --invert-pan/tilt)
    kx: float = 1.42          # frame widths of image shift per pan command unit
    ky: float = 1.53          # frame heights of image shift per tilt command unit
    # controller
    kp: float = 2.5           # 1/s: fraction of the pointing error corrected per second
    ki: float = 0.2           # 1/s^2
    kd: float = 0.05          # s
    ff_gain: float = 1.0      # feed-forward of the aim point's velocity (0 = off)
    deadband: float = 0.03    # fraction of the frame: smaller errors are left alone
    # Real rig (2026-12-01): 2.5 units/s (~210 deg/s pan) overshot; 1.0 still felt too fast.
    # 2026-12-09: the 0.5 limit was hit in 42% of the frames with a large error (run log),
    # so rig_config.json now uses 0.8 with kp 4 and lighter smoothing (synthetic replay:
    # median error 0.151 -> 0.076 of the frame on a slow figure-8).
    max_rate: float = 0.5     # command units per second (top speed; 0.5 = ~42 deg/s pan)
    max_accel: float = 2.0    # command units per second^2: moves ramp up/down smoothly
    # timing (also used by the servo model)
    lead_s: float = 0.12      # Kalman prediction horizon: ~ camera + servo latency
    cam_delay_s: float = 0.06  # capture-to-detection latency of the camera
    servo_tau: float = 0.08   # servo first-order time constant
    servo_speed: float = 2.5  # servo top speed, command units per second
    # Kalman (in pixels of a 640-wide frame, converted internally)
    kf_meas_px: float = 6.0
    kf_accel_px: float = 2500.0
    gate_sigma: float = 6.0   # detections further than this many std devs are outliers
    gate_frames: float = 2    # ...unless this many arrive in a row (the ball really moved)
    coast_s: float = 0.0      # gaps up to this long: keep following the prediction
                              # (0 = stop at the last measured aim). Synthetic tests: helped
                              # the soccer ball a little, but lost a fast ping pong ball - off.
    # smoothing
    smooth_s: float = 0.10    # low-pass on the command speed (s); 0 = off
    ff_smooth_s: float = 0.12  # low-pass on the feed-forward velocity (s)
    lost_hold_s: float = 0.0  # >0: after this long without a target, glide back to home
    # Home = where the rig starts, where 'c' sends it and where it glides back to. On the
    # lab rig 0 0 points steeply at the ceiling (panning there mostly spins the image), so
    # home is set to look towards the user instead (key 'h' in the tracker stores it).
    home_pan: float = 0.0
    home_tilt: float = 0.0

    def save(self, path=CONFIG_PATH):
        """Write the current settings to rig_config.json (key 'w' in the tracker)."""
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path=CONFIG_PATH):
        """Load the settings, starting from the defaults; unknown keys in the file are ignored."""
        p = cls()
        if os.path.exists(path):
            with open(path) as f:
                for k, v in json.load(f).items():
                    if hasattr(p, k):
                        setattr(p, k, float(v))
        return p


# --------------------------------------------------------------------------- #
class ServoModel:
    """Where is the camera actually pointing? Simulates the servos from our own commands."""

    def __init__(self, p: RigParams):
        """Start the servo model at rest at (0, 0)."""
        self.p = p
        self.t = 0.0
        self.pos = np.zeros(2)
        self.hist = [(0.0, 0.0, 0.0)]       # (t, pan, tilt) of the simulated position

    def step(self, cmd, dt):
        """Advance the simulated servo position by dt towards the command (first-order lag + speed limit)."""
        self.t += dt
        step = (np.asarray(cmd) - self.pos) * (1 - np.exp(-dt / max(self.p.servo_tau, 1e-3)))
        lim = self.p.servo_speed * dt
        self.pos = self.pos + np.clip(step, -lim, lim)
        self.hist.append((self.t, *self.pos))
        if len(self.hist) > 300:
            self.hist = self.hist[-300:]

    def pointing_at_capture(self):
        """Simulated servo position `cam_delay_s` ago = where the current frame was taken."""
        target_t = self.t - self.p.cam_delay_s
        for t, a, b in reversed(self.hist):
            if t <= target_t:
                return np.array([a, b])
        return np.array(self.hist[0][1:])

    def reset(self, cmd=(0.0, 0.0)):
        """Put the simulated servos at a known position (start-up, centring)."""
        self.pos = np.asarray(cmd, float)
        self.hist = [(self.t, *self.pos)]


# --------------------------------------------------------------------------- #
class WorldKalman:
    """Constant-velocity Kalman filter, state [x, y, vx, vy] in world command units."""

    def __init__(self, max_missed_s=0.3):
        """World-frame Kalman filter; drops the track after max_missed_s seconds without a detection."""
        self.max_missed_s = max_missed_s
        self.gate_sigma = 6.0
        self.gate_frames = 2
        self.reset()

    def reset(self):
        """Forget the current track (new target or object switched)."""
        self.x = None
        self.P = None
        self.missed_s = 0.0
        self.rejected = 0

    @property
    def active(self):
        """True while a track exists."""
        return self.x is not None

    def step(self, z, dt, meas_std, accel_std):
        """z = measured (x, y) or None. Returns 'measured' / 'predicted' / 'lost'."""
        if self.x is None:
            if z is None:
                return "lost"
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            self.P = np.diag([meas_std[0] ** 2, meas_std[1] ** 2, 1.0, 1.0])
            self.missed_s = 0.0
            return "measured"
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        a, b, c = dt ** 4 / 4, dt ** 3 / 2, dt ** 2
        Q = accel_std[0] ** 2 * np.array([[a, 0, b, 0], [0, 0, 0, 0], [b, 0, c, 0], [0, 0, 0, 0]]) + \
            accel_std[1] ** 2 * np.array([[0, 0, 0, 0], [0, a, 0, b], [0, 0, 0, 0], [0, b, 0, c]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        if z is None:
            self.missed_s += dt
            if self.missed_s > self.max_missed_s:
                self.reset()
                return "lost"
            return "predicted"
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.diag([meas_std[0] ** 2, meas_std[1] ** 2])
        y = np.asarray(z) - H @ self.x
        S = H @ self.P @ H.T + R
        Si = np.linalg.inv(S)
        # Innovation gate (Mahalanobis distance): a detection far from the prediction is
        # treated as a miss. Several in a row means the ball really jumped: re-lock on it.
        if self.gate_sigma > 0 and float(y @ Si @ y) > self.gate_sigma ** 2:
            self.rejected += 1
            if self.rejected >= self.gate_frames:
                self.reset()
                return self.step(z, dt, meas_std, accel_std)
            self.missed_s += dt
            if self.missed_s > self.max_missed_s:
                self.reset()
                return "lost"
            return "predicted"
        self.rejected = 0
        K = self.P @ H.T @ Si
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        self.missed_s = 0.0
        return "measured"

    def position(self):
        """Filtered position (pan, tilt) in command units."""
        return self.x[:2].copy()

    def velocity(self):
        """Filtered velocity (pan, tilt) in command units per second."""
        return self.x[2:].copy()


# --------------------------------------------------------------------------- #
class PanTiltController:
    """
    Produces the absolute command for the rig each frame.

      e     = aim - cmd                     (pointing error, command units)
      rate  = ff_gain * d(aim)/dt + kp*e + ki*integral(e) + kd*de/dt
      cmd  += clamp(rate, +-max_rate) * dt, then clamp to -1..1

    The command moves smoothly towards the predicted ball instead of jumping to each new
    detection; feed-forward removes the lag on a steadily moving ball, the integral
    removes any remaining offset, and the deadband stops hunting around the centre.
    """

    def __init__(self, p: RigParams):
        """Start the controller at the home position with empty PID state."""
        self.p = p
        self.cmd = np.array([p.home_pan, p.home_tilt], float)
        self.integ = np.zeros(2)
        self.prev_e = None
        self.prev_aim = None
        self.aim_rate = None
        self.prev_rate = np.zeros(2)
        self.hold = np.zeros(2, bool)      # per axis: resting inside the deadband
        self.enabled = True
        self.lost_s = 0.0

    def reset(self):
        """Clear the integral, derivative and smoothing state (keeps the current command)."""
        self.integ[:] = 0
        self.prev_e = None
        self.prev_aim = None
        self.aim_rate = None
        self.prev_rate = np.zeros(2)
        self.hold = np.zeros(2, bool)

    def home(self):
        """Home position as an array (pan, tilt)."""
        return np.array([self.p.home_pan, self.p.home_tilt], float)

    def centre(self):
        """Send the command back to home and clear the controller state (key 'c')."""
        self.cmd[:] = self.home()
        self.reset()

    def update(self, aim, vel, dt):
        """aim/vel in world command units (None = no target). Returns (pan, tilt)."""
        p = self.p
        if not self.enabled:
            self.reset()
            return tuple(self.cmd)
        if aim is None:
            # No target: hold still (the link keeps re-sending the same command so the
            # servos stay locked). Optionally glide back to centre after lost_hold_s.
            self.reset()
            self.lost_s += dt
            if p.lost_hold_s > 0 and self.lost_s > p.lost_hold_s:
                self.cmd -= np.clip(self.cmd - self.home(), -0.3 * dt, 0.3 * dt)
            return tuple(self.cmd)
        self.lost_s = 0.0

        e = np.asarray(aim) - self.cmd
        # Deadband in image terms (|error| as a fraction of the frame). Only used while the
        # ball is (nearly) still: it stops the rig hunting around a resting ball. While the
        # ball moves it would leave a constant offset of one deadband width, so it's off.
        k = np.abs(np.array([p.kx, p.ky]))
        e_img = np.abs(e) * k
        speed_img = np.zeros(2) if vel is None else np.abs(np.asarray(vel)) * k   # frames/s
        # Hysteresis: enter the rest zone below `deadband`, leave it only above 1.6x, so a
        # ball sitting right on the edge doesn't make the rig start/stop every frame.
        enter = (e_img < p.deadband) & (speed_img < 0.08)
        leave = (e_img > 1.6 * p.deadband) | (speed_img > 0.15)
        self.hold = np.where(self.hold, ~leave, enter)
        inside = self.hold
        e_ctl = np.where(inside, 0.0, e)

        de = np.zeros(2) if self.prev_e is None else (e_ctl - self.prev_e) / max(dt, 1e-3)
        self.prev_e = e_ctl
        # Feed-forward = how fast the AIM point moves. That is the ball velocity plus the
        # change of the lead term (lead * acceleration) on curves; using the ball velocity
        # alone left the PID to catch up on every turn (~0.1 s of lag, measured).
        aim = np.asarray(aim, float)
        if self.prev_aim is not None and vel is not None:
            aim_rate = (aim - self.prev_aim) / max(dt, 1e-3)
            a = dt / (p.ff_smooth_s + dt)                      # low-pass: no noise to servos
            self.aim_rate = aim_rate if self.aim_rate is None else self.aim_rate + a * (aim_rate - self.aim_rate)
        else:
            self.aim_rate = None
        self.prev_aim = aim
        if self.aim_rate is not None:
            ff = p.ff_gain * self.aim_rate
        else:
            ff = p.ff_gain * (np.zeros(2) if vel is None else np.asarray(vel))
        if np.any(inside):                      # resting axis: no feed-forward creep either
            ff = np.where(inside, 0.0, ff)
        rate = ff + p.kp * e_ctl + p.ki * self.integ + p.kd * de
        rate = np.clip(rate, -p.max_rate, p.max_rate)
        # Low-pass on the speed: removes frame-to-frame wobble from detection noise.
        if p.smooth_s > 0:
            rate = self.prev_rate + (rate - self.prev_rate) * (dt / (p.smooth_s + dt))
        # Acceleration limit: the speed may only change by max_accel*dt per frame, so a
        # newly found ball far from the centre gives a smooth ramp, not a jolt.
        dv = p.max_accel * dt
        rate = np.clip(rate, self.prev_rate - dv, self.prev_rate + dv)
        self.prev_rate = rate
        new = self.cmd + rate * dt
        clamped = np.abs(new) >= 1.0
        self.cmd = np.clip(new, -1.0, 1.0)
        # Anti-windup: integrate only when not saturated and outside the deadband
        grow = ~clamped & ~inside & (np.abs(rate) < p.max_rate)
        self.integ = np.where(grow, np.clip(self.integ + e_ctl * dt, -0.2, 0.2), self.integ * 0.98)
        return tuple(self.cmd)


# --------------------------------------------------------------------------- #
class Pointing:
    """Glue: detection (pixels) -> world -> Kalman -> controller -> command."""

    def __init__(self, p: RigParams):
        """Build the full pointing chain: servo model, world Kalman filter and controller."""
        self.p = p
        self.servo = ServoModel(p)
        self.servo.reset((p.home_pan, p.home_tilt))
        self.kf = WorldKalman()
        self.kf.gate_sigma, self.kf.gate_frames = p.gate_sigma, int(p.gate_frames)
        self.ctrl = PanTiltController(p)
        self.use_kalman = True
        self.last_aim = None

    def to_world(self, px, py, w, h, cam):
        """Pixel position -> world position (command units), given where the camera pointed (cam)."""
        return np.array([cam[0] + ((px - w / 2) / w) / self.p.kx,
                         cam[1] + ((py - h / 2) / h) / self.p.ky])

    def to_image(self, world, w, h, cam):
        """World position -> pixel position in the current view (inverse of to_world)."""
        return ((world[0] - cam[0]) * self.p.kx * w + w / 2,
                (world[1] - cam[1]) * self.p.ky * h + h / 2)

    def step(self, meas_px, frame_wh, dt):
        """
        meas_px: (x, y) of the target in this frame, or None.
        Returns dict with command, status and image-space points for the overlay.
        """
        w, h = frame_wh
        p = self.p
        cam = self.servo.pointing_at_capture()
        z = None if meas_px is None else self.to_world(meas_px[0], meas_px[1], w, h, cam)
        scale = 640.0 / w                                    # Kalman noise set for 640 px
        meas_std = (p.kf_meas_px / scale / w / abs(p.kx), p.kf_meas_px / scale / h / abs(p.ky))
        acc_std = (p.kf_accel_px / scale / w / abs(p.kx), p.kf_accel_px / scale / h / abs(p.ky))

        est = vel = aim = None
        self.kf.gate_sigma, self.kf.gate_frames = p.gate_sigma, int(p.gate_frames)  # live sliders
        if self.use_kalman:
            status = self.kf.step(z, dt, meas_std, acc_std)
            if status == "measured":
                est, vel = self.kf.position(), self.kf.velocity()
                aim = est + vel * p.lead_s
                self.last_aim = aim
            elif status == "predicted":
                est = self.kf.position()
                if p.coast_s > 0 and self.kf.missed_s <= p.coast_s:
                    # A short gap (blur, a finger): keep following the Kalman prediction, so
                    # the rig doesn't stop dead while a fast ball keeps going and escapes
                    # the frame. The velocity fades out over the gap.
                    vel = self.kf.velocity() * max(0.0, 1.0 - self.kf.missed_s / p.coast_s)
                    aim = est + vel * p.lead_s
                else:
                    # Longer: steer at the last MEASURED aim with no feed-forward. Driving the
                    # rig on extrapolation alone made it move fast with nothing in view
                    # (measured on the real rig).
                    aim = self.last_aim
        else:
            status = "measured" if z is not None else "lost"
            est = aim = z
        pan, tilt = self.ctrl.update(aim, vel, dt)
        self.servo.step((pan, tilt), dt)
        out = {"pan": pan, "tilt": tilt, "status": status, "cam": cam,
               "est_px": None if est is None else self.to_image(est, w, h, cam),
               "aim_px": None if aim is None else self.to_image(aim, w, h, cam)}
        return out

    def reset_target(self):
        """Start a fresh track, e.g. when the selected object changes."""
        self.kf.reset()
        self.ctrl.reset()

    def centre(self):
        """Return the rig to home and forget the track."""
        self.ctrl.centre()
        self.kf.reset()
