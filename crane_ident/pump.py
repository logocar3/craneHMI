"""Closed-loop energy pump: swings the pendulum up from rest to a target amplitude by feedback.

Swing equation (theta = 0 hanging, a = cart acceleration):  l theta'' = -g sin(theta) - a cos(theta) - d theta'.
The swing energy (per unit mass and length) and the amplitude A it corresponds to are

    E = l theta'^2 / 2 + g (1 - cos theta) = g (1 - cos A),        dE/dt = -a theta' cos(theta) - d theta'^2,

so the cart adds energy at the highest rate when it accelerates against the swing rate. A cart that oscillates in
phase with the swing rate, s = S sin(phi) with theta' = A w sin(phi), does exactly that (a = -S w^2 sin(phi)) and,
unlike an integrated acceleration, never drifts along the rail. Every control tick:

* observer: angle and rate without the lag of a filter, from the measured angle and the reference acceleration;
* identification: the length l and the damping d (equivalent viscous, at the present amplitude) by recursive least
  squares, so a wrong nominal length or an unknown damping does not matter;
* phase lock: phi follows the phase of the measured swing, hence the pump stays at resonance also when the period
  grows with the amplitude; until there is a swing to follow it runs at the frequency expected from l;
* energy control: the cart amplitude S makes A follow a ramp that reaches the target after ``cycles`` periods;
* predictive stop: the largest angle of the free swing after a smooth stop of the cart (quintic back to the start
  position) is predicted, and the stop begins at the tick at which that angle reaches the target.

The reference (s, v, a) is smooth, starts and ends at rest at the start position and stays within the travel, speed
and acceleration limits. ``SwingPump`` has no I/O: the rig calls ``step`` once per control period and tracks the
reference with the trolley servo.
"""
from __future__ import annotations

import math

G = 9.81
L_RANGE = (0.05, 5.0)              # m, admissible identified length
LOCK_DEG = 1.0                     # swing amplitude at which the phase lock takes over from the open-loop start
STOP_PERIODS = 0.75                # duration of the final stop
DT_PREDICT = 0.02                  # s, step of the predicted stop


def pump_limits(l: float, travel: float, vmax: float, amax: float) -> tuple[float, dict]:
    """(largest cart amplitude [m], the amplitude each limit allows) at the swing frequency; 10 % is kept for the
    changes of amplitude."""
    w = math.sqrt(G / l)
    limits = {"travel": 0.9 * travel, "speed": 0.9 * vmax / w, "accel": 0.9 * amax / w ** 2}
    return max(min(limits.values()), 0.0), limits


def _stop_coefficients(s: float, v: float, a: float, T: float) -> tuple[float, float, float]:
    """c3, c4, c5 of the quintic from (s, v, a) to rest at 0 in ``T``."""
    p, q, r = -(s + v * T + 0.5 * a * T * T), -(v + a * T) * T, -a * T * T
    return ((10 * p - 4 * q + 0.5 * r) / T ** 3, (-15 * p + 7 * q - r) / T ** 4, (6 * p - 3 * q + 0.5 * r) / T ** 5)


class SwingPump:
    """``step(theta)`` -> (s, v, a, done): the cart reference relative to the start position for this tick."""

    def __init__(self, dt: float, *, target_deg: float, l: float, travel: float, vmax: float, amax: float,
                 cycles: float = 5.0, max_s: float | None = None, theta_rest: float = 0.0, **_ignored):
        self.dt, self.target = float(dt), math.radians(abs(float(target_deg)))
        self.travel, self.vmax, self.amax = float(travel), float(vmax), float(amax)
        self.l = self.l0 = float(l)
        self.d = 0.0
        self.cycles, self.theta_rest = max(float(cycles), 1.0), float(theta_rest)
        period = 2 * math.pi * math.sqrt(self.l0 / G)
        self.max_s = float(max_s) if max_s else 3.0 * self.cycles * period
        self.n = 0
        self.th = self.om = 0.0                    # observed angle and rate
        self.s = self.v = self.a = 0.0             # reference
        self.S = self.dS = 0.0                     # cart amplitude and its rate
        self.phi, self.dphi = 0.0, math.sqrt(G / self.l0)
        self.fx = [0.0] * 6                        # identification filters: theta, s, g sin(theta) (state, rate)
        w0 = math.sqrt(G / self.l0)
        # prior of the least squares: l0 as if seen at an amplitude of LOCK_DEG for one period, d = 0 weakly
        weight = (math.radians(LOCK_DEG) * w0 ** 2) ** 2 * period / (2 * self.dt)
        self.R = [weight, 0.0, 0.1 * weight / w0 ** 2]          # sums xx, xz, zz
        self.b = [weight * self.l0, 0.0]                        # sums xy, zy
        self.forget = math.exp(-self.dt / (2.0 * period))
        self.stop: dict | None = None
        self.reason = ""

    # ------------------------------------------------------------------ swing
    def amplitude(self, th=None, om=None) -> float:
        """Amplitude [rad] that corresponds to the swing energy."""
        th, om = self.th if th is None else th, self.om if om is None else om
        return math.acos(max(-1.0, min(1.0, math.cos(th) - self.l * om * om / (2 * G))))

    def _observe(self, theta: float):
        dt, w = self.dt, math.sqrt(G / self.l)
        e = theta - self.th
        acc = -(G * math.sin(self.th) + self.a * math.cos(self.th) + self.d * self.om) / self.l
        self.om += dt * (acc + (3.0 * w) ** 2 * e)
        self.th += dt * (self.om + 4.0 * w * e)

    def _identify(self, theta: float, s: float):
        """l and d from  l F[theta''] + d F[theta'] = -F[g sin(theta) + a cos(theta)]; the second-order filter F
        differentiates the measured angle and position without noise amplification."""
        dt, f = self.dt, self.fx
        W = 3.0 * math.sqrt(G / self.l0)
        dd = [W * W * (u - f[2 * i]) - 1.4 * W * f[2 * i + 1]
              for i, u in enumerate((theta, s, G * math.sin(theta)))]
        # all terms at the same instant (the states before the update; the rate lags by half a sample): an offset of
        # one sample between them would appear as a damping of g dt
        x, z = -dd[0], -(f[1] + 0.5 * dt * dd[0])
        y = f[4] + dd[1] * math.cos(f[0])
        for i in range(3):
            f[2 * i + 1] += dt * dd[i]
            f[2 * i] += dt * f[2 * i + 1]
        lam, R, b = self.forget, self.R, self.b
        R[0], R[1], R[2] = lam * R[0] + x * x, lam * R[1] + x * z, lam * R[2] + z * z
        b[0], b[1] = lam * b[0] + x * y, lam * b[1] + z * y
        det = R[0] * R[2] - R[1] ** 2
        if det > 1e-9 * R[0] * R[2]:
            l = (b[0] * R[2] - b[1] * R[1]) / det
            d = (b[1] * R[0] - b[0] * R[1]) / det
            lo, hi = max(L_RANGE[0], self.l0 / 3), min(L_RANGE[1], 3 * self.l0)
            k = dt * math.sqrt(G / self.l0)                               # smoothed: S and w follow without steps
            self.l += k * (min(max(l, lo), hi) - self.l)
            self.d += k * (min(max(d, 0.0), 0.6 * math.sqrt(G * self.l)) - self.d)      # <= 30 % of critical

    # ------------------------------------------------------------------ cart
    def _oscillate(self):
        """Phase-locked oscillation with the amplitude set by the energy error."""
        dt, A = self.dt, self.amplitude()
        w0 = math.sqrt(G / self.l)
        w = w0 * (1.0 - A * A / 16.0)                                  # the period grows with the amplitude
        rate = self.target * w / (2 * math.pi * self.cycles)          # ramp of the amplitude [rad/s]
        want = rate * self.n * dt
        S_max, _ = pump_limits(self.l, self.travel, self.vmax, self.amax)
        grow = max(0.0, rate + 0.5 * w * (want - A))                  # dA/dt = S w^3 / (2 g) - losses
        S_cmd = min(S_max, 2 * G * grow / w ** 3)
        ddS = (0.7 * w) ** 2 * (S_cmd - self.S) - 1.4 * w * self.dS
        self.dS += dt * ddS
        self.S += dt * self.dS
        lock = A * A / (A * A + math.radians(LOCK_DEG) ** 2)
        err = math.atan2(self.om / w, -self.th) - self.phi if A > 1e-6 else 0.0
        ddphi = 1.2 * w * (w - self.dphi) + lock * (0.6 * w) ** 2 * math.sin(err)
        self.dphi += dt * ddphi
        self.phi += dt * self.dphi
        sn, cs = math.sin(self.phi), math.cos(self.phi)
        self.s = self.S * sn
        self.v = self.dS * sn + self.S * self.dphi * cs
        self.a = ddS * sn + 2 * self.dS * self.dphi * cs + self.S * ddphi * cs - self.S * self.dphi ** 2 * sn

    def _try_stop(self, force: str = ""):
        """Begin the stop if the free swing predicted after it reaches the target (or ``force``)."""
        T = STOP_PERIODS * 2 * math.pi * math.sqrt(self.l / G)
        c3, c4, c5 = _stop_coefficients(self.s, self.v, self.a, T)
        s0, v0, a0, l, d = self.s, self.v, self.a, self.l, self.d
        n = max(10, int(math.ceil(T / DT_PREDICT)))
        h = T / n
        th, om = self.th, self.om
        sin, cos = math.sin, math.cos
        for i in range(n):                          # semi-implicit midpoint steps
            t = (i + 0.5) * h
            a = a0 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5))
            v = v0 + t * (a0 + t * (3 * c3 + t * (4 * c4 + t * 5 * c5)))
            s = s0 + t * (v0 + t * (0.5 * a0 + t * (c3 + t * (c4 + t * c5))))
            if not force and (abs(a) > self.amax or abs(v) > self.vmax or abs(s) > self.travel):
                return
            tm = th + 0.5 * h * om
            om -= h * (G * sin(tm) + a * cos(tm) + d * om) / l
            th = tm + 0.5 * h * om
        A = abs(th)
        for _ in range(int(0.5 / STOP_PERIODS * n) + 1):               # half a period with the cart at rest: one peak
            tm = th + 0.5 * h * om
            om -= h * (G * sin(tm) + d * om) / l
            th = tm + 0.5 * h * om
            A = max(A, abs(th))
        if force or A >= self.target:
            self.stop = {"T": T, "c": (s0, v0, a0, c3, c4, c5), "t0": self.n * self.dt, "predicted": A}
            self.reason = force or "target"

    def _follow_stop(self) -> bool:
        t = min(self.n * self.dt - self.stop["t0"], self.stop["T"])
        s0, v0, a0, c3, c4, c5 = self.stop["c"]
        if t >= self.stop["T"]:
            self.s = self.v = self.a = 0.0
            return True
        self.s = s0 + t * (v0 + t * (0.5 * a0 + t * (c3 + t * (c4 + t * c5))))
        self.v = v0 + t * (a0 + t * (3 * c3 + t * (4 * c4 + t * 5 * c5)))
        self.a = a0 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5))
        return False

    # ------------------------------------------------------------------ one control period
    def step(self, theta: float, s: float | None = None) -> tuple[float, float, float, bool]:
        """Reference of this tick from the measured angle and cart position (relative to the start; the reference
        position when None)."""
        theta = float(theta) - self.theta_rest
        self._observe(theta)
        self._identify(theta, self.s if s is None else float(s))
        self.n += 1
        if self.stop is None:
            if self.amplitude() > 0.5 * self.target:
                self._try_stop()
            if self.stop is None and self.n * self.dt >= self.max_s:
                self._try_stop("timeout")
        done = False
        if self.stop is None:
            self._oscillate()
        else:
            done = self._follow_stop()
        return self.s, self.v, self.a, done

    def result(self) -> dict:
        """Summary for the ``segment_done`` event."""
        return {"amplitude_deg": math.degrees(self.amplitude()), "predicted_deg":
                math.degrees(self.stop["predicted"]) if self.stop else None, "l": self.l, "damping": self.d,
                "duration_s": self.n * self.dt, "reason": self.reason}


__all__ = ["SwingPump", "pump_limits"]
