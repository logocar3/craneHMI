"""Closed-loop energy pump: swings the pendulum up from rest to a target amplitude by feedback.

Swing equation (theta = 0 hanging, a = cart acceleration):  l theta'' = -g sin(theta) - a cos(theta) - c sgn(theta').
(The free decays recorded on the rig lose the same angle in every half swing, 2 c / g: the pivot friction is dry.)
The swing energy (per unit mass and length) and the amplitude A it corresponds to are

    E = l theta'^2 / 2 + g (1 - cos theta) = g (1 - cos A),        dE/dt = -a theta' cos(theta) - c |theta'|,

so the cart adds energy at the highest rate when it accelerates against the swing rate. A cart that oscillates in
phase with the swing rate, s = S sin(phi) with theta' = A w sin(phi), does exactly that (a = -S w^2 sin(phi)) and,
unlike an integrated acceleration, never drifts along the rail. Every control tick:

* estimation (``SwingEstimator``): angle, rate, length l and friction c from the *measured* angle and the *measured*
  cart position, so cart friction, stick-slip and the delay of the servo do not enter as errors, and neither a wrong
  nominal length nor an unknown friction matters;
* hanging angle: dry friction lets the pole rest up to c / g beside the vertical, so the zero of the angle is
  estimated too (at most ``BIAS_DEG``);
* angle sign: with a reversed angle the same feedback would brake the swing. Two estimators run at the start, one per
  sign. For the wrong sign the swing grows although the cart takes energy out, which needs a negative friction, so its
  fit is worse; the feedback starts when the sign is certain;
* phase lock: phi follows the phase of the measured swing, hence the pump stays at resonance also when the period
  grows with the amplitude; until the sign is known the cart oscillates at the frequency expected from l, with an
  amplitude that grows after the first period in case friction holds the cart or the pole;
* energy control: the cart amplitude S makes A follow a ramp that reaches the target after ``cycles`` periods, plus
  what the friction takes, and at least ``S_MIN`` (friction distorts smaller cart motions too much);
* predictive stop: the largest angle of the free swing after a smooth stop of the cart (quintic back to the start
  position) is predicted, and the stop begins at the tick at which that angle reaches the target. Cart friction disturbs the
  stop by a few mm, which costs some swing; this loss is measured after every stop and added to the aim of the next
  one. If the swing is still too small, the pump continues at once (at most ``TOP_UPS`` times).

The reference (s, v, a) is smooth, starts and ends at rest at the start position and stays within the travel, speed
and acceleration limits. ``SwingPump`` has no I/O: the rig calls ``step`` once per control period and tracks the
reference with the trolley servo.
"""
from __future__ import annotations

import math

G = 9.81
L_RANGE = (0.05, 5.0)              # m, admissible identified length
RATE_EPS = 0.05                    # rad/s, smoothing of sgn(theta')
BIAS_GAIN = 0.5                    # observer gain of the hanging angle / swing frequency
S_START = 0.02                     # m, cart amplitude until the angle sign is known
S_START_MAX = 0.045                # m, largest amplitude it grows to (the rig faults at 0.06 m tracking error)
S_MIN = 0.01                       # m, smallest cart amplitude while pumping
SIGN_DEG = 1.5                     # swing amplitude needed to decide the sign
SIGN_RATIO = 3.0                   # the fit of the wrong sign must be this many times worse
SIGN_PERIODS = 0.5                 # and at least this long after the start
STOP_PERIODS = 0.75                # duration of the final stop
STOP_TOLERANCE = 0.08              # a stop that falls short by this part of the target ...
STOP_TOLERANCE_DEG = 1.0           # ... or by this angle, whichever is smaller, is followed by a top-up
TOP_UPS = 2
STOP_ERROR = 0.005                 # m, position error of the cart in a stop, first guess (rig recordings: 1-4 mm)
LOSS_GAIN = 0.3                    # part of a newly measured loss that is learned (it varies from stop to stop)
LOSS_MAX_DEG = 4.0                 # deg, largest loss of a stop that is compensated
C_MAX = 0.6                        # m/s^2, largest friction believed (7 deg lost per half swing)
BIAS_DEG = 2.0                     # deg, largest error of the hanging angle taken out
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


class SwingEstimator:
    """Swing state, length and dry friction from the measured angle (times ``sign``) and cart position."""

    def __init__(self, dt: float, l0: float, sign: float):
        self.dt, self.l0, self.sign = dt, l0, sign
        self.l, self.c = l0, 0.0
        self.w0 = w0 = math.sqrt(G / l0)
        self.th = self.om = self.p = 0.0            # angle, rate, p = l theta' + s' cos(theta)
        self.bias = 0.0                             # error of the hanging angle
        self.v = 0.0                                # measured cart speed (first-order filter on the differences)
        self.s_last: float | None = None
        self.fx = [0.0] * 8                         # filters of theta, s, g sin(theta), sgn(theta'): state and rate
        period = 2 * math.pi / w0
        # prior of the least squares: l0 as if seen at 0.3 deg for one period (a real swing overrules it quickly)
        self.prior = weight = (math.radians(0.3) * w0 ** 2) ** 2 * period / (2 * dt)
        self.R = [weight, 0.0, weight / 0.1 ** 2]                # sums xx, xz, zz
        self.b = [weight * l0, 0.0]                             # sums xy, zy
        self.yy = weight * l0 * l0
        self.forget = math.exp(-dt / (2.0 * period))

    def amplitude(self) -> float:
        """Amplitude [rad] that corresponds to the swing energy."""
        return math.acos(max(-1.0, min(1.0, math.cos(self.th) - self.l * self.om ** 2 / (2 * G))))

    def step(self, theta: float, s: float):
        theta, dt = self.sign * theta, self.dt
        if self.s_last is None:
            self.s_last = s
        self.v += 0.4 * ((s - self.s_last) / dt - self.v)
        self.s_last = s
        # observer. d/dt (l theta' + s' cos theta) = -g sin(theta) - c sgn(theta') - s' theta' sin(theta): only the speed of
        # the cart is needed, not its (noisy) acceleration
        w = math.sqrt(G / self.l)
        e = theta - self.bias - self.th
        lim = math.radians(BIAS_DEG)
        self.bias = min(max(self.bias + dt * BIAS_GAIN * w * e, -lim), lim)
        sn, cs = math.sin(self.th), math.cos(self.th)
        self.p += dt * (-G * sn - self.c * math.tanh(self.om / RATE_EPS) - self.v * self.om * sn + self.l * (2.0 * w) ** 2 * e)
        self.om = (self.p - self.v * cs) / self.l
        self.th += dt * (self.om + 3.0 * w * e)
        self._identify(theta - self.bias, s)

    def _identify(self, theta: float, s: float):
        """l and c from  l F[theta''] + c F[sgn(theta')] = -F[g sin(theta) + a cos(theta)]; the second-order filter F
        differentiates the measured angle and position without noise amplification."""
        dt, f = self.dt, self.fx
        W = 3.0 * self.w0
        dd = [W * W * (u - f[2 * i]) - 1.4 * W * f[2 * i + 1]
              for i, u in enumerate((theta, s, G * math.sin(theta)))]
        # direction of the swing from the filtered measurement, its lag taken out; not from the observer, whose rate
        # depends on the l and c identified here
        turn = math.tanh((f[1] + 1.4 / W * dd[0]) / RATE_EPS)
        dd.append(W * W * (turn - f[6]) - 1.4 * W * f[7])
        # all terms at the same instant (the states before the update): an offset of one sample between them would
        # appear as friction
        x, z = -dd[0], -f[6]
        y = f[4] + dd[1] * math.cos(f[0])
        for i in range(4):
            f[2 * i + 1] += dt * dd[i]
            f[2 * i] += dt * f[2 * i + 1]
        lam, R, b = self.forget, self.R, self.b
        R[0], R[1], R[2] = lam * R[0] + x * x, lam * R[1] + x * z, lam * R[2] + z * z
        b[0], b[1] = lam * b[0] + x * y, lam * b[1] + z * y
        self.yy = lam * self.yy + y * y
        l, c = self._solve()
        k = min(1.0, dt * self.w0)                                       # smoothed: S and w follow without steps
        self.l += k * (l - self.l)
        self.c += k * (min(c, C_MAX) - self.c)

    def _solve(self) -> tuple[float, float]:
        """Least squares for l (within a factor of 3 of l0) and c >= 0."""
        R, b = self.R, self.b
        lo, hi = max(L_RANGE[0], self.l0 / 3), min(L_RANGE[1], 3 * self.l0)
        det = R[0] * R[2] - R[1] ** 2
        c = (b[1] * R[0] - b[0] * R[1]) / det if det > 1e-9 * R[0] * R[2] else 0.0
        c = max(c, 0.0)
        l = min(max((b[0] - R[1] * c) / R[0], lo), hi)
        return l, c

    def cost(self) -> float:
        """Sum of squared equation errors of the best admissible (l, c)."""
        l, c = self._solve()
        R, b = self.R, self.b
        return max(self.yy - 2 * (l * b[0] + c * b[1]) + l * l * R[0] + 2 * l * c * R[1] + c * c * R[2], 0.0)


class SwingPump:
    """``step(theta, s)`` -> (s, v, a, done): the cart reference relative to the start position for this tick."""

    def __init__(self, dt: float, *, target_deg: float, l: float, travel: float, vmax: float, amax: float,
                 cycles: float = 5.0, max_s: float | None = None, theta_rest: float = 0.0,
                 stop_loss_deg: float | None = None, **_ignored):
        self.dt, self.target = float(dt), math.radians(abs(float(target_deg)))
        self.travel, self.vmax, self.amax = float(travel), float(vmax), float(amax)
        self.l0 = float(l)
        self.cycles, self.theta_rest = max(float(cycles), 1.0), float(theta_rest)
        self.period = 2 * math.pi * math.sqrt(self.l0 / G)
        self.max_s = float(max_s) if max_s else 4.0 * self.cycles * self.period
        self.n = 0
        self.both = [SwingEstimator(self.dt, self.l0, 1.0), SwingEstimator(self.dt, self.l0, -1.0)]
        self.swing = self.both[0]
        self.sign: float | None = None             # sign of the measured angle, None until it is known
        self.s = self.v = self.a = 0.0             # reference
        self.S = self.dS = 0.0                     # cart amplitude and its rate
        self.phi, self.dphi = 0.0, math.sqrt(G / self.l0)
        self.want = 0.0                            # amplitude ramp
        self.stop: dict | None = None
        self.stops = 0
        # swing [rad] a stop costs beyond its prediction: from earlier pumps, else as if the cart ended STOP_ERROR off
        self.loss = STOP_ERROR / self.l0 if stop_loss_deg is None else math.radians(float(stop_loss_deg))
        self.reason = ""

    # ------------------------------------------------------------------ swing
    @property
    def l(self) -> float:
        return self.swing.l

    @property
    def c(self) -> float:
        return self.swing.c

    def _find_sign(self):
        if self.n * self.dt < SIGN_PERIODS * self.period:
            return
        costs = [e.cost() for e in self.both]
        best = 0 if costs[0] <= costs[1] else 1
        if self.both[best].amplitude() < math.radians(SIGN_DEG) or costs[1 - best] < SIGN_RATIO * costs[best]:
            return
        self.swing = self.both[best]
        self.sign = self.swing.sign
        self.want = self.swing.amplitude()

    # ------------------------------------------------------------------ cart
    def _oscillate(self):
        """Phase-locked oscillation with the amplitude set by the energy error."""
        dt, sw = self.dt, self.swing
        if self.sign is None:                       # open loop at the expected frequency
            S_max, _ = pump_limits(self.l0, self.travel, self.vmax, self.amax)
            w, ddphi = math.sqrt(G / self.l0), 0.0
            S_cmd = min(S_max, S_START_MAX, S_START * max(1.0, 0.5 + 0.5 * self.n * self.dt / self.period))
        else:
            A, l = sw.amplitude(), sw.l
            w = math.sqrt(G / l) * (1.0 - A * A / 16.0)                # the period grows with the amplitude
            rate = self.target * w / (2 * math.pi * self.cycles)      # ramp of the amplitude [rad/s]
            self.want += rate * dt
            S_max, _ = pump_limits(l, self.travel, self.vmax, self.amax)
            # dA/dt = S w^3 / (2 g) - (2 c / g) / (half a period)
            grow = rate + 0.5 * w * (self.want - A) + 2 * sw.c * w / (math.pi * G)
            S_cmd = min(S_max, max(S_MIN, 2 * G * grow / w ** 3))
            err = math.atan2(sw.om / w, -sw.th) - self.phi
            ddphi = 1.2 * w * (w - self.dphi) + (0.6 * w) ** 2 * math.sin(err)
        ddS = (0.7 * w) ** 2 * (S_cmd - self.S) - 1.4 * w * self.dS
        self.dS += dt * ddS
        self.S += dt * self.dS
        self.dphi += dt * ddphi
        self.phi += dt * self.dphi
        sn, cs = math.sin(self.phi), math.cos(self.phi)
        self.s = self.S * sn
        self.v = self.dS * sn + self.S * self.dphi * cs
        self.a = ddS * sn + 2 * self.dS * self.dphi * cs + self.S * ddphi * cs - self.S * self.dphi ** 2 * sn

    def _try_stop(self, force: str = ""):
        """Begin the stop if the free swing predicted after it reaches the target (or ``force``)."""
        T = STOP_PERIODS * 2 * math.pi * math.sqrt(self.swing.l / G)
        c3, c4, c5 = _stop_coefficients(self.s, self.v, self.a, T)
        s0, v0, a0, l, c = self.s, self.v, self.a, self.swing.l, self.swing.c
        n = max(10, int(math.ceil(T / DT_PREDICT)))
        h = T / n
        th, om = self.swing.th, self.swing.om
        sin, cos, tanh = math.sin, math.cos, math.tanh
        for i in range(n):                          # semi-implicit midpoint steps
            t = (i + 0.5) * h
            a = a0 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5))
            v = v0 + t * (a0 + t * (3 * c3 + t * (4 * c4 + t * 5 * c5)))
            s = s0 + t * (v0 + t * (0.5 * a0 + t * (c3 + t * (c4 + t * c5))))
            if not force and (abs(a) > self.amax or abs(v) > self.vmax or abs(s) > self.travel):
                return
            tm = th + 0.5 * h * om
            om -= h * (G * sin(tm) + a * cos(tm) + c * tanh(om / RATE_EPS)) / l
            th = tm + 0.5 * h * om
        A = abs(th)
        for _ in range(int(0.5 / STOP_PERIODS * n) + 1):               # half a period with the cart at rest: one peak
            tm = th + 0.5 * h * om
            om -= h * (G * sin(tm) + c * tanh(om / RATE_EPS)) / l
            th = tm + 0.5 * h * om
            A = max(A, abs(th))
        if force or A >= self.target + self.loss:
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

    def _resume(self):
        """Pump on after a stop that left the swing too small: from rest, in phase with the swing."""
        sw = self.swing
        w = math.sqrt(G / sw.l)
        self.stop, self.S, self.dS = None, 0.0, 0.0
        self.phi, self.dphi = math.atan2(sw.om / w, -sw.th), w
        self.want = sw.amplitude()

    # ------------------------------------------------------------------ one control period
    def step(self, theta: float, s: float | None = None) -> tuple[float, float, float, bool]:
        """Reference of this tick from the measured angle and cart position (relative to the start; the reference
        position when None)."""
        theta = float(theta) - self.theta_rest
        s = self.s if s is None else float(s)
        for e in self.both if self.sign is None else (self.swing,):
            e.step(theta, s)
        self.n += 1
        if self.sign is None and self.stop is None:
            self._find_sign()
        late = self.n * self.dt >= self.max_s
        if self.stop is None:
            if self.sign is not None and self.swing.amplitude() > 0.5 * self.target:
                self._try_stop()
            if self.stop is None and late:
                self._try_stop("no swing response" if self.sign is None else "timeout")
        if self.stop is None:
            self._oscillate()
            return self.s, self.v, self.a, False
        done = self._follow_stop()
        if done:
            self.stops += 1
            # the friction of the pivot takes about c / g until the next turning point
            peak = self.swing.amplitude() - self.swing.c / G
            if self.reason == "target":
                miss = self.stop["predicted"] - peak - self.loss
                self.loss = min(max(self.loss + LOSS_GAIN * miss, 0.0), math.radians(LOSS_MAX_DEG))
                if self.stops <= TOP_UPS and not late and \
                        self.target - peak > min(STOP_TOLERANCE * self.target, math.radians(STOP_TOLERANCE_DEG)):
                    self._resume()
                    done = False
        return self.s, self.v, self.a, done

    def result(self) -> dict:
        """Summary for the ``segment_done`` event. ``angle_sign`` -1: the measured angle is reversed (theta_sign)."""
        return {"amplitude_deg": math.degrees(self.swing.amplitude()), "predicted_deg":
                math.degrees(self.stop["predicted"]) if self.stop else None, "l": self.l, "friction": self.c,
                "duration_s": self.n * self.dt, "reason": self.reason, "angle_sign": self.sign,
                "stop_loss_deg": math.degrees(self.loss),
                "rest_offset_deg": math.degrees(self.swing.bias), "top_ups": max(self.stops - 1, 0)}


__all__ = ["SwingEstimator", "SwingPump", "pump_limits"]
