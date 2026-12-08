"""Batched generation and bounded lookup of spatial cart-friction profiles.

A rail profile is drawn hierarchically from a smooth, nonperiodic raw field on
a uniform grid over the physical rail ``[-L, L]`` (both ends included):

    g(x) = a z + b z²  +  Σ_i A_i exp(-½((x - c_i)/w_i)²)  +  Σ_j B_j tanh((x - d_j)/s_j)

with ``z = x / L`` in [-1, 1]. It is centred and scaled as a whole (never
clipped pointwise):

    ΔF = A · (g - (g_max + g_min)/2) / max(g_max - g_min, raw_range_floor)

so the grid's peak-to-peak is ≤ A and |ΔF| ≤ A/2. The simulator chooses
``A = max_peak_to_peak_N · difficulty · severity`` and reduces it to keep the
effective friction physical. Smoothstep, PCHIP and linear interpolation are
convex/monotone between neighbouring samples, so they never leave that bound.

Random numbers come from the simulator's counter-based stream: one rail always
consumes ``SpatialFrictionConfig.draws_per_rail()`` uniforms, whatever counts
are drawn, so rails are reproducible per seed and independent of other rows.
Feature counts are Poisson draws capped at ``bump_count_cap`` /
``transition_count_cap`` (the cap receives the Poisson tail mass).
"""
from __future__ import annotations

import math

import torch

from ..simulators.spatial_friction import SpatialFrictionConfig

# Per-rail metadata columns of ``BatchedCartPoleSimulator.spatial_info``.
SPATIAL_INFO_FIELDS = ("amplitude_n", "severity", "difficulty", "bump_count", "transition_count",
                       "typical_bump_width_m", "peak_to_peak_n", "max_abs_offset_n")
_CHUNK_ELEMENTS = 1 << 22


def _between(u, bounds):
    low, high = bounds
    return low + (high - low) * u


def _log_between(u, bounds):
    low, high = bounds
    return torch.exp(math.log(low) + math.log(high / low) * u) if high > low else torch.full_like(u, low)


def _box_muller(u1, u2):
    radius = torch.sqrt(-2.0 * torch.log(u1))
    angle = 2.0 * math.pi * u2
    return radius * torch.cos(angle), radius * torch.sin(angle)


def capped_poisson(rate, u, cap):
    """min(Poisson(rate), cap) by inverse CDF of the uniform ``u`` (both [rows])."""
    if cap == 0:
        return torch.zeros_like(rate)
    k = torch.arange(cap, device=rate.device, dtype=torch.float64)
    rate64 = rate.to(torch.float64).clamp_min(1e-300)[:, None]
    log_pmf = -rate64 + k * torch.log(rate64) - torch.lgamma(k + 1.0)
    log_pmf = torch.where(rate.to(torch.float64)[:, None] > 0, log_pmf,
                          torch.where(k == 0, 0.0, -math.inf))
    cdf = torch.cumsum(torch.exp(log_pmf), dim=1)
    return (u.to(torch.float64)[:, None] > cdf).sum(dim=1).to(rate.dtype)


def generate_raw(uniforms, settings: SpatialFrictionConfig, limit):
    """Raw fields [rows, grid] and per-rail draws from ``uniforms`` [rows, draws_per_rail].

    ``limit`` [rows] is each rail's half-length; widths are physical metres.
    """
    s = settings
    rows, draws = uniforms.shape
    if draws != s.draws_per_rail():
        raise ValueError("uniform count does not match draws_per_rail()")
    dtype, device = uniforms.dtype, uniforms.device
    limit = limit.to(dtype).reshape(rows, 1)
    index = torch.arange(s.grid_points, device=device, dtype=dtype)
    z = (2.0 * index / (s.grid_points - 1) - 1.0)[None, :]
    x = limit * z
    u = uniforms
    trend = _between(u[:, 0:1], s.trend_std_range)
    a, b = _box_muller(u[:, 1:2], u[:, 2:3])
    g = trend * (a * z + b * z.square())
    bump_rate = _between(u[:, 3], s.bump_lambda_range)
    transition_rate = _between(u[:, 4], s.transition_lambda_range)
    bumps = capped_poisson(bump_rate, u[:, 5], s.bump_count_cap)
    transitions = capped_poisson(transition_rate, u[:, 6], s.transition_count_cap)
    amplitude_std = _between(u[:, 7:8], s.bump_amplitude_std_range)
    typical_width = _log_between(u[:, 8:9], s.typical_bump_width_m)
    width_std = _between(u[:, 9:10], s.log_width_std_range)
    step_std = _between(u[:, 10:11], s.transition_amplitude_std_range)
    severity = _between(u[:, 11], s.severity_range)

    chunk = max(1, _CHUNK_ELEMENTS // max(1, rows * s.grid_points))
    low_width, high_width = s.bump_width_limits_m
    base = 12
    for start in range(0, s.bump_count_cap, chunk):
        slots = torch.arange(start, min(start + chunk, s.bump_count_cap), device=device)
        columns = base + 3 * slots
        centre = limit * (2.0 * u[:, columns] - 1.0)                       # [rows, chunk]
        width_normal, amplitude_normal = _box_muller(u[:, columns + 1], u[:, columns + 2])
        width = (typical_width * torch.exp(width_std * width_normal)).clamp(low_width, high_width)
        amplitude = amplitude_std * amplitude_normal * (bumps[:, None] > slots.to(dtype))
        g = g + (amplitude[:, :, None] * torch.exp(
            -0.5 * ((x[:, None, :] - centre[:, :, None]) / width[:, :, None]).square())).sum(1)
    base = 12 + 3 * s.bump_count_cap
    for start in range(0, s.transition_count_cap, chunk):
        slots = torch.arange(start, min(start + chunk, s.transition_count_cap), device=device)
        columns = base + 4 * slots
        centre = limit * (2.0 * u[:, columns] - 1.0)
        width = _log_between(u[:, columns + 1], s.transition_width_m)
        normal, _ = _box_muller(u[:, columns + 2], u[:, columns + 3])
        amplitude = step_std * normal * (transitions[:, None] > slots.to(dtype))
        g = g + (amplitude[:, :, None] * torch.tanh(
            (x[:, None, :] - centre[:, :, None]) / width[:, :, None])).sum(1)
    return g, {"severity": severity, "bump_count": bumps, "transition_count": transitions,
               "typical_bump_width_m": typical_width[:, 0]}


def scale_profiles(raw, amplitude, raw_range_floor):
    """Centre and scale whole fields: peak-to-peak ≤ amplitude, |ΔF| ≤ amplitude/2."""
    low = raw.amin(dim=1, keepdim=True)
    high = raw.amax(dim=1, keepdim=True)
    scale = amplitude.reshape(-1, 1) / (high - low).clamp_min(raw_range_floor)
    profile = scale * (raw - 0.5 * (high + low))
    return profile.contiguous(), profile.amax(1) - profile.amin(1), profile.abs().amax(1)


def pchip_slopes(profile):
    """Fritsch–Carlson slopes per grid step (harmonic mean; zero at extrema).

    End slopes equal the adjacent secant. With these slopes every interval is
    monotone, so the interpolant stays between neighbouring samples.
    """
    delta = profile[:, 1:] - profile[:, :-1]
    if profile.shape[1] == 2:
        return torch.cat((delta, delta), 1)
    left, right = delta[:, :-1], delta[:, 1:]
    product = left * right
    safe = torch.where(product > 0, left + right, torch.ones_like(left))
    interior = torch.where(product > 0, 2.0 * product / safe, torch.zeros_like(left))
    return torch.cat((delta[:, :1], interior, delta[:, -1:]), 1).contiguous()


def lookup(profile, x, limit, interpolation="smoothstep", slopes=None, rows=None):
    """ΔF at positions ``x`` [n] on each row's rail ``[-limit, limit]`` (clamped to the rail)."""
    n, k = profile.shape
    t = ((x + limit) * ((k - 1) / (2.0 * limit))).clamp(0.0, k - 1.0)
    i = t.floor().clamp(max=k - 2)
    u = t - i
    i = i.to(torch.int64)
    if rows is None:
        # One position per row (the simulator's hot path): a single gather of both neighbours.
        pair = torch.stack((i, i + 1), 1)
        p0, p1 = profile.gather(1, pair).unbind(1)
        if interpolation == "pchip":
            s0, s1 = slopes.gather(1, pair).unbind(1)
    else:
        p0, p1 = profile[rows, i], profile[rows, i + 1]
        if interpolation == "pchip":
            s0, s1 = slopes[rows, i], slopes[rows, i + 1]
    if interpolation == "linear":
        return p0 + u * (p1 - p0)
    if interpolation == "smoothstep":
        w = u.square() * (3.0 - 2.0 * u)
        return p0 + w * (p1 - p0)
    if interpolation == "pchip":
        u2, u3 = u.square(), u.square() * u
        return ((2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * s0
                + (3 * u2 - 2 * u3) * p1 + (u3 - u2) * s1)
    raise ValueError(f"Unknown interpolation {interpolation!r}")


def spatial_coefficients(c, offset, apply_to_static=True):
    """Coefficients with the spatial offset added to Coulomb (and static) thresholds."""
    values = {"cx_positive": c.cx_positive + offset, "cx_negative": c.cx_negative + offset}
    if apply_to_static:
        values.update(sx_positive=c.sx_positive + offset, sx_negative=c.sx_negative + offset)
    return c._replace(**values)


__all__ = ["SPATIAL_INFO_FIELDS", "capped_poisson", "generate_raw", "lookup", "pchip_slopes", "scale_profiles",
           "spatial_coefficients"]
