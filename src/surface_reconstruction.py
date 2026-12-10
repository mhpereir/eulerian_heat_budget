"""Atmospheric vertical profiles, kept separate from legacy wall layer means."""

from __future__ import annotations

import numpy as np
import xarray as xr

from .derivatives import vertical_point_gradient


def build_surface_state(ds, common_mean):
    """Assign the recorded near-surface proxies to p_s without height corrections."""
    for name in ("T2m", "u10", "v10", "sp"):
        if name not in ds or not bool(np.isfinite(ds[name]).all().compute()):
            raise ValueError(f"Missing finite surface field {name}.")
    return xr.Dataset(
        {
            "theta_surface": ds.T2m.astype("float64") - common_mean,
            "u_surface": ds.u10.astype("float64"),
            "v_surface": ds.v10.astype("float64"),
            "surface_pressure": ds.sp.astype("float64"),
        }
    )


def build_atmospheric_profile(
    p, theta, omega, sp, theta_s, omega_s, *, surface, separation_pa
):
    """Sort valid native donors; give the surface priority within 1 Pa.

    Returns native and reconstruction profiles. No raw underground sample is
    selected. A missing atmospheric value is an input failure, not a donor to
    silently skip. The short column is the only eagerly materialized object.
    """
    order = np.argsort(p)
    p, theta, omega = (
        np.asarray(x, dtype=np.float64)[order] for x in (p, theta, omega)
    )
    atmospheric = p <= sp
    if (
        not np.isfinite(theta[atmospheric]).all()
        or not np.isfinite(omega[atmospheric]).all()
    ):
        raise ValueError("Missing atmospheric vertical donor.")
    native_p, native_w = p[atmospheric], omega[atmospheric]
    if len(native_p) < 2:
        raise ValueError(
            "Insufficient atmospheric vertical donors; need two independent native levels."
        )
    native_surface = native_w[-1] + (sp - native_p[-1]) * (
        native_w[-1] - native_w[-2]
    ) / (native_p[-1] - native_p[-2])
    usable = atmospheric & ((sp - p >= separation_pa) if surface else True)
    discarded = int(np.count_nonzero(atmospheric & ~usable))
    p, theta, omega = p[usable], theta[usable], omega[usable]
    if len(p) < 2:
        raise ValueError(
            "Insufficient atmospheric vertical donors; need two independent native levels."
        )
    if surface:
        if not np.isfinite([sp, theta_s, omega_s]).all():
            raise ValueError("Missing vertical surface constraint.")
        nodes = np.append(p, sp)
        temperature = np.append(theta, theta_s)
        velocity = np.append(omega, omega_s)
    else:
        nodes, temperature, velocity = p, theta, omega
    return p, theta, omega, nodes, temperature, velocity, discarded, native_surface


def partial_cell_quadrature(top, bottom, nodes):
    """Split at profile knots; two Gauss nodes per piece preserve occupied depth."""
    if bottom <= top:
        return np.empty(0), np.empty(0)
    breaks = np.concatenate(([top], nodes[(nodes > top) & (nodes < bottom)], [bottom]))
    half = np.diff(breaks) / 2
    mid = (breaks[:-1] + breaks[1:]) / 2
    points = np.stack((mid - half / np.sqrt(3), mid + half / np.sqrt(3)), axis=1)
    return points.ravel(), np.repeat(half, 2)


def evaluate_atmospheric_state(nodes, temperature, velocity, points):
    """Collocated piecewise-linear values and their derivatives; no extrapolation."""
    if np.any(points < nodes[0]) or np.any(points > nodes[-1]):
        raise ValueError(
            "Vertical quadrature lies outside available atmospheric support."
        )
    segment = np.clip(
        np.searchsorted(nodes, points, side="right") - 1, 0, len(nodes) - 2
    )
    fraction = (points - nodes[segment]) / np.diff(nodes)[segment]
    theta = temperature[segment] + fraction * np.diff(temperature)[segment]
    omega = velocity[segment] + fraction * np.diff(velocity)[segment]
    dt = np.diff(temperature)[segment] / np.diff(nodes)[segment]
    dw = np.diff(velocity)[segment] / np.diff(nodes)[segment]
    return theta, omega, dt, dw


def vertical_column_integrands(
    p,
    theta,
    omega,
    core_p,
    top,
    bottom,
    nominal_top,
    nominal_bottom,
    sp,
    theta_s,
    omega_s,
    *,
    surface,
    separation_pa,
):
    """Q in full native cells; split linear quadrature in occupied partial cells.

    Returns cell means of -omega*dtheta/dp and theta*domega/dp, plus diagnostic
    order, boundary-override flags, donor gap and independent native omega at p_s.
    """
    p, theta, omega, nodes, temp, wind, discarded, native_surface = (
        build_atmospheric_profile(
            p,
            theta,
            omega,
            sp,
            theta_s,
            omega_s,
            surface=surface,
            separation_pa=separation_pa,
        )
    )
    dt = vertical_point_gradient(theta, p, allow_two_nodes=True)
    dw = vertical_point_gradient(omega, p, allow_two_nodes=True)
    n = len(core_p)
    heat, divergence = np.zeros(n), np.zeros(n)
    order, boundary, donor_low, donor_high = (np.zeros(n) for _ in range(4))
    stencil_type, separation, spacing_ratio = (np.zeros(n) for _ in range(3))
    for k, center in enumerate(core_p):
        depth = bottom[k] - top[k]
        if depth <= 0:
            continue
        matches = np.flatnonzero(p == center)
        full = top[k] == nominal_top[k] and bottom[k] == nominal_bottom[k]
        if full and matches.size:
            j = int(matches[0])
            heat[k] = -omega[j] * dt[j]
            divergence[k] = theta[j] * dw[j]
            order[k] = 2 if len(p) >= 3 else 1
            lo = max(0, min(j - 1, len(p) - (3 if len(p) >= 3 else 2)))
            hi = lo + (2 if len(p) >= 3 else 1)
            donor_low[k], donor_high[k] = p[lo], p[hi]
            gaps = np.diff(p[lo : hi + 1])
            stencil_type[k] = 3 if len(p) == 2 else 2 if j in (0, len(p) - 1) else 1
            separation[k], spacing_ratio[k] = gaps.min(), gaps.max() / gaps.min()
        else:
            points, qweights = partial_cell_quadrature(top[k], bottom[k], nodes)
            tq, wq, dq, dwq = evaluate_atmospheric_state(nodes, temp, wind, points)
            heat[k] = -np.sum(qweights * wq * dq) / depth
            divergence[k] = np.sum(qweights * tq * dwq) / depth
            order[k], boundary[k] = 1, 1
            donor_low[k] = nodes[
                max(0, np.searchsorted(nodes, top[k], side="right") - 1)
            ]
            donor_high[k] = nodes[
                min(len(nodes) - 1, np.searchsorted(nodes, bottom[k]))
            ]
            used = (nodes[:-1] < bottom[k]) & (nodes[1:] > top[k])
            gaps = np.diff(nodes)[used]
            stencil_type[k], separation[k], spacing_ratio[k] = 4, gaps.min(), 1.0
    return (
        heat,
        divergence,
        order,
        boundary,
        donor_low,
        donor_high,
        float(sp - p[-1]),
        float(discarded),
        float(native_surface),
        stencil_type,
        separation,
        spacing_ratio,
    )
