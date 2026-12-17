"""Atmospheric vertical profiles, kept separate from legacy wall layer means."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from .derivatives import vertical_point_gradient

VERTICAL_WORKING_TILE_COLUMNS = 4096
VERTICAL_EXECUTION_KERNEL = "numpy_block_v1"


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
    if np.all(np.asarray(bottom) <= np.asarray(top)):
        return tuple(
            np.nan if i in (6, 8) else 0.0 if i == 7 else np.zeros(len(core_p))
            for i in range(12)
        )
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


@dataclass(frozen=True, eq=False)
class _VerticalPressureLayout:
    """Read-only coordinate data shared by every column of an adapter call."""

    pressure: np.ndarray
    permutation: np.ndarray
    core_index: np.ndarray
    nominal_top: np.ndarray
    nominal_bottom: np.ndarray
    prefix_errors: tuple
    stencil: tuple


def _prepare_vertical_layout(p, core_p, nominal_top, nominal_bottom):
    """Prepare exact native matches and Q metadata for each usable prefix.

    Validate the pressure spacing of each prefix independently: the scalar Q
    tolerance uses the deepest *used* pressure, not the full support extent.
    Invalid prefixes are rejected only if a column actually selects them.
    """
    p, core_p, nominal_top, nominal_bottom = (
        np.asarray(a, dtype=np.float64)
        for a in (p, core_p, nominal_top, nominal_bottom)
    )
    if any(a.ndim != 1 for a in (p, core_p, nominal_top, nominal_bottom)) or (
        nominal_top.shape != core_p.shape or nominal_bottom.shape != core_p.shape
    ):
        raise ValueError(
            "Vertical layout requires matching one-dimensional coordinates."
        )
    permutation = np.argsort(p)
    pressure = p[permutation]
    matches = core_p[:, None] == pressure[None, :]
    core_index = (
        np.where(matches.any(axis=1), matches.argmax(axis=1), -1)
        if p.size
        else np.full(core_p.size, -1)
    )
    # Order, lower/upper donor pressure, stencil type, separation and ratio.
    stencil = tuple(np.zeros((p.size + 1, core_p.size)) for _ in range(6))
    errors = [
        "Insufficient atmospheric vertical donors; need two independent native levels."
    ] * (p.size + 1)
    for count in range(2, p.size + 1):
        used = pressure[:count]
        gaps = np.diff(used)
        if not np.isfinite(used).all():
            errors[count] = "Q requires matching one-dimensional finite pressure nodes."
        elif np.any(gaps <= 0) or np.any(used <= 0):
            errors[count] = "Q pressure nodes must be distinct, positive and monotonic."
        elif gaps.min() <= 64 * np.finfo(np.float64).eps * np.max(used):
            errors[count] = "Q pressure nodes are numerically coincident."
        else:
            errors[count] = None
            selected = (core_index >= 0) & (core_index < count)
            j = core_index[selected]
            width = 3 if count >= 3 else 2
            lo = np.maximum(0, np.minimum(j - 1, count - width))
            hi = lo + width - 1
            local_gaps = gaps[lo[:, None] + np.arange(width - 1)]
            stencil[0][count, selected] = 2 if count >= 3 else 1
            stencil[1][count, selected] = pressure[lo]
            stencil[2][count, selected] = pressure[hi]
            stencil[3][count, selected] = (
                3 if count == 2 else np.where((j == 0) | (j == count - 1), 2, 1)
            )
            stencil[4][count, selected] = local_gaps.min(axis=1)
            stencil[5][count, selected] = local_gaps.max(axis=1) / local_gaps.min(
                axis=1
            )
    nominal_top, nominal_bottom = nominal_top.copy(), nominal_bottom.copy()
    for array in (
        pressure,
        permutation,
        core_index,
        nominal_top,
        nominal_bottom,
        *stencil,
    ):
        array.flags.writeable = False
    return _VerticalPressureLayout(
        pressure,
        permutation,
        core_index,
        nominal_top,
        nominal_bottom,
        tuple(errors),
        stencil,
    )


def _classify_vertical_columns(
    layout, theta, omega, top, bottom, sp, *, surface, separation_pa
):
    """Select atmospheric donors before any arithmetic on their values."""
    atmospheric = layout.pressure[None, :] <= sp[:, None]
    if (
        not (np.isfinite(theta) | ~atmospheric).all()
        or not (np.isfinite(omega) | ~atmospheric).all()
    ):
        raise ValueError("Missing atmospheric vertical donor.")
    native_count = atmospheric.sum(axis=1)
    usable = atmospheric & (
        (sp[:, None] - layout.pressure >= separation_pa) if surface else True
    )
    usable_count = usable.sum(axis=1)
    if np.any(native_count < 2) or np.any(usable_count < 2):
        raise ValueError(
            "Insufficient atmospheric vertical donors; need two independent native levels."
        )
    for count in np.unique(usable_count):
        if layout.prefix_errors[count] is not None:
            raise ValueError(layout.prefix_errors[count])
    occupied = bottom > top
    full_native = (
        occupied
        & (top == layout.nominal_top)
        & (bottom == layout.nominal_bottom)
        & (layout.core_index >= 0)
        & (layout.core_index < usable_count[:, None])
    )
    return native_count, usable_count, full_native, occupied & ~full_native


def _fill_native_integrands(layout, theta, omega, usable_count, full_native, out):
    """Run Q across rows sharing a native prefix, without scalar callbacks."""
    for count in np.unique(usable_count):
        rows = np.flatnonzero(usable_count == count)
        local_row, cell = np.nonzero(full_native[rows])
        if not cell.size:
            continue
        t, w = theta[rows, :count], omega[rows, :count]
        edge_order = 2 if count >= 3 else 1
        dt = np.gradient(t, layout.pressure[:count], axis=-1, edge_order=edge_order)
        dw = np.gradient(w, layout.pressure[:count], axis=-1, edge_order=edge_order)
        j, row = layout.core_index[cell], rows[local_row]
        out[0][row, cell] = -w[local_row, j] * dt[local_row, j]
        out[1][row, cell] = t[local_row, j] * dw[local_row, j]
        for output_index, table in zip((2, 4, 5, 9, 10, 11), layout.stencil):
            out[output_index][row, cell] = table[count, cell]


def _fill_reconstructed_integrands(
    layout,
    theta,
    omega,
    top,
    bottom,
    sp,
    theta_s,
    omega_s,
    usable_count,
    reconstructed,
    out,
    *,
    surface,
):
    """Batch split two-point Gauss quadrature, bounded by cell-column pairs.

    Breaks and Gauss points retain scalar ordering. Padding follows the last
    segment and contributes only zeros; unused values never enter arithmetic.
    """
    for count in np.unique(usable_count):
        rows = np.flatnonzero(usable_count == count)
        local_row, cells = np.nonzero(reconstructed[rows])
        pair_rows = rows[local_row]
        for start in range(0, cells.size, VERTICAL_WORKING_TILE_COLUMNS):
            row = pair_rows[start : start + VERTICAL_WORKING_TILE_COLUMNS]
            cell = cells[start : start + VERTICAL_WORKING_TILE_COLUMNS]
            size, node_count = row.size, count + int(surface)
            nodes = np.empty((size, node_count))
            temp, wind = np.empty_like(nodes), np.empty_like(nodes)
            nodes[:, :count] = layout.pressure[:count]
            temp[:, :count], wind[:, :count] = theta[row, :count], omega[row, :count]
            if surface:
                nodes[:, -1], temp[:, -1], wind[:, -1] = (
                    sp[row],
                    theta_s[row],
                    omega_s[row],
                )
            lower, upper = top[row, cell], bottom[row, cell]
            first = (nodes <= lower[:, None]).sum(axis=1)
            last = (nodes < upper[:, None]).sum(axis=1)
            interior_count = np.maximum(last - first, 0)
            offsets = np.arange(int(interior_count.max()))
            breaks = np.broadcast_to(upper[:, None], (size, offsets.size + 2)).copy()
            breaks[:, 0] = lower
            donor = np.minimum(first[:, None] + offsets, node_count - 1)
            breaks[:, 1:-1] = np.where(
                offsets < interior_count[:, None],
                nodes[np.arange(size)[:, None], donor],
                upper[:, None],
            )
            half = np.diff(breaks, axis=1) / 2
            midpoint = (breaks[:, :-1] + breaks[:, 1:]) / 2
            points = np.stack(
                (midpoint - half / np.sqrt(3), midpoint + half / np.sqrt(3)), axis=-1
            )
            active = np.broadcast_to((half > 0)[..., None], points.shape)
            qrow, qsegment, _ = np.nonzero(active)
            qp = points[active]
            if np.any(qp < nodes[qrow, 0]) or np.any(qp > nodes[qrow, -1]):
                raise ValueError(
                    "Vertical quadrature lies outside available atmospheric support."
                )
            # Every row has the same native prefix; only its final surface node
            # varies. Clipping reproduces searchsorted(..., side='right') even
            # when a Gauss point rounds onto the final node.
            segment = np.clip(
                np.searchsorted(layout.pressure[:count], qp, side="right") - 1,
                0,
                node_count - 2,
            )
            gaps = np.diff(nodes, axis=1)
            dt, dw = np.diff(temp, axis=1), np.diff(wind, axis=1)
            gap = gaps[qrow, segment]
            fraction = (qp - nodes[qrow, segment]) / gap
            tq = temp[qrow, segment] + fraction * dt[qrow, segment]
            wq = wind[qrow, segment] + fraction * dw[qrow, segment]
            dq, dwq = dt[qrow, segment] / gap, dw[qrow, segment] / gap
            qweights = half[qrow, qsegment]
            heat, divergence = np.zeros_like(points), np.zeros_like(points)
            heat[active] = qweights * wq * dq
            divergence[active] = qweights * tq * dwq
            depth = upper - lower
            out[0][row, cell] = -heat.reshape(size, -1).sum(axis=1) / depth
            out[1][row, cell] = divergence.reshape(size, -1).sum(axis=1) / depth
            out[2][row, cell], out[3][row, cell] = 1, 1
            out[4][row, cell] = nodes[np.arange(size), np.maximum(first - 1, 0)]
            out[5][row, cell] = nodes[np.arange(size), np.minimum(last, node_count - 1)]
            used = (nodes[:, :-1] < upper[:, None]) & (nodes[:, 1:] > lower[:, None])
            out[9][row, cell] = 4
            out[10][row, cell] = np.where(used, gaps, np.inf).min(axis=1)
            out[11][row, cell] = 1


def vertical_block_integrands(
    theta,
    omega,
    top,
    bottom,
    sp,
    theta_s,
    omega_s,
    *,
    layout,
    surface,
    separation_pa,
    tile_columns=VERTICAL_WORKING_TILE_COLUMNS,
):
    """Q and partial-cell reconstruction on bounded tiles of broadcast columns.

    Only final output buffers span the full Dask block. Broadcast inputs are
    indexed before sorting/casting so strided outer dimensions cannot trigger
    a full-block input copy. Return the scalar kernel's twelve float64 arrays.
    """
    if (
        isinstance(tile_columns, (bool, np.bool_))
        or not isinstance(tile_columns, (int, np.integer))
        or not 0 < tile_columns <= VERTICAL_WORKING_TILE_COLUMNS
    ):
        raise ValueError("tile_columns must be a positive integer at most 4096.")
    arrays = [np.asarray(a) for a in (theta, omega, top, bottom, sp, theta_s, omega_s)]
    for array, length in zip(
        arrays[:4], (layout.pressure.size,) * 2 + (layout.core_index.size,) * 2
    ):
        if array.ndim < 1 or array.shape[-1] != length:
            raise ValueError(
                "Vertical block pressure dimensions do not match the layout."
            )
    outer = np.broadcast_shapes(
        *(a.shape[:-1] if i < 4 else a.shape for i, a in enumerate(arrays))
    )
    arrays = [
        np.broadcast_to(a, outer + a.shape[-1:] if i < 4 else outer)
        for i, a in enumerate(arrays)
    ]
    columns = int(np.prod(outer))
    levels = layout.core_index.size
    outputs = tuple(
        np.full(
            columns if i in (6, 7, 8) else (columns, levels),
            np.nan if i in (6, 8) else 0.0,
            dtype=np.float64,
        )
        for i in range(12)
    )
    for start in range(0, columns, tile_columns):
        stop = min(start + tile_columns, columns)
        index = np.unravel_index(np.arange(start, stop), outer) if outer else None
        tile = [
            np.asarray(a[index] if outer else a[None], dtype=np.float64) for a in arrays
        ]
        active = np.any(tile[3] > tile[2], axis=-1)
        if not active.any():
            continue
        all_active = active.all()
        if not all_active:
            tile = [a[active] for a in tile]
        t, w = (a[:, layout.permutation] for a in tile[:2])
        upper, lower, ps, ts, ws = tile[2:]
        native, usable, full, reconstructed = _classify_vertical_columns(
            layout,
            t,
            w,
            upper,
            lower,
            ps,
            surface=surface,
            separation_pa=separation_pa,
        )
        if surface and not (
            np.isfinite(ps).all() and np.isfinite(ts).all() and np.isfinite(ws).all()
        ):
            raise ValueError("Missing vertical surface constraint.")
        out = tuple(a[start:stop] for a in outputs)
        if not all_active:
            out = tuple(a[active] for a in out)
        rows, last = np.arange(len(ps)), native - 1
        out[6][:] = ps - layout.pressure[usable - 1]
        out[7][:] = native - usable
        out[8][:] = w[rows, last] + (ps - layout.pressure[last]) * (
            w[rows, last] - w[rows, last - 1]
        ) / (layout.pressure[last] - layout.pressure[last - 1])
        _fill_native_integrands(layout, t, w, usable, full, out)
        _fill_reconstructed_integrands(
            layout,
            t,
            w,
            upper,
            lower,
            ps,
            ts,
            ws,
            usable,
            reconstructed,
            out,
            surface=surface,
        )
        if not all_active:
            for target, values in zip(outputs, out):
                target[start + np.flatnonzero(active)] = values
    return tuple(
        a.reshape(outer if i in (6, 7, 8) else outer + (levels,))
        for i, a in enumerate(outputs)
    )
