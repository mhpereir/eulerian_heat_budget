"""Coordinate-aware point derivatives and their horizontal terrain dependencies."""

from __future__ import annotations

import numpy as np
import xarray as xr

from .config import R_earth


def vertical_point_gradient(values, pressure_pa, *, allow_two_nodes=False):
    """Q on one validated atmospheric profile, in Pa and either pressure order.

    Two-node profiles are an explicitly requested linear boundary fallback.
    Terrain selection belongs to surface_reconstruction, before this call.
    """
    p = np.asarray(pressure_pa, dtype=np.float64)
    value = np.asarray(values, dtype=np.float64)
    if p.ndim != 1 or value.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Q requires matching one-dimensional finite pressure nodes.")
    if not np.isfinite(value).all():
        raise ValueError("Q requires finite atmospheric values.")
    dp = np.diff(p)
    if not (np.all(dp > 0) or np.all(dp < 0)) or np.any(p <= 0):
        raise ValueError("Q pressure nodes must be distinct, positive and monotonic.")
    if p.size < 3 and not (p.size == 2 and allow_two_nodes):
        raise ValueError(
            "Q requires three nodes, or an explicit two-node linear boundary."
        )
    tolerance = 64 * np.finfo(np.float64).eps * np.max(p)
    if np.min(np.abs(dp)) <= tolerance:
        raise ValueError("Q pressure nodes are numerically coincident.")
    return np.gradient(value, p, axis=0, edge_order=2 if p.size >= 3 else 1)


def coordinate_derivative(field: xr.DataArray, axis: str) -> xr.DataArray:
    """Native three-point interior derivative, including Dask chunk boundaries."""
    values = np.asarray(field[axis], dtype=np.float64)
    if (
        values.size < 3
        or not np.isfinite(values).all()
        or not np.all(np.diff(values) > 0)
    ):
        raise ValueError(
            f"{axis} derivatives require at least three increasing coordinates."
        )
    if field.chunks is not None and min(field.chunksizes[axis]) < 2:
        # Only one spatial direction is joined. Time remains bounded by input chunks.
        field = field.chunk({axis: -1})
    return field.astype("float64").differentiate(axis, edge_order=1) * (180.0 / np.pi)


def horizontal_scalar_gradient(field: xr.DataArray) -> xr.Dataset:
    """Scalar gradient at constant pressure; coordinates are degrees on input."""
    cosine = np.cos(np.deg2rad(field.lat))
    if bool((np.abs(cosine) < 1e-12).any()):
        raise ValueError("Longitude derivatives at a pole are unsupported.")
    return xr.Dataset(
        {
            "dx": coordinate_derivative(field, "lon") / (R_earth * cosine),
            "dy": coordinate_derivative(field, "lat") / R_earth,
        }
    )


def horizontal_stencil_exposure(levels: xr.DataArray, sp: xr.DataArray) -> xr.Dataset:
    """Trace actual centered donors, including fully buried halo columns.

    The evaluation center is always flagged when underground, since its wind
    and temperature represent the integrand, even on a uniform stencil whose
    central temperature coefficient is zero. Only interior core cells are used.
    """
    if not bool(np.isfinite(sp).all().compute()):
        raise ValueError("Surface pressure is missing in horizontal stencil geometry.")
    underground = levels > sp
    masks = {}
    for direction, axis in (("zonal", "lon"), ("meridional", "lat")):
        neighbor = underground.shift({axis: 1}, fill_value=False) | underground.shift(
            {axis: -1}, fill_value=False
        )
        masks[f"{direction}_donor_underground"] = neighbor
        masks[direction] = neighbor | underground
    masks["center_underground"] = underground
    masks["union"] = masks["zonal"] | masks["meridional"]
    return xr.Dataset(masks)
