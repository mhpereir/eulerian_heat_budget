"""Elementary gradient output metadata and downstream integrated groups.

Gradient directions are volume integrals, not control-volume faces. All
groups retain integrated heat units; normalize with 3600 / domain_volume
only when converting to K h-1 in a downstream product.
"""

from __future__ import annotations

import json

import numpy as np
import xarray as xr

HEAT_UNITS = "K m2 Pa s-1"
COMPONENT_SCHEMA_VERSION = "1"
GRADIENT_COMPONENTS = (
    "zonal_gradient_advection_term",
    "meridional_gradient_advection_term",
    "vertical_gradient_advection_term",
)
BOUNDARY_MOTION = "surface_anomaly_motion_term"
VOLUME_TOTAL = "gradient_advection_term"
BUDGET_TOTAL = "gradient_advection_with_boundary_term"
HORIZONTAL_GROUP = "horizontal_gradient_advection_term"


def gradient_component_metadata():
    """Flat, NetCDF-safe metadata also recorded in run_info.json."""
    return {
        "gradient_component_schema_version": COMPONENT_SCHEMA_VERSION,
        "gradient_component_variables": json.dumps(GRADIENT_COMPONENTS),
        "gradient_boundary_motion_variable": BOUNDARY_MOTION,
        "gradient_volume_total_variable": VOLUME_TOTAL,
        "gradient_budget_total_variable": BUDGET_TOTAL,
        "gradient_component_normalization": "3600 / domain_volume converts to K h-1",
    }


def gradient_variable_metadata():
    """Describe primitive terms separately from totals and compatibility groups."""
    fields = {
        GRADIENT_COMPONENTS[0]: (
            "G_x",
            "directional_advection",
            "-integral_V u * dT_prime/dx dA dp",
            "zonal",
        ),
        GRADIENT_COMPONENTS[1]: (
            "G_y",
            "directional_advection",
            "-integral_V v * dT_prime/dy dA dp",
            "meridional",
        ),
        GRADIENT_COMPONENTS[2]: (
            "G_v",
            "directional_advection",
            "-integral_V omega * dT_prime/dp dA dp",
            "vertical",
        ),
        BOUNDARY_MOTION: (
            "B_prime",
            "boundary_motion",
            "integral_A T_prime_surface * q_s dA",
            None,
        ),
        VOLUME_TOTAL: ("G", "volume_advection_total", "G_x + G_y + G_v", None),
        BUDGET_TOTAL: ("G_plus_B_prime", "budget_advection_total", "G + B_prime", None),
        HORIZONTAL_GROUP: ("G_h", "compatibility_group", "G_x + G_y", "horizontal"),
    }
    result = {}
    for name, (symbol, role, formula, direction) in fields.items():
        attrs = {
            "units": HEAT_UNITS,
            "budget_symbol": symbol,
            "budget_component_role": role,
            "component_formula": formula,
            "positive_convention": "positive contribution warms the domain mean",
        }
        if direction is not None:
            attrs["component_direction"] = direction
        result[name] = attrs
    return result


def annotate_gradient_components(ds):
    """Return a shallow copy with component attributes; leave all values intact."""
    required = (*GRADIENT_COMPONENTS, BOUNDARY_MOTION, VOLUME_TOTAL, BUDGET_TOTAL)
    missing = set(required) - set(ds)
    if missing:
        raise ValueError(f"Missing gradient output fields: {sorted(missing)}")
    out = ds.copy(deep=False)
    for name, attrs in gradient_variable_metadata().items():
        if name in out:
            out[name].attrs.update(attrs)
    return out


def grouped_gradient_advection(ds, *, include_compression=False):
    """Derive signed groups from primitive series, independently of saved totals.

    The optional vertical_with_compression is G_v + C. Boundary motion B'
    remains separate. Historical comparison files without schema metadata are
    supported; their gradient components already use the integrated units.
    """
    version = ds.attrs.get("gradient_component_schema_version")
    if version not in (None, COMPONENT_SCHEMA_VERSION):
        raise ValueError(f"Unsupported gradient component schema: {version!r}")
    names = [*GRADIENT_COMPONENTS, BOUNDARY_MOTION]
    if include_compression:
        names.append("adiabatic_term")
    missing = set(names) - set(ds)
    if missing:
        raise ValueError(f"Missing gradient grouping inputs: {sorted(missing)}")
    if "time" not in ds.coords or ds.time.dims != ("time",):
        raise ValueError("Gradient components require a common time coordinate.")
    if (
        not ds.get_index("time").is_unique
        or not ds.get_index("time").is_monotonic_increasing
    ):
        raise ValueError("Gradient component time must be unique and increasing.")
    for name in names:
        value = ds[name]
        if value.dims != ("time",):
            raise ValueError(
                f"Gradient grouping input {name} must have dimensions (time,)."
            )
        if not bool(np.isfinite(value).all()):
            raise ValueError(f"Nonfinite gradient grouping input: {name}")
        # C is the shared legacy integral, whose inherited raw attrs are retained.
        if name != "adiabatic_term" and value.attrs.get("units") != HEAT_UNITS:
            raise ValueError(f"Expected integrated heat units on {name}: {HEAT_UNITS}")
    x, y, vertical = (ds[name] for name in GRADIENT_COMPONENTS)
    horizontal = x + y
    volume = horizontal + vertical
    boundary = ds[BOUNDARY_MOTION]
    values = {
        "zonal": x,
        "meridional": y,
        "horizontal": horizontal,
        "vertical": vertical,
        "volume_total": volume,
        "boundary_motion": boundary,
        "total": volume + boundary,
    }
    if include_compression:
        values["vertical_with_compression"] = vertical + ds.adiabatic_term
    out = xr.Dataset(values)
    for name in out:
        out[name].attrs = {
            "long_name": f"Gradient budget {name.replace('_', ' ')}",
            "units": HEAT_UNITS,
            "advection_method": "gradient",
        }
    out.attrs["normalization"] = "3600 / domain_volume converts to K h-1"
    return out
