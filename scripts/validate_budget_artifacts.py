#!/usr/bin/env python3
"""Validate EHB run-budget artifacts and optionally compare a reference run."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import xarray as xr
from PIL import Image

SOURCE_ROOT = Path(__file__).resolve().parents[1]


class ArtifactValidationError(RuntimeError):
    """Raised when a run-budget artifact violates its acceptance contract."""


@dataclass(frozen=True)
class ValidationProfile:
    time_start: str
    time_end: str
    time_count: int
    input_start: str
    input_end: str
    zg_top_pressure: float
    zg_bottom: str
    zg_bottom_pressure: float | None
    allow_bottom_overflow: bool
    benchmark_variables: bool
    png_count: int
    required_pngs: tuple[str, ...]
    advection_comparison: bool = False
    comparison_preset: str = "flux-gradient-surface"


PROFILES = {
    "fixed-500-300-1941": ValidationProfile(
        time_start="1941-05-01T01:00:00",
        time_end="1941-08-31T23:00:00",
        time_count=2951,
        input_start="1941-05-01T00:00:00",
        input_end="1941-09-01T00:00:00",
        zg_top_pressure=30000.0,
        zg_bottom="pressure_level",
        zg_bottom_pressure=50000.0,
        allow_bottom_overflow=False,
        benchmark_variables=False,
        png_count=10,
        required_pngs=(
            "fig2_mass_residual_time_series.png",
            "fig2.2_mass_advection_terms_timeseries.png",
        ),
    ),
    "fixed-500-300-2021": ValidationProfile(
        time_start="2021-05-01T01:00:00",
        time_end="2021-08-31T23:00:00",
        time_count=2951,
        input_start="2021-05-01T00:00:00",
        input_end="2021-09-01T00:00:00",
        zg_top_pressure=30000.0,
        zg_bottom="pressure_level",
        zg_bottom_pressure=50000.0,
        allow_bottom_overflow=False,
        benchmark_variables=False,
        png_count=10,
        required_pngs=(
            "fig2_mass_residual_time_series.png",
            "fig2.2_mass_advection_terms_timeseries.png",
        ),
    ),
    "full-column-benchmark-1941": ValidationProfile(
        time_start="1941-06-01T01:00:00",
        time_end="1941-08-31T22:00:00",
        time_count=2206,
        input_start="1941-06-01T00:00:00",
        input_end="1941-08-31T23:00:00",
        zg_top_pressure=100.0,
        zg_bottom="surface_pressure",
        zg_bottom_pressure=None,
        allow_bottom_overflow=True,
        benchmark_variables=True,
        png_count=19,
        required_pngs=(
            "fig2_mass_residual_time_series.png",
            "fig2.2_mass_advection_terms_timeseries.png",
            "fig5_benchmark_comparison.png",
            "fig6_benchmark_heating_comparison.png",
        ),
    ),
    "full-column-benchmark-2021": ValidationProfile(
        time_start="2021-06-01T01:00:00",
        time_end="2021-08-31T22:00:00",
        time_count=2206,
        input_start="2021-06-01T00:00:00",
        input_end="2021-08-31T23:00:00",
        zg_top_pressure=100.0,
        zg_bottom="surface_pressure",
        zg_bottom_pressure=None,
        allow_bottom_overflow=True,
        benchmark_variables=True,
        png_count=19,
        required_pngs=(
            "fig2_mass_residual_time_series.png",
            "fig2.2_mass_advection_terms_timeseries.png",
            "fig5_benchmark_comparison.png",
            "fig6_benchmark_heating_comparison.png",
        ),
    ),
}

CORE_REQUIRED = (
    "d_dt_T",
    "dT_dt",
    "dT_dt_2",
    "volume_change_storage_term",
    "dV_dt",
    "dV_dt_true",
    "advection_error",
    "adiabatic_term",
    "diabatic_term",
    "residual_heat",
    "T_domain_avg",
    "domain_volume",
    "domain_volume_true",
    "T_scale",
    "advection_term",
    "net_mass_advection",
    "flux_contribution_west",
    "mass_flux_contribution_west",
    "flux_contribution_east",
    "mass_flux_contribution_east",
    "flux_contribution_south",
    "mass_flux_contribution_south",
    "flux_contribution_north",
    "mass_flux_contribution_north",
    "flux_contribution_top",
    "mass_flux_contribution_top",
    "abs_mass_advection_residual_fraction",
)

COMPARISON_PNGS = ("gradient_advection_comparison.png", "gradient_terrain_exposure.png")
for _name, _bottom, _top in (
    ("gradient-fixed-500-300-2021", "pressure_level", 30000.0),
    ("gradient-surface-500-2021", "surface_pressure", 50000.0),
    ("gradient-surface-700-2021", "surface_pressure", 70000.0),
):
    _base = PROFILES["fixed-500-300-2021"]
    PROFILES[_name] = replace(
        _base,
        time_end="2021-10-31T22:00:00",
        time_count=4414,
        input_end="2021-10-31T23:00:00",
        zg_top_pressure=_top,
        zg_bottom=_bottom,
        zg_bottom_pressure=50000.0 if _bottom == "pressure_level" else None,
        allow_bottom_overflow=_bottom == "surface_pressure",
        png_count=12,
        required_pngs=(*_base.required_pngs, *COMPARISON_PNGS),
        advection_comparison=True,
    )


PROFILES["gradient-full-column-benchmark-2021"] = replace(
    PROFILES["full-column-benchmark-2021"],
    time_start="2021-05-01T01:00:00",
    time_end="2021-10-31T22:00:00",
    time_count=4414,
    input_start="2021-05-01T00:00:00",
    input_end="2021-10-31T23:00:00",
    png_count=22,
    required_pngs=(
        *PROFILES["full-column-benchmark-2021"].required_pngs,
        *COMPARISON_PNGS,
        "fig5.4_flux_gradient_advection_benchmark.png",
    ),
    advection_comparison=True,
    comparison_preset="flux-gradient",
)
PROFILES["gradient-full-column-benchmark-2021-pilot"] = replace(
    PROFILES["gradient-full-column-benchmark-2021"],
    time_end="2021-05-02T22:00:00",
    input_end="2021-05-02T23:00:00",
    time_count=46,
)


GRADIENT_COMPONENT_METADATA = {
    "gradient_component_schema_version": "1",
    "gradient_component_variables": json.dumps(
        [
            "zonal_gradient_advection_term",
            "meridional_gradient_advection_term",
            "vertical_gradient_advection_term",
        ]
    ),
    "gradient_boundary_motion_variable": "surface_anomaly_motion_term",
    "gradient_volume_total_variable": "gradient_advection_term",
    "gradient_budget_total_variable": "gradient_advection_with_boundary_term",
    "gradient_component_normalization": "3600 / domain_volume converts to K h-1",
}


def _validate_gradient_component_metadata(ds):
    """Independent component contract; unversioned historical files stay valid."""
    if "gradient_component_schema_version" not in ds.attrs:
        _require(
            not set(GRADIENT_COMPONENT_METADATA) & set(ds.attrs),
            "Incomplete gradient component metadata: missing schema version.",
        )
        return
    for name, value in GRADIENT_COMPONENT_METADATA.items():
        _require(
            ds.attrs.get(name) == value,
            f"Incorrect gradient component metadata: {name}",
        )
    roles = {
        "zonal_gradient_advection_term": ("G_x", "directional_advection", "zonal"),
        "meridional_gradient_advection_term": (
            "G_y",
            "directional_advection",
            "meridional",
        ),
        "vertical_gradient_advection_term": (
            "G_v",
            "directional_advection",
            "vertical",
        ),
        "surface_anomaly_motion_term": ("B_prime", "boundary_motion", None),
        "gradient_advection_term": ("G", "volume_advection_total", None),
        "gradient_advection_with_boundary_term": (
            "G_plus_B_prime",
            "budget_advection_total",
            None,
        ),
        "horizontal_gradient_advection_term": (
            "G_h",
            "compatibility_group",
            "horizontal",
        ),
    }
    for name, (symbol, role, direction) in roles.items():
        if name == "horizontal_gradient_advection_term" and name not in ds:
            continue
        for key, value in (
            ("budget_symbol", symbol),
            ("budget_component_role", role),
            ("component_direction", direction),
        ):
            _require(ds[name].attrs.get(key) == value, f"Incorrect {key} on {name}.")
        _require(
            bool(ds[name].attrs.get("component_formula")),
            f"Missing component formula on {name}.",
        )


def _comparison_expected_identities(ds):
    """Independent output algebra, distinct from physical closure acceptance."""
    expected = {
        "advection_flux_no_surface": ds.advection_term,
        "gradient_advection_with_boundary_term": ds.gradient_advection_term
        + ds.surface_anomaly_motion_term,
        "gradient_diabatic_term": ds.dT_dt
        - ds.gradient_advection_with_boundary_term
        - ds.adiabatic_term,
        "advection_method_difference": ds.advection_term
        - ds.gradient_advection_with_boundary_term,
        "storage_product_rule_defect": ds.dT_dt - ds.dT_dt_2,
        "boundary_volume_tendency_defect": ds.dV_dt - ds.boundary_volume_tendency,
        "advection_discrete_identity_defect": (
            ds.surface_advection_method_difference
            if "advection_flux_surface" in ds
            else ds.advection_method_difference
        )
        + ds.temperature_weighted_divergence_term
        - ds.kinematic_surface_boundary_defect_term,
    }
    if "horizontal_gradient_advection_term" in ds:
        expected["gradient_advection_term"] = (
            ds.horizontal_gradient_advection_term + ds.vertical_gradient_advection_term
        )
    if "advection_flux_surface" in ds:
        expected.update(
            {
                "diabatic_flux_surface": ds.dT_dt
                - ds.advection_flux_surface
                - ds.adiabatic_term,
                "flux_surface_effect": ds.advection_flux_surface - ds.advection_term,
                "surface_advection_method_difference": ds.advection_flux_surface
                - ds.gradient_advection_with_boundary_term,
                "advection_flux_surface": _sum_present(ds, "flux_surface_contribution"),
                "net_mass_advection_surface": _sum_present(
                    ds, "mass_surface_contribution"
                ),
            }
        )
    if "benchmark_heat_flux_net_lateral_prime" in ds:
        aligned = ds.benchmark_heat_flux_net_lateral_prime + ds.flux_contribution_top
        expected.update(
            {
                "benchmark_top_face_term": ds.flux_contribution_top,
                "benchmark_advection_top_adjusted": aligned,
                "gradient_advection_lateral_equivalent": ds.gradient_advection_with_boundary_term
                - ds.flux_contribution_top,
                "advection_flux_minus_benchmark": ds.advection_flux_no_surface
                - aligned,
                "advection_gradient_minus_benchmark": ds.gradient_advection_with_boundary_term
                - aligned,
            }
        )
    for direction in ("horizontal", "zonal", "meridional"):
        prefix = f"{direction}_terrain"
        name = f"{direction}_gradient_advection_term"
        if name in ds:
            expected[name] = (
                ds[f"{prefix}_affected_advection_term"]
                + ds[f"{prefix}_unaffected_advection_term"]
            )
        expected[f"{prefix}_affected_volume_percent"] = (
            100 * ds[f"{prefix}_affected_volume"] / ds.domain_volume
        )
    return expected


def _validate_reduction_identity(name, actual, expected, scale):
    """Independent sums use the declared geometry precision and gross magnitude.

    Summing each partition separately changes reduction order. A signed net
    can also approach zero through cancellation, so it is not a roundoff scale.
    This does not alter the strict legacy-reference or output-algebra checks.
    """
    residual = abs(actual - expected)
    tolerance = 64 * np.finfo(np.float64).eps * np.maximum(scale, 1.0)
    _require(
        bool((residual <= tolerance).all()),
        f"Reduction identity {name!r} exceeds the declared precision scale.",
    )
    return {
        "max_abs_residual": float(residual.max()),
        "tolerance": float(tolerance.max()),
    }


def _validate_comparison_dataset(ds):
    preset = ds.attrs.get("advection_comparison")
    _require(
        preset in ("flux-gradient", "flux-gradient-surface"),
        "Unknown comparison preset.",
    )
    surface_flux = preset == "flux-gradient-surface"
    required = {
        "advection_flux_no_surface",
        "horizontal_gradient_advection_term",
        "vertical_gradient_advection_term",
        "gradient_advection_term",
        "surface_anomaly_motion_term",
        "gradient_advection_with_boundary_term",
        "gradient_diabatic_term",
        "advection_method_difference",
        "gradient_covered_volume",
        "gradient_missing_volume",
        "vertical_raw_underground_donor_volume",
        "boundary_volume_tendency",
        "boundary_volume_tendency_defect",
        "storage_product_rule_defect",
        "vertical_surface_donor_gap_min",
        "vertical_surface_donor_gap_max",
        "vertical_surface_collision_count",
        "temperature_weighted_divergence_term",
        "native_surface_boundary_defect_term",
        "kinematic_surface_boundary_defect_term",
        "advection_discrete_identity_defect",
        "boundary_motion_covered_area",
        "vertical_donor_pressure_min",
        "vertical_donor_pressure_max",
        "vertical_donor_span_max",
        "vertical_donor_separation_min",
        "vertical_stencil_spacing_ratio_max",
        "surface_omega_native_minus_kinematic_mean",
        "surface_omega_native_minus_kinematic_rms",
        "surface_omega_kinematic_minus_qs_mean",
    }
    surface_fields = {
        "advection_flux_surface",
        "net_mass_advection_surface",
        "diabatic_flux_surface",
        "flux_surface_effect",
        "surface_advection_method_difference",
    }
    if surface_flux:
        required.update(surface_fields)
    else:
        _require(not surface_fields & set(ds), "Unrequested surface-flux outputs.")
        _require(
            ds.attrs.get("identity_defect_flux_reference") == "flux_no_surface",
            "Incorrect identity-defect flux reference.",
        )
    if "benchmark_heat_flux_net_lateral_prime" in ds:
        required.update(
            {
                "benchmark_top_face_term",
                "benchmark_advection_top_adjusted",
                "gradient_advection_lateral_equivalent",
                "advection_flux_minus_benchmark",
                "advection_gradient_minus_benchmark",
            }
        )
        _require(
            bool(ds.attrs.get("advection_benchmark_boundary_alignment")),
            "Missing benchmark boundary alignment.",
        )
        _require(
            bool(ds.attrs.get("advection_benchmark_coverage_limitation")),
            "Missing benchmark cap limitation.",
        )
    volume_indicators = (
        "occupied_underground_center",
        "surface_cut",
        "overflow",
        "vertical_boundary_reconstruction",
        "vertical_reduced_order",
        "vertical_centered_Q",
        "vertical_one_sided_Q",
        "vertical_two_node",
    )
    for name in volume_indicators:
        required.update((f"{name}_volume", f"{name}_volume_percent"))
    for reason in (
        "center_underground",
        "zonal_donor_underground",
        "meridional_donor_underground",
    ):
        required.add(f"horizontal_{reason}_volume")
    faces = ["west", "east", "south", "north", "top"]
    if "flux_contribution_bottom" in ds:
        faces.append("bottom")
    for face in faces if surface_flux else []:
        required.update(
            (f"flux_surface_contribution_{face}", f"mass_surface_contribution_{face}")
        )
    for direction in ("horizontal", "zonal", "meridional"):
        required.update(
            f"{direction}_terrain_{suffix}"
            for suffix in (
                "affected_volume",
                "affected_volume_percent",
                "affected_advection_term",
                "unaffected_advection_term",
                "affected_absolute_advection_term",
                "affected_absolute_percent",
            )
        )
        required.update(
            (
                f"{direction}_gradient_advection_term",
                f"{direction}_absolute_advection_term",
            )
        )
    if ds.attrs.get("gradient_component_schema_version") == "1":
        required.discard("horizontal_gradient_advection_term")
    if (
        ds.attrs.get("boundary_policy")
        == "atmospheric_fixed_slab_or_clipped_top_surface_v2"
    ):
        required.update(
            {
                "surface_top_empty_area",
                "surface_top_empty_area_percent",
                "surface_top_crossing_area",
                "surface_top_crossing_area_percent",
                "surface_top_crossing_boundary_term",
                "surface_top_crossing_absolute_boundary_term",
                "surface_top_pressure_deficit_max",
                "surface_omega_diagnostic_area",
            }
        )
    _require(
        required <= set(ds),
        f"Missing comparison variables: {sorted(required - set(ds))}",
    )
    for name, value in {
        "advection_comparison": preset,
        "advection_comparison_version": "Q-v1",
        "vertical_gradient_method": "Q",
        "vertical_derivative_backend": "numpy.gradient",
        "vertical_pressure_units": "Pa",
        "vertical_derivative_edge_order": 2,
        "surface_proxy_policy": "near_surface_proxy",
        "surface_height_correction": "none",
        "horizontal_gradient_policy": "native_horizontal_with_terrain_exposure",
        "surface_donor_minimum_separation_pa": 1.0,
    }.items():
        _require(ds.attrs.get(name) == value, f"Unexpected comparison metadata: {name}")
    _require(
        bool(ds.attrs.get("vertical_derivative_numpy_version")),
        "Missing NumPy version.",
    )
    core = json.loads(ds.attrs.get("gradient_core_levels_pa", "[]"))
    support = json.loads(ds.attrs.get("gradient_support_levels_pa", "[]"))
    mapping = json.loads(ds.attrs.get("gradient_core_support_indices", "[]"))
    _require(
        bool(core) and len(core) == len(mapping), "Missing core/support provenance."
    )
    _require(
        all(0 <= i < len(support) and support[i] == p for i, p in zip(mapping, core)),
        "Incorrect core/support mapping.",
    )
    legacy = set(json.loads(ds.attrs.get("comparison_reference_variables", "[]")))
    _require(set(CORE_REQUIRED) <= legacy, "Incomplete legacy projection.")
    _require(legacy <= set(ds), "Declared legacy projection contains missing fields.")
    _require(
        not legacy & (required | {"horizontal_gradient_advection_term"}),
        "Comparison fields cannot be legacy exemptions.",
    )
    _require(
        not any("gradient_surface_sensitivity" in name for name in ds),
        "Method I is not implemented.",
    )
    for name in set(ds) - legacy:
        _require(
            ds[name].dims == ("time",), f"Unexpected comparison dimensions: {name}."
        )
        if name not in {
            f"{direction}_terrain_affected_absolute_percent"
            for direction in ("horizontal", "zonal", "meridional")
        }:
            _require(
                bool(np.isfinite(ds[name]).all()),
                f"Nonfinite comparison field: {name}.",
            )
        expected_units = "K m2 Pa s-1"
        if name.endswith("_percent"):
            expected_units = "%"
        elif name.endswith("_volume"):
            expected_units = "m2 Pa"
        elif name.endswith("_area"):
            expected_units = "m2"
        elif (
            "donor_" in name and name.endswith(("_min", "_max"))
        ) or name == "surface_top_pressure_deficit_max":
            expected_units = "Pa"
        elif name.endswith("_count") or name == "vertical_stencil_spacing_ratio_max":
            expected_units = "1"
        elif name.startswith("surface_omega_"):
            expected_units = "Pa s-1"
        elif (
            name.startswith(("boundary_volume_tendency", "mass_surface_contribution_"))
            or name == "net_mass_advection_surface"
        ):
            expected_units = "m2 Pa s-1"
        _require(
            ds[name].attrs.get("units") == expected_units, f"Incorrect units on {name}."
        )
    _validate_gradient_component_metadata(ds)
    if (
        ds.attrs.get("boundary_policy")
        == "atmospheric_fixed_slab_or_clipped_top_surface_v2"
    ):
        _require(
            ds.attrs.get("boundary_temperature_policy")
            == "central_time_T2m_even_when_surface_above_top",
            "Missing crossing-temperature approximation policy.",
        )
        for label in ("empty", "crossing"):
            area = ds[f"surface_top_{label}_area"]
            _require(
                bool(((area >= 0) & (area <= ds.boundary_motion_covered_area)).all()),
                f"Invalid surface-top {label} area.",
            )
            _validate_identity(
                f"surface_top_{label}_area_percent",
                ds[f"surface_top_{label}_area_percent"],
                100 * area / ds.boundary_motion_covered_area,
            )
        _validate_reduction_identity(
            "surface_omega_diagnostic_area",
            ds.surface_omega_diagnostic_area,
            ds.boundary_motion_covered_area - ds.surface_top_empty_area,
            ds.boundary_motion_covered_area,
        )
        _require(
            bool((ds.surface_omega_diagnostic_area > 0).all()),
            "No occupied diagnostic area.",
        )
        _require(
            bool((ds.surface_top_pressure_deficit_max >= 0).all()),
            "Negative top pressure deficit.",
        )
        _require(
            bool((ds.surface_top_crossing_absolute_boundary_term >= 0).all()),
            "Negative absolute crossing heat.",
        )
        absolute = ds.surface_top_crossing_absolute_boundary_term
        signed = abs(ds.surface_top_crossing_boundary_term)
        _require(
            bool((signed <= absolute * (1 + 64 * np.finfo(float).eps)).all()),
            "Signed crossing heat exceeds its absolute contribution.",
        )
        _require(
            bool(((ds.surface_top_crossing_area > 0) | (absolute == 0)).all()),
            "Crossing heat requires a crossing stencil.",
        )
    identities = {}
    for name, expected in _comparison_expected_identities(ds).items():
        direction = name.removesuffix("_gradient_advection_term")
        if direction in ("horizontal", "zonal", "meridional"):
            identities[name] = _validate_reduction_identity(
                name, ds[name], expected, ds[f"{direction}_absolute_advection_term"]
            )
        else:
            identities[name] = _validate_identity(name, ds[name], expected)
    horizontal = (
        ds.zonal_gradient_advection_term + ds.meridional_gradient_advection_term
    )
    horizontal_scale = (
        ds.zonal_absolute_advection_term + ds.meridional_absolute_advection_term
    )
    if "horizontal_gradient_advection_term" in ds:
        identities["horizontal_gradient_components"] = _validate_reduction_identity(
            "horizontal_gradient_components",
            ds.horizontal_gradient_advection_term,
            horizontal,
            horizontal_scale,
        )
    else:
        identities["horizontal_gradient_partition"] = _validate_reduction_identity(
            "horizontal_gradient_partition",
            ds.horizontal_terrain_affected_advection_term
            + ds.horizontal_terrain_unaffected_advection_term,
            horizontal,
            horizontal_scale,
        )
    volume = horizontal + ds.vertical_gradient_advection_term
    volume_scale = horizontal_scale + abs(ds.vertical_gradient_advection_term)
    identities["gradient_volume_components"] = _validate_reduction_identity(
        "gradient_volume_components",
        ds.gradient_advection_term,
        volume,
        volume_scale,
    )
    identities["gradient_budget_components"] = _validate_reduction_identity(
        "gradient_budget_components",
        ds.gradient_advection_with_boundary_term,
        volume + ds.surface_anomaly_motion_term,
        volume_scale + abs(ds.surface_anomaly_motion_term),
    )
    for name in volume_indicators:
        measure = ds[f"{name}_volume"]
        _require(
            bool(((measure >= 0) & (measure <= ds.domain_volume * (1 + 1e-12))).all()),
            f"Invalid {name} volume.",
        )
        identities[f"{name}_volume_percent"] = _validate_identity(
            f"{name}_volume_percent",
            ds[f"{name}_volume_percent"],
            100 * measure / ds.domain_volume,
        )
    identities["vertical_stencil_volume_partition"] = _validate_reduction_identity(
        "vertical_stencil_volume_partition",
        ds.vertical_centered_Q_volume
        + ds.vertical_one_sided_Q_volume
        + ds.vertical_two_node_volume
        + ds.vertical_boundary_reconstruction_volume,
        ds.domain_volume,
        ds.domain_volume,
    )
    identities["vertical_reduced_order_volume"] = _validate_reduction_identity(
        "vertical_reduced_order_volume",
        ds.vertical_reduced_order_volume,
        ds.vertical_two_node_volume + ds.vertical_boundary_reconstruction_volume,
        ds.domain_volume,
    )
    for direction in ("horizontal", "zonal", "meridional"):
        prefix = f"{direction}_terrain"
        numerator = ds[f"{prefix}_affected_absolute_advection_term"]
        denominator = ds[f"{direction}_absolute_advection_term"]
        _require(
            bool(((numerator >= 0) & (numerator <= denominator * (1 + 1e-12))).all()),
            "Invalid absolute exposure sums.",
        )
        percent = ds[f"{prefix}_affected_absolute_percent"]
        positive = denominator > 0
        _require(
            bool((np.isfinite(percent) == positive).all()),
            "Undefined exposure percentage must match a zero denominator.",
        )
        _require(
            bool((np.isnan(percent) | positive).all()),
            "Undefined exposure percentages must be NaN, not infinity.",
        )
        if bool(positive.any()):
            _validate_identity(
                f"{prefix}_absolute_ratio",
                percent.where(positive, drop=True),
                (100 * numerator / denominator.where(positive)).where(
                    positive, drop=True
                ),
            )
        for suffix in ("affected_volume_percent", "affected_absolute_percent"):
            values = ds[f"{prefix}_{suffix}"]
            _require(
                bool(
                    (
                        (values >= -1e-10) & (values <= 100 + 1e-10) | np.isnan(values)
                    ).all()
                ),
                "Exposure percentage outside 0-100.",
            )
    _require(
        bool(
            (
                ds.horizontal_terrain_affected_volume
                <= ds.zonal_terrain_affected_volume
                + ds.meridional_terrain_affected_volume
                + 1e-12 * ds.domain_volume
            ).all()
        ),
        "Horizontal union exposure exceeds directional sum.",
    )
    for direction in ("zonal", "meridional"):
        _require(
            bool(
                (
                    ds.horizontal_terrain_affected_volume + 1e-12 * ds.domain_volume
                    >= ds[f"{direction}_terrain_affected_volume"]
                ).all()
            ),
            "Horizontal union exposure omits directional volume.",
        )
    for name in ("gradient_missing_volume", "vertical_raw_underground_donor_volume"):
        _require(bool((ds[name] == 0).all()), f"Nonzero {name}.")
    _validate_identity(
        "complete_gradient_volume", ds.gradient_covered_volume, ds.domain_volume
    )
    scale = 64 * np.finfo(np.float64).eps * ds.domain_volume / 3600
    _require(
        bool((abs(ds.boundary_volume_tendency_defect) <= scale).all()),
        "Boundary volume tendency mismatch.",
    )
    return identities


BENCHMARK_REQUIRED = (
    "benchmark_mass_flux_net",
    "calculated_mass_flux_net_lateral",
    "benchmark_heat_flux_net",
    "calculated_heat_flux_net_lateral_full",
    "calculated_heat_flux_net_lateral_full_benchmark_mass",
    "calculated_heat_flux_net_lateral",
    "benchmark_heat_flux_net_lateral_prime",
    "benchmark_mass_flux_north",
    "benchmark_mass_flux_south",
    "benchmark_mass_flux_east",
    "benchmark_mass_flux_west",
    "benchmark_heat_flux_north",
    "benchmark_heat_flux_south",
    "benchmark_heat_flux_east",
    "benchmark_heat_flux_west",
    "benchmark_vithe",
    "benchmark_viec",
    "benchmark_vithed",
    "benchmark_vimad",
    "benchmark_thermal_content",
    "benchmark_storage_term",
    "benchmark_T_domain_avg",
    "benchmark_mean_temperature_storage_term",
    "benchmark_volume_change_storage_term",
    "benchmark_adiabatic_term",
    "benchmark_heat_flux_divergence",
    "benchmark_heat_flux_divergence_from_walls",
    "benchmark_mass_flux_divergence",
    "benchmark_mass_flux_divergence_from_walls",
    "benchmark_mass_residual",
    "benchmark_residual_heat",
    "benchmark_diabatic_term_physical",
    "benchmark_diabatic_term",
    "calculated_diabatic_term_physical",
)

REFERENCE_RELATIVE_TOLERANCE = 1.0e-11
REFERENCE_ABSOLUTE_TOLERANCE = 1.0e-10
REFERENCE_VOLUME_DERIVATIVE_ULPS = 64.0


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArtifactValidationError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_run_info(run_dir: Path) -> dict:
    path = run_dir / "run_info.json"
    _require(
        path.is_file() and path.stat().st_size > 0, f"Missing run metadata: {path}"
    )
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _resolve_runtime_control(info: dict, name: str, default_name: str) -> dict:
    """Resolve an omitted CLI switch from its immutable source, never today's default."""
    cli_args = info.get("cli_args", {})
    _require(name in cli_args, f"Missing runtime control: {name}.")
    value = cli_args[name]
    if type(value) is bool:
        return {"value": value, "source": "cli_args"}
    _require(value is None, f"Invalid runtime control: {name}.")
    commit = info.get("git", {}).get("commit", "")
    _require(
        isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit) is not None,
        "Resolving a default requires the full recorded Git commit.",
    )
    source = f"{commit}:src/config.py"
    try:
        content = subprocess.check_output(
            ["git", "-C", str(SOURCE_ROOT), "show", source], stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError as exc:
        raise ArtifactValidationError(
            f"Cannot resolve {name}: pinned configuration {source} is unavailable."
        ) from exc
    try:
        tree = ast.parse(content)
        assignments = []
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign):
                targets = [node.target]
            elif isinstance(node, ast.Assign):
                targets = node.targets
            else:
                continue
            if any(isinstance(t, ast.Name) and t.id == default_name for t in targets):
                assignments.append(node)
        _require(
            len(assignments) == 1 and assignments[0] in tree.body,
            f"Pinned {default_name} must have one unconditional literal definition.",
        )
        value = ast.literal_eval(assignments[0].value)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ArtifactValidationError(
            f"Pinned {default_name} is not a literal Boolean."
        ) from exc
    _require(type(value) is bool, f"Pinned {default_name} is not a literal Boolean.")
    return {
        "value": value,
        "source": source,
        "configuration_sha256": hashlib.sha256(content).hexdigest(),
    }


def _validate_provenance(
    info: dict,
    profile: ValidationProfile,
    *,
    expected_commit: str,
    expected_cache: Path,
) -> dict:
    request = info.get("request", {})
    source = info.get("source_spec", {})
    surface = info.get("surface_behaviour", {})
    git = info.get("git", {})
    cli_args = info.get("cli_args", {})

    _require(request.get("bbox") == [40, 60, -130, -110], "Unexpected PNW bbox.")
    _require(request.get("margin_n") == 1, "Unexpected margin_n.")
    _require(
        request.get("zg_top_pressure") == profile.zg_top_pressure,
        "Unexpected top pressure.",
    )
    _require(request.get("zg_bottom") == profile.zg_bottom, "Unexpected bottom mode.")
    _require(
        request.get("zg_bottom_pressure") == profile.zg_bottom_pressure,
        "Unexpected fixed bottom pressure.",
    )
    _require(source.get("kind") == "staged_arco_cache", "Unexpected data source.")
    _require(
        source.get("time_start") == profile.input_start,
        "Unexpected input start time.",
    )
    _require(
        source.get("time_end") == profile.input_end,
        "Unexpected input end time.",
    )
    _require(
        Path(source.get("staged_cache_root", "")) == expected_cache,
        "Unexpected staged-cache root.",
    )
    _require(
        surface.get("allow_bottom_overflow") is profile.allow_bottom_overflow,
        "Unexpected bottom-overflow setting.",
    )
    _require(
        surface.get("use_surface_variables") is False,
        "Surface variables must be disabled.",
    )
    _require(
        surface.get("surface_variable_mode") == "none",
        "Unexpected surface-variable mode.",
    )
    _require(git.get("commit") == expected_commit, "Unexpected Git commit.")
    _require(git.get("dirty") is False, "Runtime Git checkout was dirty.")
    _require(cli_args.get("region") == "pnw_bartusek", "Unexpected region.")
    _require(
        cli_args.get("include_benchmark_variables") is profile.benchmark_variables,
        "Unexpected benchmark-variable setting.",
    )
    runtime_controls = {
        name: _resolve_runtime_control(info, name, default_name)
        for name, default_name in (
            ("diagnostic_plots", "DEFAULT_DIAGNOSTIC_PLOTS"),
            ("constant_temperature_test", "DEFAULT_CONSTANT_TEMPERATURE_TEST"),
        )
    }
    _require(
        runtime_controls["diagnostic_plots"]["value"] is True,
        "Diagnostic plots were disabled.",
    )
    _require(
        runtime_controls["constant_temperature_test"]["value"] is False,
        "Constant-temperature test was enabled.",
    )
    _require(cli_args.get("write_netcdf") is True, "NetCDF output was disabled.")
    if profile.advection_comparison:
        _require(
            cli_args.get("advection_comparison") == profile.comparison_preset,
            "Comparison preset missing from provenance.",
        )
        resolved = info.get("advection_comparison", {})
        _require(
            resolved.get("vertical_gradient_method") == "Q",
            "Resolved Q provenance missing.",
        )
        _require(
            info.get("input_requirements")
            == {"winds": "full", "surface_fields": True, "pressure_view": "support"},
            "Incorrect comparison input union.",
        )
    return runtime_controls


def _validate_identity(
    name: str,
    actual: xr.DataArray,
    expected: xr.DataArray,
) -> dict[str, float]:
    difference = np.asarray((actual - expected).values, dtype=np.float64)
    maximum = float(np.max(np.abs(difference)))
    scale = float(
        max(
            np.max(np.abs(np.asarray(actual.values, dtype=np.float64))),
            np.max(np.abs(np.asarray(expected.values, dtype=np.float64))),
            1.0,
        )
    )
    tolerance = float(max(1.0e-10, 8.0 * np.spacing(scale)))
    _require(
        maximum <= tolerance,
        f"Identity {name!r} residual {maximum:g} exceeds {tolerance:g}.",
    )
    return {"max_abs_residual": maximum, "tolerance": tolerance}


def _sum_present(ds: xr.Dataset, prefix: str) -> xr.DataArray:
    names = [
        f"{prefix}_{face}"
        for face in ("west", "east", "south", "north", "top", "bottom")
        if f"{prefix}_{face}" in ds
    ]
    _require(len(names) >= 5, f"Incomplete face-term inventory for {prefix!r}.")
    return sum((ds[name] for name in names[1:]), start=ds[names[0]])


def _validate_dataset(ds: xr.Dataset, profile: ValidationProfile) -> dict:
    required = list(CORE_REQUIRED)
    if profile.zg_bottom == "pressure_level":
        required.extend(("flux_contribution_bottom", "mass_flux_contribution_bottom"))
    if profile.benchmark_variables:
        required.extend(BENCHMARK_REQUIRED)
    missing = sorted(set(required) - set(ds.data_vars))
    _require(not missing, f"Missing required variables: {missing}")

    _require(
        ds.sizes.get("time") == profile.time_count, "Unexpected time-sample count."
    )
    time = np.asarray(ds["time"].values).astype("datetime64[ns]")
    _require(
        time[0] == np.datetime64(profile.time_start), "Unexpected first output time."
    )
    _require(
        time[-1] == np.datetime64(profile.time_end), "Unexpected last output time."
    )
    _require(
        np.all(np.diff(time) == np.timedelta64(1, "h")),
        "Output time is not regular hourly data.",
    )

    nonfinite = [
        name
        for name in ds.data_vars
        if not np.isfinite(np.asarray(ds[name].values)).all()
        and not (
            profile.advection_comparison
            and name
            in {
                f"{direction}_terrain_affected_absolute_percent"
                for direction in ("horizontal", "zonal", "meridional")
            }
        )
    ]
    _require(not nonfinite, f"Nonfinite output variables: {nonfinite}")
    _require(bool((ds["domain_volume"] > 0).all()), "domain_volume must be positive.")
    _require(
        bool((ds["domain_volume_true"] > 0).all()),
        "domain_volume_true must be positive.",
    )
    _require(
        100.0 < float(ds["T_domain_avg"].min()) < 350.0,
        "Domain-average temperature minimum is implausible.",
    )
    _require(
        100.0 < float(ds["T_domain_avg"].max()) < 350.0,
        "Domain-average temperature maximum is implausible.",
    )
    _require(0.0 < float(ds["T_scale"]) < 200.0, "T_scale is implausible.")
    _require(
        bool((ds["abs_mass_advection_residual_fraction"] >= 0).all()),
        "Absolute residual fraction is negative.",
    )

    identities = {
        "advection_from_faces": _validate_identity(
            "advection_from_faces",
            ds["advection_term"],
            _sum_present(ds, "flux_contribution"),
        ),
        "mass_advection_from_faces": _validate_identity(
            "mass_advection_from_faces",
            ds["net_mass_advection"],
            _sum_present(ds, "mass_flux_contribution"),
        ),
        "diabatic_residual": _validate_identity(
            "diabatic_residual",
            ds["diabatic_term"],
            ds["dT_dt"] - ds["advection_term"] - ds["adiabatic_term"],
        ),
        "residual_heat": _validate_identity(
            "residual_heat",
            ds["residual_heat"],
            (ds["net_mass_advection"] - ds["dV_dt"]) * ds["T_domain_avg"],
        ),
        "advection_error": _validate_identity(
            "advection_error",
            ds["advection_error"],
            (ds["net_mass_advection"] - ds["dV_dt"]) * ds["T_scale"],
        ),
        "volume_change_storage": _validate_identity(
            "volume_change_storage",
            ds["volume_change_storage_term"],
            ds["T_domain_avg"] * ds["dV_dt"],
        ),
        "mean_temperature_storage": _validate_identity(
            "mean_temperature_storage",
            ds["dT_dt_2"],
            ds["d_dt_T"] - ds["T_domain_avg"] * ds["dV_dt"],
        ),
    }

    if profile.benchmark_variables:
        benchmark_identities: dict[str, tuple[xr.DataArray, xr.DataArray]] = {
            "calculated_diabatic_physical": (
                ds["calculated_diabatic_term_physical"],
                ds["diabatic_term"] - ds["residual_heat"],
            ),
            "benchmark_heat_divergence_from_walls": (
                ds["benchmark_heat_flux_divergence_from_walls"],
                -ds["benchmark_heat_flux_net"],
            ),
            "benchmark_mass_divergence_from_walls": (
                ds["benchmark_mass_flux_divergence_from_walls"],
                -ds["benchmark_mass_flux_net"],
            ),
            "benchmark_mass_residual": (
                ds["benchmark_mass_residual"],
                ds["benchmark_mass_flux_net"] - ds["dV_dt_true"],
            ),
            "benchmark_residual_heat": (
                ds["benchmark_residual_heat"],
                ds["benchmark_mass_residual"] * ds["T_domain_avg"],
            ),
            "benchmark_diabatic_physical": (
                ds["benchmark_diabatic_term_physical"],
                ds["benchmark_storage_term"]
                + ds["benchmark_heat_flux_divergence"]
                - ds["benchmark_adiabatic_term"],
            ),
            "benchmark_diabatic_workflow": (
                ds["benchmark_diabatic_term"],
                ds["benchmark_diabatic_term_physical"] + ds["benchmark_residual_heat"],
            ),
        }
        for identity_name, (actual, expected) in benchmark_identities.items():
            identities[identity_name] = _validate_identity(
                identity_name,
                actual,
                expected,
            )

    if profile.advection_comparison:
        _require(
            ds.attrs.get("advection_comparison") == profile.comparison_preset,
            "Dataset comparison preset differs from the declared profile.",
        )
        identities.update(_validate_comparison_dataset(ds))
        if profile.zg_bottom == "pressure_level":
            _require(
                bool((ds.surface_anomaly_motion_term == 0).all()),
                "Fixed slab has nonzero B-prime.",
            )

    return {
        "time_count": profile.time_count,
        "time_start": str(time[0]),
        "time_end": str(time[-1]),
        "variable_count": len(ds.data_vars),
        "identities": identities,
        "T_domain_avg_min": float(ds["T_domain_avg"].min()),
        "T_domain_avg_max": float(ds["T_domain_avg"].max()),
        "T_scale": float(ds["T_scale"]),
    }


def _png_inventory(run_dir: Path, profile: ValidationProfile) -> list[Path]:
    plot_dir = run_dir / "plots"
    pngs = sorted(plot_dir.rglob("*.png")) if plot_dir.is_dir() else []
    _require(
        len(pngs) == profile.png_count,
        f"Expected {profile.png_count} PNGs, found {len(pngs)}.",
    )
    names = {path.name for path in pngs}
    missing = sorted(set(profile.required_pngs) - names)
    _require(not missing, f"Missing required plots: {missing}")
    _require(
        all(path.stat().st_size > 0 for path in pngs), "One or more PNGs are empty."
    )
    return pngs


def _compare_reference(
    candidate: xr.Dataset,
    candidate_pngs: list[Path],
    reference_dir: Path,
    profile: ValidationProfile,
    *,
    allow_source_provenance_difference: bool = False,
) -> dict:
    reference_path = reference_dir / "heat_budget.nc"
    _require(reference_path.is_file(), f"Missing reference NetCDF: {reference_path}")
    with xr.open_dataset(reference_path, engine="h5netcdf") as opened:
        reference = opened.load()
    if profile.advection_comparison:
        _validate_comparison_dataset(candidate)
        projection = json.loads(candidate.attrs["comparison_reference_variables"])
        _require(
            set(projection) == set(reference.data_vars),
            "Declared legacy projection differs from the reference inventory.",
        )
        global_attrs = json.loads(
            candidate.attrs["comparison_reference_global_attributes"]
        )
        candidate = candidate[projection].assign_attrs(global_attrs)
        candidate.attrs = global_attrs
    _require(
        candidate.sizes == reference.sizes,
        "Candidate dimensions differ from reference.",
    )
    _require(
        set(candidate.coords) == set(reference.coords),
        "Candidate coordinates differ from reference.",
    )
    for name in candidate.coords:
        _require(
            candidate[name].identical(reference[name]),
            f"Candidate coordinate {name!r} differs from reference.",
        )
    _require(
        set(candidate.data_vars) == set(reference.data_vars),
        "Candidate variable inventory differs from reference.",
    )
    _require(
        candidate.attrs == reference.attrs,
        "Candidate global attributes differ from reference.",
    )

    time = np.asarray(reference["time"].values).astype("datetime64[ns]")
    timestep_seconds = float(
        np.median(np.diff(time).astype("timedelta64[ns]").astype(np.float64)) / 1.0e9
    )
    volume_scale = float(
        max(
            np.max(np.abs(np.asarray(candidate["domain_volume"], dtype=np.float64))),
            np.max(np.abs(np.asarray(reference["domain_volume"], dtype=np.float64))),
        )
    )
    volume_derivative_tolerance = float(
        REFERENCE_VOLUME_DERIVATIVE_ULPS * np.spacing(volume_scale) / timestep_seconds
    )
    temperature_scale = float(
        max(
            np.max(np.abs(np.asarray(candidate["T_domain_avg"], dtype=np.float64))),
            np.max(np.abs(np.asarray(reference["T_domain_avg"], dtype=np.float64))),
        )
    )
    absolute_tolerances = {
        "dV_dt": volume_derivative_tolerance,
        "volume_change_storage_term": volume_derivative_tolerance * temperature_scale,
    }

    comparisons = {}
    numeric_arrays_identical = True
    source_provenance_differences = {}
    for name in sorted(candidate.data_vars):
        candidate_var = candidate[name]
        reference_var = reference[name]
        _require(
            candidate_var.dims == reference_var.dims,
            f"Candidate variable {name!r} dimensions differ from reference.",
        )
        _require(
            candidate_var.dtype == reference_var.dtype,
            f"Candidate variable {name!r} dtype differs from reference.",
        )
        candidate_attrs = dict(candidate_var.attrs)
        reference_attrs = dict(reference_var.attrs)
        if allow_source_provenance_difference:
            from src_arco.variables import staging_variable_map

            source_names = staging_variable_map(include_benchmark_variables=True)
            for attributes in (candidate_attrs, reference_attrs):
                if "ehb_source_variable" in attributes:
                    _require(
                        attributes["ehb_source_variable"] in source_names,
                        f"Unknown source provenance for variable {name!r}.",
                    )
            candidate_source = candidate_attrs.pop("ehb_source_variable", None)
            reference_source = reference_attrs.pop("ehb_source_variable", None)
            if candidate_source != reference_source:
                source_provenance_differences[name] = {
                    "candidate": candidate_source,
                    "reference": reference_source,
                }
        _require(
            candidate_attrs == reference_attrs,
            f"Candidate variable {name!r} attributes differ from reference.",
        )
        candidate_values = np.asarray(candidate_var.values)
        reference_values = np.asarray(reference_var.values)
        identical = bool(
            np.array_equal(candidate_values, reference_values, equal_nan=True)
        )
        numeric_arrays_identical = numeric_arrays_identical and identical
        difference = np.abs(
            candidate_values.astype(np.float64) - reference_values.astype(np.float64)
        )
        maximum_difference = float(np.max(difference))
        scale = float(
            max(
                np.max(np.abs(candidate_values.astype(np.float64))),
                np.max(np.abs(reference_values.astype(np.float64))),
                1.0,
            )
        )
        absolute_tolerance = float(
            absolute_tolerances.get(name, REFERENCE_ABSOLUTE_TOLERANCE)
        )
        tolerance = float(max(absolute_tolerance, REFERENCE_RELATIVE_TOLERANCE * scale))
        _require(
            maximum_difference <= tolerance,
            f"Candidate variable {name!r} differs from reference by "
            f"{maximum_difference:g}, which exceeds scientific tolerance {tolerance:g}.",
        )
        comparisons[name] = {
            "identical": identical,
            "max_abs_difference": maximum_difference,
            "scale": scale,
            "tolerance": tolerance,
        }

    candidate_by_name = {path.name: path for path in candidate_pngs}
    reference_by_name = {
        path.name: path for path in (reference_dir / "plots").rglob("*.png")
    }
    compared = []
    plot_comparison = {
        "performed": bool(reference_by_name),
        "reason": None,
    }
    if reference_by_name:
        for name in profile.required_pngs:
            if profile.advection_comparison and name in COMPARISON_PNGS:
                continue
            _require(name in reference_by_name, f"Reference plot is missing: {name}")
            with (
                Image.open(candidate_by_name[name]) as candidate_image,
                Image.open(reference_by_name[name]) as reference_image,
            ):
                _require(
                    np.array_equal(
                        np.asarray(candidate_image), np.asarray(reference_image)
                    ),
                    f"Candidate plot pixels differ from reference for {name}.",
                )
            compared.append(name)
    else:
        plot_comparison["reason"] = "Reference run contains no PNG plots."
    return {
        "dataset_identical": numeric_arrays_identical
        and not source_provenance_differences,
        "numeric_arrays_identical": numeric_arrays_identical,
        "metadata_identical": not source_provenance_differences,
        "source_provenance_differences": source_provenance_differences,
        "dataset_scientifically_equivalent": True,
        "relative_tolerance": REFERENCE_RELATIVE_TOLERANCE,
        "variables": comparisons,
        "pixel_identical_plots": compared,
        "plot_comparison": plot_comparison,
        "reference_netcdf_sha256": _sha256(reference_path),
    }


def validate_run(
    run_dir: Path,
    *,
    profile_name: str,
    expected_commit: str,
    expected_cache: Path,
    reference_dir: Path | None = None,
) -> dict:
    profile = PROFILES[profile_name]
    run_dir = run_dir.resolve()
    netcdf_path = run_dir / "heat_budget.nc"
    _require(
        netcdf_path.is_file() and netcdf_path.stat().st_size > 0,
        f"Missing NetCDF: {netcdf_path}",
    )
    info = _load_run_info(run_dir)
    runtime_controls = _validate_provenance(
        info,
        profile,
        expected_commit=expected_commit,
        expected_cache=expected_cache,
    )
    with xr.open_dataset(netcdf_path, engine="h5netcdf") as opened:
        dataset = opened.load()
    if profile.advection_comparison:
        if "gradient_component_schema_version" in dataset.attrs:
            for key, value in GRADIENT_COMPONENT_METADATA.items():
                _require(
                    info["advection_comparison"].get(key) == value,
                    f"Run metadata missing or incorrect gradient component contract: {key}.",
                )
        for key, value in info["advection_comparison"].items():
            _require(
                dataset.attrs.get(key) == value,
                f"Run metadata and NetCDF disagree on {key}.",
            )
    scientific = _validate_dataset(dataset, profile)
    pngs = _png_inventory(run_dir, profile)

    report = {
        "passed": True,
        "profile": profile_name,
        "run_id": info.get("run_id"),
        "commit": expected_commit,
        "run_dir": str(run_dir),
        "cache": str(expected_cache),
        "runtime_controls": runtime_controls,
        "netcdf_sha256": _sha256(netcdf_path),
        "scientific": scientific,
        "png_count": len(pngs),
        "png_sha256": {path.name: _sha256(path) for path in pngs},
    }
    if reference_dir is not None:
        report["reference_comparison"] = _compare_reference(
            dataset,
            pngs,
            reference_dir.resolve(),
            profile,
        )
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-cache", type=Path, required=True)
    parser.add_argument("--reference-run-dir", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    _require(not args.report.exists(), f"Refusing to overwrite report: {args.report}")
    try:
        report = validate_run(
            args.run_dir,
            profile_name=args.profile,
            expected_commit=args.expected_commit,
            expected_cache=args.expected_cache,
            reference_dir=args.reference_run_dir,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary preserves a failure report.
        report = {
            "passed": False,
            "profile": args.profile,
            "run_dir": str(args.run_dir),
            "error": f"{type(exc).__name__}: {exc}",
        }
        status = 1
    else:
        status = 0

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
