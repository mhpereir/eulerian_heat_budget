"""Shared ARCO ERA5 variable maps for online staging and offline cache reads."""

from __future__ import annotations

ARCO_CORE_VAR_MAP = {
    "temperature": "T",
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
    "vertical_velocity": "w",
    "surface_pressure": "sp",
}

ARCO_SURFACE_VAR_MAP = {
    "2m_temperature": "T2m",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
}
SURFACE_VAR_NAMES = tuple(ARCO_SURFACE_VAR_MAP.values())


def staging_variable_map(
    *, include_benchmark_variables: bool = False
) -> dict[str, str]:
    """Both acquisition modes always retrieve the three surface diagnostics."""
    result = {**ARCO_CORE_VAR_MAP, **ARCO_SURFACE_VAR_MAP}
    if include_benchmark_variables:
        result.update(ARCO_BENCHMARK_VAR_MAP)
    return result


def stored_variable_names(cube_mode: str) -> tuple[str, ...]:
    if cube_mode == "flux-cube":
        winds = ("u_wall", "v_wall")
    elif cube_mode == "full-cube":
        winds = ("u", "v")
    else:
        raise ValueError(f"Unsupported cube_mode: {cube_mode!r}")
    return ("T", "w", "sp", *winds, *SURFACE_VAR_NAMES)


ARCO_ADVECTIVE_BENCHMARK_VAR_MAP = {
    "vertical_integral_of_eastward_heat_flux": "Fx_heat",
    "vertical_integral_of_northward_heat_flux": "Fy_heat",
    "vertical_integral_of_eastward_mass_flux": "Fx_mass",
    "vertical_integral_of_northward_mass_flux": "Fy_mass",
}

ARCO_COLUMN_BENCHMARK_VAR_MAP = {
    "vertical_integral_of_thermal_energy": "vithe",
    "vertical_integral_of_energy_conversion": "viec",
    "vertical_integral_of_divergence_of_thermal_energy_flux": "vithed",
    "vertical_integral_of_divergence_of_mass_flux": "vimad",
}

ARCO_BENCHMARK_VAR_MAP = {
    **ARCO_ADVECTIVE_BENCHMARK_VAR_MAP,
    **ARCO_COLUMN_BENCHMARK_VAR_MAP,
}

CORE_VAR_NAMES = tuple(ARCO_CORE_VAR_MAP.values())
ADVECTIVE_BENCHMARK_VAR_NAMES = tuple(ARCO_ADVECTIVE_BENCHMARK_VAR_MAP.values())
COLUMN_BENCHMARK_VAR_NAMES = tuple(ARCO_COLUMN_BENCHMARK_VAR_MAP.values())
BENCHMARK_VAR_NAMES = tuple(ARCO_BENCHMARK_VAR_MAP.values())
