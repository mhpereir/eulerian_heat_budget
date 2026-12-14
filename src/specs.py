"""
Docstring for eulerian_heat_budget.src.specs

Dataclasses that define the project's contracts:

- `DomainRequest`: user intent (bounds, margin, etc.)
- `DomainSpec`: resolved/validated domain (explicit bounds and metadata)

This is the home for “what the domain means” and should stay free of I/O and heavy computation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from . import config

BotMode = Literal["surface_pressure", "pressure_level"]
SourceKind = Literal["local_era5", "arco_era5", "staged_arco_cache"]
CubeMode = Literal["flux-cube", "full-cube"]
PressureCoverage = Literal["native-all", "integration"]


@dataclass(frozen=True)
class StagingSpec:
    """Acquisition choices, independent of the calculation surface gate."""

    cube_mode: CubeMode = "flux-cube"
    pressure_coverage: PressureCoverage = "native-all"

    def __post_init__(self) -> None:
        if self.cube_mode not in ("flux-cube", "full-cube"):
            raise ValueError(f"Unsupported cube_mode: {self.cube_mode!r}")
        if self.pressure_coverage not in ("native-all", "integration"):
            raise ValueError(
                f"Unsupported pressure_coverage: {self.pressure_coverage!r}"
            )


@dataclass(frozen=True)
class InputRequirements:
    """Required input coverage; no derivative or reconstruction is selected."""

    winds: Literal["faces", "full"] = "faces"
    surface_fields: bool = False
    pressure_view: Literal["core", "support"] = "core"

    def __post_init__(self) -> None:
        if self.winds not in ("faces", "full"):
            raise ValueError(f"Unsupported wind requirement: {self.winds!r}")
        if type(self.surface_fields) is not bool:
            raise ValueError("surface_fields must be a boolean")
        if self.pressure_view not in ("core", "support"):
            raise ValueError(f"Unsupported pressure_view: {self.pressure_view!r}")


DEFAULT_STAGING_SPEC = StagingSpec()
DEFAULT_INPUT_REQUIREMENTS = InputRequirements()


@dataclass(frozen=True)
class GradientAdvectionSpec:
    """Versioned first experiment. Method I and height corrections are deferred."""

    vertical_method: str = "Q"
    horizontal_policy: str = "native_horizontal_with_terrain_exposure"
    surface_proxy_policy: str = "near_surface_proxy"
    surface_height_correction: str = "none"
    minimum_surface_separation_pa: float = 1.0

    def __post_init__(self) -> None:
        for name, expected in (
            ("vertical_method", "Q"),
            ("horizontal_policy", "native_horizontal_with_terrain_exposure"),
            ("surface_proxy_policy", "near_surface_proxy"),
            ("surface_height_correction", "none"),
        ):
            if getattr(self, name) != expected:
                raise ValueError(f"Unsupported {name}: {getattr(self, name)!r}")
        if self.minimum_surface_separation_pa != 1.0:
            raise ValueError("The Q-v1 surface donor separation is fixed at 1 Pa.")


@dataclass(frozen=True)
class AdvectionComparisonSpec:
    """Explicit opt-in; legacy flux without surface data remains the default."""

    gradient: GradientAdvectionSpec = field(default_factory=GradientAdvectionSpec)
    preset: str = "flux-gradient-surface"

    def __post_init__(self) -> None:
        if self.preset not in ("flux-gradient", "flux-gradient-surface"):
            raise ValueError(f"Unsupported advection comparison: {self.preset!r}")

    @property
    def include_surface_flux(self) -> bool:
        return self.preset == "flux-gradient-surface"

    @property
    def input_requirements(self) -> InputRequirements:
        return InputRequirements(
            winds="full", surface_fields=True, pressure_view="support"
        )


@dataclass(frozen=True)
class DataSourceConfig:
    kind: SourceKind

    # local
    path_data: str | None = None

    # ARCO
    arco_path: str | None = None
    arco_storage_token: str = config.DEFAULT_ARCO_TOKEN
    chunks_time: int = config.n_time  # number of time steps per chunk in ARCO dataset; used to optimize chunking for loading time slices

    # staged ARCO cache
    staged_cache_root: str | None = None

    # common selection
    time_start: str | None = None
    time_end: str | None = None


@dataclass(frozen=True)
class DomainRequest:
    # User intent
    bbox: tuple[
        float, float, float, float
    ]  # (lat_min, lat_max, lon_min, lon_max) BEFORE margin/snap
    margin_n: int

    # Vertical intent (Pa)
    zg_top_pressure: float
    zg_bottom: BotMode
    zg_bottom_pressure: float | None


@dataclass(frozen=True)
class SurfaceBehaviour:
    # How to handle surface variables in the budget calculations
    allow_bottom_overflow: bool  # when surface pressure > lowest pressure level, allow weights >1 (True) or cap weights at 1 (False)
    use_surface_variables: bool  # whether to include surface variables (T2m, u10, v10) in budget calculations; else use lowest model level variables
    surface_variable_mode: Literal["none", "combined", "diagnostic_only"] | None


@dataclass(frozen=True)
class DomainSpec:
    # Resolved bounds actually used
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    zg_top_pressure: float
    zg_bottom: BotMode
    zg_bottom_pressure: float | None

    def validate(self) -> None:
        if self.lat_min > self.lat_max:
            raise ValueError("lat_min > lat_max")
        if self.lon_min > self.lon_max:
            raise ValueError("lon_min > lon_max")
        if self.zg_bottom == "pressure_level" and self.zg_bottom_pressure is None:
            raise ValueError(
                "zg_bottom_pressure must be set when zg_bottom='pressure_level'"
            )
        if self.zg_bottom == "surface_pressure" and self.zg_bottom_pressure is not None:
            raise ValueError(
                "zg_bottom_pressure must be None when zg_bottom='surface_pressure'"
            )
