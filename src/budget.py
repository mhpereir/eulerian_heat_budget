"""
High-level orchestration (no I/O):

- assembles terms into a single output dataset
- computes residual / closure diagnostics
- exposes a stable programmatic API for scripts/CLI
"""

import os
import time
from dataclasses import dataclass

import numpy as np
import xarray as xr

from . import grid, plot_diagnostics, terms, weights
from .specs import AdvectionComparisonSpec, DomainSpec, SurfaceBehaviour


def timed_compute(name, obj):
    t0 = time.time()
    out = obj.compute()
    print(f"{name}: {time.time() - t0:.2f} s")
    return out


def describe_xarray(name, obj):
    if hasattr(obj, "data_vars"):  # Dataset
        print(f"\n{name}: DATASET")
        for v in obj.data_vars:
            arr = obj[v].data
            print(f"  {v}: shape={obj[v].shape}")
            if hasattr(arr, "chunks"):
                print(f"     chunks={arr.chunks}")
            if hasattr(arr, "__dask_graph__"):
                print(f"     ntasks={len(arr.__dask_graph__())}")
    else:  # DataArray
        arr = obj.data
        print(f"\n{name}: shape={obj.shape}")
        if hasattr(arr, "chunks"):
            print(f"  chunks={arr.chunks}")
        if hasattr(arr, "__dask_graph__"):
            print(f"  ntasks={len(arr.__dask_graph__())}")


@dataclass(frozen=True)
class BudgetContext:
    """Common geometry, mean, storage and compression for every estimate."""

    ds_horizontal_cell_areas: xr.DataArray
    ds_cell_areas: xr.Dataset
    ds_cell_volumes: xr.DataArray
    ds_weights_volumes: xr.DataArray
    ds_weights_areas: xr.Dataset
    d_dt_T: xr.DataArray
    domain_volume: xr.DataArray
    dV_dt: xr.DataArray
    domain_volume_true: xr.DataArray
    dV_dt_true: xr.DataArray
    T_domain_avg: xr.DataArray
    dT_dt: xr.DataArray
    dT_dt_2: xr.DataArray
    volume_change_storage_term: xr.DataArray
    adiabatic_term: xr.DataArray


def build_budget_context(ds_domain, ds_halo, DomainSpecs, SurfaceSpecs):
    print("Calculating cell areas")
    ds_horizontal_cell_areas = grid.get_horizontal_cell_areas(ds_domain).astype(
        "float64"
    )
    ds_vertical_cell_areas = grid.get_vertical_cell_areas(ds_halo).astype("float64")

    ds_cell_areas = xr.merge(
        [ds_horizontal_cell_areas, ds_vertical_cell_areas],
        compat="override",
        join="outer",
    )

    ds_cell_volumes = grid.get_cell_volumes(ds_domain).astype("float64")

    print("Calculating integration weights")
    ds_weights_horizontal = weights.area_weights_horizontal(ds_domain, DomainSpecs)
    ds_weights_vertical = weights.area_weights_vertical(
        ds_halo, DomainSpecs, SurfaceSpecs
    )
    ds_weights_volumes = weights.volume_weights(ds_domain, DomainSpecs, SurfaceSpecs)

    ds_weights_areas = xr.merge(
        [ds_weights_horizontal, ds_weights_vertical], compat="override", join="outer"
    )

    print("Calculating budget terms...")
    print("\t Calculating storage term")
    d_dt_T = terms.compute_storage(
        ds_domain["T"], ds_cell_volumes, ds_weights_volumes, DomainSpecs
    )

    print("\t Calculating domain volume and its time derivative")
    domain_volume = terms.compute_domain_volume(
        ds_domain, ds_cell_volumes, ds_weights_volumes, DomainSpecs
    )
    dV_dt = terms.compute_time_derivative(domain_volume)
    domain_volume_true = terms.compute_true_domain_volume(
        ds_domain, ds_horizontal_cell_areas, DomainSpecs
    )
    dV_dt_true = terms.compute_time_derivative(domain_volume_true).rename("dV_dt_true")

    print("\t Calculating domain average temperature and its time derivative")
    T_domain_avg = terms.compute_T_domain_average(
        ds_domain["T"], domain_volume, ds_cell_volumes, ds_weights_volumes, DomainSpecs
    )
    dT_dt = terms.compute_time_derivative(T_domain_avg) * domain_volume.sel(
        time=d_dt_T["time"]
    )
    dT_dt = dT_dt.sel(time=d_dt_T["time"])

    dT_dt_2 = d_dt_T - T_domain_avg.sel(time=d_dt_T["time"]) * dV_dt
    volume_change_storage_term = (T_domain_avg.sel(time=d_dt_T["time"]) * dV_dt).rename(
        "volume_change_storage_term"
    )
    volume_change_storage_term.attrs = {
        "long_name": "Calculated volume-change storage tendency",
        "units": "K m2 Pa s-1",
        "formula": "T_domain_avg * dV_dt",
    }

    adiabatic_term = terms.compute_adiabatic_term(
        ds_domain[["T", "w"]], ds_cell_volumes, ds_weights_volumes, DomainSpecs
    ).sel(time=d_dt_T.time)
    return BudgetContext(
        ds_horizontal_cell_areas,
        ds_cell_areas,
        ds_cell_volumes,
        ds_weights_volumes,
        ds_weights_areas,
        d_dt_T,
        domain_volume,
        dV_dt,
        domain_volume_true,
        dV_dt_true,
        T_domain_avg,
        dT_dt,
        dT_dt_2,
        volume_change_storage_term,
        adiabatic_term,
    )


def calculate_budget(
    ds_domain: xr.Dataset,
    ds_halo: xr.Dataset,
    DomainSpecs: DomainSpec,
    SurfaceSpecs: SurfaceBehaviour,
    integral_diagnostics_flag: bool,
    plot_dir: str,
    plot_flag: bool,
    *,
    benchmark_ds: xr.Dataset | None = None,
    test_constant_T: bool = False,
    comparison: AdvectionComparisonSpec | None = None,
    gradient_support: xr.Dataset | None = None,
) -> xr.Dataset:

    if comparison is not None:
        if (
            SurfaceSpecs.use_surface_variables
            or SurfaceSpecs.surface_variable_mode not in (None, "none")
        ):
            raise ValueError("Comparison requires the legacy default surface gate off.")
        if gradient_support is None:
            raise ValueError("Comparison requires an explicit gradient support view.")
        if not integral_diagnostics_flag:
            raise ValueError("Comparison requires face diagnostics.")
        from .gradient_advection import validate_comparison_inputs

        validate_comparison_inputs(ds_domain, ds_halo, gradient_support, DomainSpecs)

    plot_diag_path = os.path.join(plot_dir, "diagnostics")

    context = build_budget_context(ds_domain, ds_halo, DomainSpecs, SurfaceSpecs)
    ds_horizontal_cell_areas = context.ds_horizontal_cell_areas
    ds_cell_areas = context.ds_cell_areas
    ds_weights_areas = context.ds_weights_areas
    d_dt_T = context.d_dt_T
    domain_volume = context.domain_volume
    dV_dt = context.dV_dt
    domain_volume_true = context.domain_volume_true
    dV_dt_true = context.dV_dt_true
    T_domain_avg = context.T_domain_avg
    dT_dt = context.dT_dt
    dT_dt_2 = context.dT_dt_2
    volume_change_storage_term = context.volume_change_storage_term
    adiabatic_term = context.adiabatic_term
    advection_terms = terms.calculate_face_advection(
        ds_domain,
        ds_halo,
        T_domain_avg,
        ds_cell_areas,
        ds_weights_areas,
        DomainSpecs,
        SurfaceSpecs,
        diagnostics=integral_diagnostics_flag,
    )

    if plot_flag:
        advection_terms = advection_terms.sel(time=d_dt_T["time"]).compute()
    else:
        advection_terms = advection_terms.sel(time=d_dt_T["time"])

    # needed to estimate heat advection uncertainty from mass continuity
    if not test_constant_T:
        t_var = ((ds_domain["T"] - T_domain_avg) ** 2).mean(
            dim=("time", "level", "lat", "lon"),
            skipna=True,
        )
        T_scale: float = float(np.sqrt(t_var))
    else:
        t_var = (T_domain_avg).mean(
            dim=("time"),
            skipna=True,
        )
        T_scale: float = float(t_var)

    print("Is T_constant:", test_constant_T)
    print("T_scale:", T_scale)

    dH = (
        advection_terms["net_mass_advection"] - dV_dt
    ) * T_domain_avg  # mass closure residual heating

    advection_error = (
        advection_terms["net_mass_advection"] - dV_dt
    ) * T_scale  # mass * K

    # compute the residual term (diabatic term) from the scalar net advection term
    diabatic_term = terms.compute_diabatic_term(
        dT_dt, advection_terms["net_heat_advection"], adiabatic_term
    )

    print("Combining terms into output dataset")
    # combine all terms into a single output dataset
    advection_terms_out = advection_terms.rename(
        {"net_heat_advection": "advection_term"}
    )

    out = xr.merge(
        [
            xr.Dataset(
                {
                    "d_dt_T": d_dt_T.sel(time=d_dt_T["time"]),
                    "dT_dt": dT_dt.sel(time=d_dt_T["time"]),
                    "dT_dt_2": dT_dt_2.sel(time=d_dt_T["time"]),
                    "volume_change_storage_term": volume_change_storage_term,
                    "dV_dt": dV_dt.sel(time=d_dt_T["time"]),
                    "dV_dt_true": dV_dt_true.sel(time=d_dt_T["time"]),
                    "advection_error": advection_error.sel(time=d_dt_T["time"]),
                    "adiabatic_term": adiabatic_term.sel(time=d_dt_T["time"]),
                    "diabatic_term": diabatic_term.sel(time=d_dt_T["time"]),
                    "residual_heat": dH.sel(time=d_dt_T["time"]),
                    "T_domain_avg": T_domain_avg.sel(time=d_dt_T["time"]),
                    "domain_volume": domain_volume.sel(time=d_dt_T["time"]),
                    "domain_volume_true": domain_volume_true.sel(time=d_dt_T["time"]),
                    "T_scale": T_scale,
                }
            ),
            advection_terms_out,
        ],
        compat="equals",
        join="exact",
    ).compute()

    if benchmark_ds is not None:
        # need to align benchmark dataset with our ds_halo grid and time steps;
        # then we need to compute horizontal integrals of the benchmark fluxes to get them in the same form as our advection terms for comparison

        terms.require_full_column_benchmark_domain(DomainSpecs)
        benchmark_ds = grid.crop_to_target_grid(benchmark_ds, ds_halo)
        benchmark_column_ds = grid.crop_to_target_grid(benchmark_ds, ds_domain)
        benchmark_mass_fluxes, benchmark_heat_fluxes = (
            terms.compute_advective_benchmark_fluxes(
                benchmark_ds, ds_domain, DomainSpecs
            )
        )
        benchmark_diagnostic_totals = terms.compute_benchmark_diagnostic_totals(
            benchmark_mass_fluxes,
            benchmark_heat_fluxes,
            out,
            advection_terms_out,
        )
        benchmark_output_face_fluxes = terms.compute_benchmark_output_face_fluxes(
            benchmark_mass_fluxes,
            benchmark_heat_fluxes,
            out["time"],
        )
        full_column_benchmark_terms = terms.compute_full_column_benchmark_terms(
            benchmark_column_ds,
            ds_horizontal_cell_areas,
            output_time=out["time"],
            domain_volume=domain_volume_true,
            T_domain_avg=out["T_domain_avg"],
            dV_dt=out["dV_dt_true"],
            benchmark_mass_flux_net=benchmark_diagnostic_totals[
                "benchmark_mass_flux_net"
            ],
            benchmark_heat_flux_net=benchmark_diagnostic_totals[
                "benchmark_heat_flux_net"
            ],
        )
        calculated_diabatic_physical = (
            out["diabatic_term"] - out["residual_heat"]
        ).rename("calculated_diabatic_term_physical")
        calculated_diabatic_physical.attrs.update(
            {
                "long_name": "Calculated physical full-temperature diabatic residual",
                "units": "K m2 Pa s-1",
                "formula": "diabatic_term - residual_heat",
            }
        )
        out = xr.merge(
            [
                out,
                benchmark_diagnostic_totals,
                benchmark_output_face_fluxes,
                full_column_benchmark_terms,
                calculated_diabatic_physical,
            ],
            compat="equals",
            join="exact",
        ).compute()

    if comparison is not None:
        from .gradient_advection import assemble_advection_comparison

        out = assemble_advection_comparison(
            out,
            ds_domain,
            ds_halo,
            gradient_support,
            DomainSpecs,
            SurfaceSpecs,
            context,
            comparison,
        ).compute()
        if benchmark_ds is not None:
            from .advection_benchmark import add_advection_benchmark

            out = add_advection_benchmark(out, DomainSpecs)
        if plot_flag:
            plot_diagnostics.plot_advection_comparison(out, plot_diag_path)
            if benchmark_ds is not None:
                from .advection_benchmark import plot_advection_benchmark

                plot_advection_benchmark(out, plot_diag_path)

    print("Plotting diagnostics...")
    if plot_flag:
        os.makedirs(plot_diag_path, exist_ok=True)
        # plot diagnostics for advective integrals
        if (
            benchmark_ds is None
        ):  # fig1 comes from either this function, or benchmark_mass_continity
            plot_diagnostics.fig1_mass_continuity(
                out["dV_dt"], advection_terms_out, plot_diag_path
            )
        plot_diagnostics.fig2_mass_advection_residual_timeseries(
            advection_terms_out, out["dV_dt"], out["domain_volume"], plot_diag_path
        )
        plot_diagnostics.fig3_advection_components_timeseries(
            advection_terms_out,
            out["dV_dt"],
            out["advection_error"],
            out["domain_volume"],
            plot_diag_path,
        )
        plot_diagnostics.fig4_temperature_derivative_timeseries(
            out["d_dt_T"],
            out["dT_dt"],
            out["dT_dt_2"],
            out["domain_volume"],
            plot_diag_path,
        )

        if benchmark_ds is not None:
            plot_diagnostics.fig1_benchmark_mass_continuity(
                out["dV_dt"],
                advection_terms_out,
                out["dV_dt_true"],
                out["benchmark_mass_flux_net"],
                plot_diag_path,
            )
            plot_diagnostics.fig5_benchmark_comparison(
                benchmark_mass_fluxes,
                benchmark_heat_fluxes,
                out,
                advection_terms_out,
                plot_diag_path,
            )  # type: ignore
            plot_diagnostics.fig6_benchmark_heating_comparison(
                out,
                plot_diag_path,
            )

    return out
