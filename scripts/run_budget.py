import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import dask
import xarray as xr

from src import (
    budget,
    cli,
    config,
    grid,
    io,
    plot_results,
    run_outputs,
    specs,
    terms,
    validate,
)
from src_arco import variables as arco_variables


@dataclass(frozen=True)
class ProductionOptions:
    output_dir: str
    init_manifest: bool
    start_year: int | None
    end_year: int | None
    year: int | None
    overwrite_output: bool


BOUND_ARGS = ("lat_min", "lat_max", "lon_min", "lon_max")


def _resolve_bbox_from_cli(args) -> tuple[float, float, float, float]:
    provided_bounds = [name for name in BOUND_ARGS if getattr(args, name) is not None]
    region = getattr(args, "region", None)

    if region is not None:
        if provided_bounds:
            flags = ", ".join(f"--{name.replace('_', '-')}" for name in provided_bounds)
            raise ValueError(
                f"--region cannot be combined with explicit bbox flags: {flags}"
            )
        return config.REGIONS[region]

    if len(provided_bounds) != len(BOUND_ARGS):
        required_flags = ", ".join(f"--{name.replace('_', '-')}" for name in BOUND_ARGS)
        raise ValueError(
            f"Provide --region or all explicit bbox flags: {required_flags}"
        )

    lat_min, lat_max, lon_min, lon_max = (
        float(getattr(args, name)) for name in BOUND_ARGS
    )
    return lat_min, lat_max, lon_min, lon_max


def build_request_from_cli(args) -> specs.DomainRequest:
    zg_bottom = (
        args.zg_bottom if args.zg_bottom is not None else config.DEFAULT_ZG_BOT_MODE
    )
    zg_bottom_pressure = (
        args.zg_bottom_pa if args.zg_bottom_pa is not None else config.DEFAULT_ZG_BOT_PA
    )
    if zg_bottom == "surface_pressure":
        zg_bottom_pressure = None

    bbox = _resolve_bbox_from_cli(args)
    return specs.DomainRequest(
        bbox=bbox,
        margin_n=args.margin_n
        if args.margin_n is not None
        else config.DEFAULT_MARGIN_N,
        zg_top_pressure=args.zg_top_pa
        if args.zg_top_pa is not None
        else config.DEFAULT_ZG_TOP_PA,
        zg_bottom=zg_bottom,
        zg_bottom_pressure=zg_bottom_pressure,
    )


def build_surface_behaviour_from_cli(args) -> specs.SurfaceBehaviour:
    comparison = build_advection_comparison_from_cli(args)
    if comparison is not None:
        return specs.SurfaceBehaviour(
            allow_bottom_overflow=args.allow_bottom_overflow
            if args.allow_bottom_overflow is not None
            else config.DEFAULT_ALLOW_BOTTOM_OVERFLOW,
            use_surface_variables=False,
            surface_variable_mode="none",
        )
    use_surface_variables = (
        args.use_surface_variables
        if args.use_surface_variables is not None
        else config.DEFAULT_USE_SURFACE_VARIABLES
    )

    if (use_surface_variables) and (
        (args.surface_variable_mode is None or args.surface_variable_mode == "none")
        and config.DEFAULT_SURFACE_VARIABLE_MODE == "none"
    ):
        raise ValueError(
            "surface_variable_mode must be set when use_surface_variables is True"
        )

    return specs.SurfaceBehaviour(
        allow_bottom_overflow=args.allow_bottom_overflow
        if args.allow_bottom_overflow is not None
        else config.DEFAULT_ALLOW_BOTTOM_OVERFLOW,
        use_surface_variables=use_surface_variables,
        surface_variable_mode=args.surface_variable_mode
        if args.surface_variable_mode is not None
        else config.DEFAULT_SURFACE_VARIABLE_MODE,
    )


def build_advection_comparison_from_cli(args) -> specs.AdvectionComparisonSpec | None:
    preset = getattr(args, "advection_comparison", None)
    method = getattr(args, "vertical_gradient_method", None)
    if preset is None:
        if method is not None:
            raise ValueError(
                "--vertical-gradient-method requires --advection-comparison."
            )
        return None
    if (
        getattr(args, "use_surface_variables", None) is not None
        or getattr(args, "surface_variable_mode", None) is not None
    ):
        raise ValueError(
            "Comparison selects per-method surface policies; omit legacy surface flags."
        )
    return specs.AdvectionComparisonSpec(
        gradient=specs.GradientAdvectionSpec(vertical_method=method or "Q"),
        preset=preset,
    )


def build_input_requirements_from_cli(args) -> specs.InputRequirements:
    comparison = build_advection_comparison_from_cli(args)
    if comparison is not None:
        return comparison.input_requirements
    surface = build_surface_behaviour_from_cli(args)
    if surface.use_surface_variables and surface.surface_variable_mode != "combined":
        raise ValueError(
            "Enabled surface variables currently require --surface-variable-mode combined."
        )
    return specs.InputRequirements(
        winds="faces",
        surface_fields=surface.use_surface_variables,
        pressure_view="core",
    )


def build_data_source_from_cli(
    args,
    *,
    use_default_time_window: bool = True,
) -> specs.DataSourceConfig:
    time_start = args.time_start
    time_end = args.time_end
    if use_default_time_window:
        time_start = time_start if time_start is not None else config.DEFAULT_TIME_START
        time_end = time_end if time_end is not None else config.DEFAULT_TIME_END

    if args.data_source == "local_era5":
        local_data_path = args.local_data_path or config.DEFAULT_LOCAL_PATH
        if local_data_path is None:
            raise ValueError(
                "Local ERA5 runs require --local-data-path or EHB_DATA_ROOT."
            )
        return specs.DataSourceConfig(
            kind="local_era5",
            path_data=local_data_path,
            time_start=time_start,
            time_end=time_end,
        )
    elif args.data_source == "arco_era5":
        return specs.DataSourceConfig(
            kind="arco_era5",
            arco_path=config.DEFAULT_ARCO_PATH,
            time_start=time_start,
            time_end=time_end,
        )
    elif args.data_source == "staged_arco_cache":
        if args.staged_cache_root is None:
            raise ValueError(
                "--data-source staged_arco_cache requires --staged-cache-root."
            )
        return specs.DataSourceConfig(
            kind="staged_arco_cache",
            staged_cache_root=args.staged_cache_root,
            time_start=time_start,
            time_end=time_end,
        )
    else:
        raise ValueError(f"Unsupported data source: {args.data_source}")


def build_runtime_controls_from_cli(args) -> tuple[bool, bool]:
    diagnostic_plots = (
        args.diagnostic_plots
        if args.diagnostic_plots is not None
        else config.DEFAULT_DIAGNOSTIC_PLOTS
    )
    constant_temperature_test = (
        args.constant_temperature_test
        if args.constant_temperature_test is not None
        else config.DEFAULT_CONSTANT_TEMPERATURE_TEST
    )
    return diagnostic_plots, constant_temperature_test


def build_production_options_from_cli(args) -> ProductionOptions | None:
    if args.production_output_dir is None:
        if (
            args.init_production_manifest
            or args.production_start_year is not None
            or args.production_end_year is not None
        ):
            raise ValueError(
                "Production CLI arguments require --production-output-dir."
            )
        if args.overwrite_output and not args.write_netcdf:
            raise ValueError(
                "--overwrite-output requires --write-netcdf or --production-output-dir."
            )
        return None

    if args.output_root is not None:
        raise ValueError(
            "--output-root cannot be combined with --production-output-dir."
        )

    if args.write_netcdf:
        raise ValueError(
            "--write-netcdf cannot be combined with --production-output-dir."
        )

    if args.init_production_manifest:
        if args.production_start_year is None or args.production_end_year is None:
            raise ValueError(
                "--init-production-manifest requires --production-start-year and --production-end-year."
            )
        if args.production_start_year > args.production_end_year:
            raise ValueError(
                "--production-start-year cannot exceed --production-end-year."
            )
        return ProductionOptions(
            output_dir=args.production_output_dir,
            init_manifest=True,
            start_year=args.production_start_year,
            end_year=args.production_end_year,
            year=None,
            overwrite_output=args.overwrite_output,
        )

    if args.production_start_year is not None or args.production_end_year is not None:
        raise ValueError(
            "--production-start-year and --production-end-year are only valid with --init-production-manifest."
        )

    return ProductionOptions(
        output_dir=args.production_output_dir,
        init_manifest=False,
        start_year=None,
        end_year=None,
        year=run_outputs.resolve_production_year(
            time_start=args.time_start,
            time_end=args.time_end,
        ),
        overwrite_output=args.overwrite_output,
    )


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    value = env.get(name)
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}.") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be at least 1, got {parsed}.")
    return parsed


def build_dask_threaded_config(
    env: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Build the in-process Dask runtime used by budget calculations.

    Budget jobs run on one scheduler node. The threaded scheduler executes the
    existing lazy graph in that process, avoiding redundant serialization of
    the full graph through a local distributed scheduler and its workers.
    """
    active_env = os.environ if env is None else env
    return {
        "scheduler": "threads",
        "num_workers": _env_int(active_env, "EHB_DASK_N_WORKERS", 4),
    }


def configure_dask_runtime(
    env: Mapping[str, str] | None = None,
) -> dict[str, object]:
    threaded_config = build_dask_threaded_config(env)
    dask.config.set(threaded_config)
    print(
        "[info] using dask "
        f"{threaded_config['scheduler']} scheduler "
        f"with num_workers={threaded_config['num_workers']}"
    )
    return threaded_config


def main(args=None) -> None:
    if args is None:
        args = cli.parse_args()
    request = build_request_from_cli(args)
    comparison = build_advection_comparison_from_cli(args)
    if args.include_benchmark_variables:
        terms.require_full_column_benchmark_domain(request)
    SurfaceSpecs = build_surface_behaviour_from_cli(args)
    diagnostic_plots, constant_temperature_test = build_runtime_controls_from_cli(args)
    production_options = build_production_options_from_cli(args)
    git_provenance = run_outputs.resolve_git_provenance(PROJECT_ROOT)
    ad_hoc_run_paths: run_outputs.RunPaths | None = None
    production_paths: run_outputs.ProductionPaths | None = None
    plot_dir: str
    yearly_output_path: str | None = None
    ad_hoc_output_path: str | None = None
    constant_t_output_path: str | None = None

    if production_options is not None and production_options.init_manifest:
        SourceCfg = build_data_source_from_cli(args, use_default_time_window=False)
        production_paths = run_outputs.prepare_production_paths(
            production_options.output_dir
        )
        manifest_path = run_outputs.write_production_manifest(
            production_paths,
            production_start_year=production_options.start_year,  # type: ignore[arg-type]
            production_end_year=production_options.end_year,  # type: ignore[arg-type]
            request=request,
            source_spec=SourceCfg,
            surface_behaviour=SurfaceSpecs,
            git_provenance=git_provenance,
            cli_args=vars(args),
        )
        print(f"Saved production manifest to {manifest_path}")
        return

    SourceCfg = build_data_source_from_cli(args)

    if production_options is not None:
        production_paths = run_outputs.prepare_production_paths(
            production_options.output_dir,
            year=production_options.year,
        )
        manifest_path = run_outputs.require_production_manifest(production_paths)
        yearly_output_path = run_outputs.require_output_path(
            production_paths.output_path,
            overwrite=production_options.overwrite_output,
        )
        if production_paths.plot_dir is None:
            raise ValueError(
                "Production yearly runs require a year-specific plot directory."
            )
        plot_dir = production_paths.plot_dir
        print(f"Using production manifest {manifest_path}")
        print(f"Saving yearly output to {yearly_output_path}")
        print(f"Saving plots to {plot_dir}")
    else:
        output_root = args.output_root or config.DEFAULT_OUTPUT_ROOT
        ad_hoc_run_paths = run_outputs.prepare_run_paths(output_root)
        plot_dir = ad_hoc_run_paths.plot_dir
        if args.write_netcdf:
            ad_hoc_output_path = run_outputs.require_output_path(
                ad_hoc_run_paths.output_path,
                overwrite=args.overwrite_output,
            )
            if constant_temperature_test:
                constant_t_output_path = run_outputs.require_output_path(
                    ad_hoc_run_paths.constant_t_output_path,
                    overwrite=args.overwrite_output,
                )
            print(f"Saving ad hoc output to {ad_hoc_output_path}")
            if constant_t_output_path is not None:
                print(f"Saving constant-temperature output to {constant_t_output_path}")
        print(f"Saving plots to {plot_dir}")

    ds_merged = io.load_dataset(
        SourceCfg,
        SurfaceSpecs,
        request,
        requirements=build_input_requirements_from_cli(args),
    )

    # Validate merged dataset against strict schema
    validate.validate_schema(ds_merged)

    ds_bench = None
    if args.include_benchmark_variables:
        if SourceCfg.kind == "arco_era5":
            ds_bench = io.load_arco_benchmark_fluxes(
                SourceCfg, arco_variables.ARCO_BENCHMARK_VAR_MAP
            )
        elif SourceCfg.kind == "staged_arco_cache":
            ds_bench = io.load_staged_arco_benchmark_fluxes(SourceCfg, request)

    # print(ds_bench)
    # print(ds_bench['Fx_mass'].sel(lon=360-130, lat=50, method='nearest').values) #type: ignore
    # print(ds_bench['Fx_heat'].sel(lon=360-130, lat=50, method='nearest').values) #type: ignore

    # Determine domain extent based on grid and config margin
    comparison_kwargs = {}
    if comparison is None:
        ds_domain, ds_halo, DomainSpecs = grid.determine_domain(
            ds_merged, request, eager_loading=True
        )
    else:
        views = grid.build_budget_views(ds_merged, request)
        ds_domain, ds_halo, DomainSpecs = views.core, views.halo, views.domain
        comparison_kwargs = {
            "comparison": comparison,
            "gradient_support": views.support,
        }

    print("Proceeding with", DomainSpecs)

    if production_options is None:
        if ad_hoc_run_paths is None:
            raise ValueError("Ad hoc runs require resolved run paths.")
        metadata_path = run_outputs.write_run_info(
            ad_hoc_run_paths,
            request=request,
            source_spec=SourceCfg,
            domain_spec=DomainSpecs,
            surface_behaviour=SurfaceSpecs,
            git_provenance=git_provenance,
            cli_args=vars(args),
        )
        print(f"Saved run metadata to {metadata_path}")

    result = budget.calculate_budget(
        ds_domain,
        ds_halo,
        DomainSpecs,
        SurfaceSpecs,
        integral_diagnostics_flag=True,
        plot_dir=plot_dir,
        plot_flag=diagnostic_plots,
        benchmark_ds=ds_bench,
        **comparison_kwargs,
    )  # already computed before returning

    if production_options is not None:
        if yearly_output_path is None:
            raise ValueError("Production yearly runs require a resolved output path.")
        yearly_output_path = run_outputs.write_budget_result(
            result,
            yearly_output_path,
            overwrite=False,
        )
        print(f"Saved yearly output to {yearly_output_path}")
    elif ad_hoc_output_path is not None:
        ad_hoc_output_path = run_outputs.write_budget_result(
            result,
            ad_hoc_output_path,
            overwrite=False,
        )
        print(f"Saved ad hoc output to {ad_hoc_output_path}")

    if diagnostic_plots:
        plot_results.plot_budget_terms_hourly(
            result, smoothing_window=1, plot_dir=plot_dir
        )
        plot_results.plot_budget_terms_hourly(
            result, smoothing_window=24, plot_dir=plot_dir
        )
        plot_results.plot_budget_terms_day_bin(result, plot_dir=plot_dir)
        # plot_results.plot_diabatic_terms_day_bin(result, plot_dir=plot_dir)

    if constant_temperature_test:
        # testing to see if a constant temperature field, yields a net heat advection error comparable to the estimated advection error from mass continuity (delta_mass * T_scale)
        constant_t_plot_dir = plot_dir + "/constant_T"
        if diagnostic_plots:
            os.makedirs(constant_t_plot_dir, exist_ok=True)

        # ds_domain_test = ds_domain.copy(deep=True)
        # ds_domain_test['T'] = xr.full_like(ds_domain['T'], result.T_scale)

        ds_domain_test = ds_domain.assign(
            T=xr.full_like(ds_domain["T"], result.T_scale)
        )

        # ds_halo_test = ds_halo.copy(deep=True)
        # ds_halo_test['T'] = xr.full_like(ds_halo['T'], result.T_scale)

        ds_halo_test = ds_halo.assign(T=xr.full_like(ds_halo["T"], result.T_scale))

        if SurfaceSpecs.use_surface_variables or comparison is not None:
            ds_domain_test = ds_domain_test.assign(
                T2m=xr.full_like(ds_domain_test["T2m"], result.T_scale)
            )
            ds_halo_test = ds_halo_test.assign(
                T2m=xr.full_like(ds_halo_test["T2m"], result.T_scale)
            )

        constant_comparison_kwargs = dict(comparison_kwargs)
        if comparison is not None:
            support_test = views.support.assign(
                T=xr.full_like(views.support.T, result.T_scale),
                T2m=xr.full_like(views.support.T2m, result.T_scale),
            )
            constant_comparison_kwargs["gradient_support"] = support_test
        result_test = budget.calculate_budget(
            ds_domain_test,
            ds_halo_test,
            DomainSpecs,
            SurfaceSpecs,
            integral_diagnostics_flag=True,
            plot_dir=constant_t_plot_dir,
            plot_flag=diagnostic_plots,
            test_constant_T=True,
            **constant_comparison_kwargs,
        )

        if constant_t_output_path is not None:
            constant_t_output_path = run_outputs.write_budget_result(
                result_test,
                constant_t_output_path,
                overwrite=False,
            )
            print(f"Saved constant-temperature output to {constant_t_output_path}")

        if diagnostic_plots:
            plot_results.plot_budget_terms_day_bin(
                result_test, plot_dir=constant_t_plot_dir
            )
            # plot_results.plot_diabatic_terms_day_bin(result_test, plot_dir=constant_t_plot_dir)
            plot_results.plot_constant_T_results(
                result, result_test, plot_dir=constant_t_plot_dir
            )


if __name__ == "__main__":
    parsed_args = cli.parse_args()
    configure_dask_runtime()
    main(parsed_args)
