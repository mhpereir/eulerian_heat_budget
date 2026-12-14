"""Compare Q and legacy flux with independent ERA5 column transports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.ticker import MaxNLocator

from .terms import require_full_column_benchmark_domain

BENCHMARK_FIELDS = {
    "benchmark_top_face_term": "flux_contribution_top",
    "benchmark_advection_top_adjusted": (
        "benchmark_heat_flux_net_lateral_prime + flux_contribution_top"
    ),
    "gradient_advection_lateral_equivalent": (
        "gradient_advection_with_boundary_term - flux_contribution_top"
    ),
    "advection_flux_minus_benchmark": (
        "advection_flux_no_surface - benchmark_advection_top_adjusted"
    ),
    "advection_gradient_minus_benchmark": (
        "gradient_advection_with_boundary_term - benchmark_advection_top_adjusted"
    ),
}


def add_advection_benchmark(ds, domain):
    """Expose top alignment explicitly; do not impose continuity or a correction."""
    require_full_column_benchmark_domain(domain)
    out = ds.copy()
    top = ds.flux_contribution_top
    benchmark = ds.benchmark_heat_flux_net_lateral_prime
    out["benchmark_top_face_term"] = top.copy(deep=False)
    out["benchmark_advection_top_adjusted"] = benchmark + top
    out["gradient_advection_lateral_equivalent"] = (
        ds.gradient_advection_with_boundary_term - top
    )
    out["advection_flux_minus_benchmark"] = ds.advection_flux_no_surface - (
        benchmark + top
    )
    out["advection_gradient_minus_benchmark"] = (
        ds.gradient_advection_with_boundary_term - (benchmark + top)
    )
    for name, formula in BENCHMARK_FIELDS.items():
        out[name].attrs = {
            "long_name": name.replace("_", " "),
            "units": "K m2 Pa s-1",
            "formula": formula,
        }
    out.attrs["advection_benchmark_boundary_alignment"] = (
        "ERA5 lateral anomaly transport plus common legacy 1 hPa top face; "
        "gradient lateral equivalent is G+Bprime minus that same top face, not Gh"
    )
    out.attrs["advection_benchmark_coverage_limitation"] = (
        "ERA5 column transports include the model-top cap above 1 hPa; "
        "top-face alignment does not remove lateral transport in that cap"
    )
    return out


def _pair_metrics(method, reference):
    method, reference = xr.align(method, reference, join="exact")
    a, b = np.asarray(method), np.asarray(reference)
    if a.size == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Benchmark metrics require complete finite hourly series.")
    difference = a - b
    rms = float(np.sqrt(np.mean(difference**2)))
    reference_rms = float(np.sqrt(np.mean(b**2)))
    correlation = (
        float(np.corrcoef(a, b)[0, 1])
        if a.size > 1 and np.std(a) > 0 and np.std(b) > 0
        else None
    )
    return {
        "count": int(a.size),
        "bias_K_per_hour": float(np.mean(difference)),
        "difference_rms_K_per_hour": rms,
        "maximum_absolute_difference_K_per_hour": float(np.max(abs(difference))),
        "reference_rms_K_per_hour": reference_rms,
        "rms_relative_percent": 100 * rms / reference_rms if reference_rms else None,
        "correlation": correlation,
    }


def advection_benchmark_metrics(ds):
    """Use one common pressure-volume normalization and explicit RMS denominators."""
    if not bool((np.isfinite(ds.domain_volume) & (ds.domain_volume > 0)).all()):
        raise ValueError("Benchmark metrics require positive finite volume.")
    rate = 3600.0 / ds.domain_volume
    reference = ds.benchmark_advection_top_adjusted * rate
    methods = {
        "flux_no_surface": ds.advection_flux_no_surface * rate,
        "gradient_surface_Q": ds.gradient_advection_with_boundary_term * rate,
    }
    result = {
        "units": "K h-1",
        "benchmark_relative_denominator": "RMS(3600 * (ERA5 lateral anomaly transport + legacy top face) / volume)",
        "method_difference_relative_denominator": "RMS(3600 * legacy no-surface flux / volume)",
        "boundary_alignment": ds.attrs["advection_benchmark_boundary_alignment"],
        "coverage_limitation": ds.attrs["advection_benchmark_coverage_limitation"],
        "whole_period": {
            name: _pair_metrics(method, reference) for name, method in methods.items()
        },
        "gradient_minus_flux": _pair_metrics(
            methods["gradient_surface_Q"], methods["flux_no_surface"]
        ),
        "top_face_rms_K_per_hour": float(
            np.sqrt(np.mean((ds.benchmark_top_face_term * rate) ** 2))
        ),
        "months": {},
    }
    for month in np.unique(ds.time.dt.strftime("%Y-%m")):
        times = ds.time.where(ds.time.dt.strftime("%Y-%m") == month, drop=True)
        result["months"][str(month)] = {
            name: _pair_metrics(method.sel(time=times), reference.sel(time=times))
            for name, method in methods.items()
        }
    return result


def plot_advection_benchmark(ds, plot_dir):
    """Both methods and their signed differences; no fitted or smoothed series."""
    destination = Path(plot_dir)
    destination.mkdir(parents=True, exist_ok=True)
    metrics = advection_benchmark_metrics(ds)
    (destination / "advection_benchmark_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    rate = 3600.0 / ds.domain_volume
    benchmark = ds.benchmark_advection_top_adjusted * rate
    fig = plt.figure(figsize=(13, 12), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=(1, 1, 1.3))
    time_axis = fig.add_subplot(gs[0, :])
    difference_axis = fig.add_subplot(gs[1, :], sharex=time_axis)
    time_axis.plot(ds.time, benchmark, color="0.25", label="ERA5 lateral + common top")
    methods = (
        ("flux_no_surface", "advection_flux_no_surface", "Legacy flux, no surface"),
        (
            "gradient_surface_Q",
            "gradient_advection_with_boundary_term",
            "Gradient Q + boundary",
        ),
    )
    all_rates = [benchmark, *(ds[name] * rate for _, name, _ in methods)]
    low = min(float(value.min()) for value in all_rates)
    high = max(float(value.max()) for value in all_rates)
    padding = 0.04 * (high - low) if high > low else 1.0
    limits = (low - padding, high + padding)
    for column, (key, name, label) in enumerate(methods):
        method = ds[name] * rate
        color = f"C{column}"
        time_axis.plot(ds.time, method, color=color, linewidth=0.8, label=label)
        difference_axis.plot(
            ds.time,
            method - benchmark,
            color=color,
            linewidth=0.8,
            label=label + " - benchmark",
        )
        ax = fig.add_subplot(gs[2, column])
        ax.scatter(benchmark, method, color=color, alpha=0.3, s=6)
        ax.plot(limits, limits, "k--", linewidth=0.8)
        ax.set(
            xlim=limits,
            ylim=limits,
            xlabel="Aligned ERA5 benchmark [K h$^{-1}$]",
            ylabel="Calculated [K h$^{-1}$]",
            title=label,
        )
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=10)
        values = metrics["whole_period"][key]
        relative = values["rms_relative_percent"]
        relative_label = f"{relative:.2f}%" if relative is not None else "undefined"
        ax.text(
            0.03,
            0.97,
            f"Difference RMS: {values['difference_rms_K_per_hour']:.4g} K/h\nRelative RMS: {relative_label}",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
        )
    difference_axis.plot(
        ds.time,
        ds.benchmark_top_face_term * rate,
        color="0.5",
        linewidth=0.7,
        label="Common 1 hPa top contribution",
    )
    for ax in (time_axis, difference_axis):
        ax.axhline(0, color="0.6", linewidth=0.5)
        ax.set_ylabel("K h$^{-1}$")
        ax.legend(fontsize=9, loc="best")
        locator = mdates.AutoDateLocator(
            minticks=3, maxticks=7, interval_multiples=False
        )
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    time_axis.set_title(
        "Surface to 1 hPa: common mean and volume; ERA5 retains its model-top cap"
    )
    fig.savefig(destination / "fig5.4_flux_gradient_advection_benchmark.png", dpi=180)
    plt.close(fig)
