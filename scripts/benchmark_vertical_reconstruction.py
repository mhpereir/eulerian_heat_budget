"""Small, paired scalar/block benchmark; never retrieves data or submits work."""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import inspect
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import numpy.testing as npt
import xarray as xr

from src import surface_reconstruction as reconstruction
from src_arco.contracts import NATIVE_PRESSURE_LEVELS_PA

SCALAR_BASELINE = "dd838e83cfdce457f1a36992c27b9bfb95cf2ad9"
STATIC_INPUTS = ("p", "core_p", "nominal_top", "nominal_bottom")
VARYING_INPUTS = ("theta", "omega", "top", "bottom", "sp", "theta_s", "omega_s")
OUTPUT_NAMES = (
    "heat",
    "weighted_divergence",
    "order",
    "boundary_override",
    "donor_low",
    "donor_high",
    "surface_donor_gap",
    "collision_count",
    "native_surface_omega",
    "stencil_type",
    "donor_separation",
    "spacing_ratio",
)


def build_workloads(columns=8192):
    """Fixed seed, native ERA5 support and three matched domain geometries."""
    if isinstance(columns, bool) or not isinstance(columns, int) or columns < 1:
        raise ValueError("columns must be a positive integer.")
    rng = np.random.default_rng(0)
    p = np.sort(np.asarray(NATIVE_PRESSURE_LEVELS_PA, dtype=np.float64))
    edges = np.r_[
        p[0] - (p[1] - p[0]) / 2, (p[1:] + p[:-1]) / 2, p[-1] + (p[-1] - p[-2]) / 2
    ]
    sp = rng.uniform(68000, 103000, columns)
    # Exercise exact and near collisions, underground centers, and overflow.
    probes = [90000.0, 90000.5, 90001.0, 91000.0, 94000.0, 102500.0]
    sp[: min(columns, len(probes))] = probes[:columns]
    theta = 2 + 2e-4 * p + 1e-9 * p**2 + rng.normal(0, 0.1, (columns, p.size))
    omega = 0.02 + 1e-7 * p + rng.normal(0, 0.002, (columns, p.size))
    theta_s = 2 + 2e-4 * sp + 1e-9 * sp**2 + rng.normal(0, 0.1, columns)
    omega_s = 0.02 + 1e-7 * sp + rng.normal(0, 0.002, columns)
    cases = {}
    for name, top_pressure, bottom_pressure in (
        ("fixed_500_300", 30000.0, 50000.0),
        ("surface_650", 65000.0, None),
        ("surface_1", 100.0, None),
    ):
        mask = (p >= top_pressure) & (p <= (bottom_pressure or p[-1]))
        nominal_top, nominal_bottom = edges[:-1][mask], edges[1:][mask]
        top = np.broadcast_to(
            np.maximum(nominal_top, top_pressure), (columns, mask.sum())
        ).copy()
        bottom = np.minimum(nominal_bottom, sp[:, None])
        if bottom_pressure is None:
            bottom[:, -1] = sp
        else:
            bottom = np.minimum(bottom, bottom_pressure)
        bottom = np.maximum(top, bottom)
        cases[name] = {
            "p": p,
            "core_p": p[mask],
            "nominal_top": nominal_top,
            "nominal_bottom": nominal_bottom,
            "theta": theta,
            "omega": omega,
            "top": top,
            "bottom": bottom,
            "sp": sp,
            "theta_s": theta_s,
            "omega_s": omega_s,
            "surface": bottom_pressure is None,
            "separation_pa": 1.0,
        }
    return cases


def _calculate(case, mode):
    static = {name: case[name] for name in STATIC_INPUTS}
    policy = {name: case[name] for name in ("surface", "separation_pa")}
    if mode == "block":
        # Layout cost is included, once per invocation.
        layout = reconstruction._prepare_vertical_layout(**static)
        return reconstruction.vertical_block_integrands(
            **{name: case[name] for name in VARYING_INPUTS},
            layout=layout,
            **policy,
        )
    if mode != "scalar":
        raise ValueError(mode)
    # Match the old vectorized adapter's preallocated outputs. Retaining every
    # column's temporary arrays would inflate the scalar peak-memory baseline.
    columns, levels = len(case["sp"]), len(case["core_p"])
    output = tuple(
        np.empty(columns if i in (6, 7, 8) else (columns, levels), dtype=np.float64)
        for i in range(len(OUTPUT_NAMES))
    )
    for row in range(len(case["sp"])):
        values = reconstruction.vertical_column_integrands(
            **static,
            **{name: case[name][row] for name in VARYING_INPUTS},
            **policy,
        )
        for buffer, value in zip(output, values):
            buffer[row] = value
    return output


def _compare(candidate, reference):
    report = {}
    for i, (name, c, r) in enumerate(zip(OUTPUT_NAMES, candidate, reference)):
        assert c.shape == r.shape and c.dtype == r.dtype, name
        assert np.isfinite(c).all() and np.isfinite(r).all(), name
        if i in (0, 1, 8):
            scale = max(1.0, float(np.max(abs(r))))
            npt.assert_allclose(
                c,
                r,
                rtol=1e-12,
                atol=64 * np.finfo(np.float64).eps * scale,
                err_msg=name,
            )
        else:
            npt.assert_array_equal(c, r, err_msg=name)
        difference = c - r
        report[name] = {
            "identical": bool(np.array_equal(c, r)),
            "maximum_absolute_difference": float(np.max(abs(difference))),
            "maximum_location": list(
                np.unravel_index(int(np.argmax(abs(difference))), r.shape)
            ),
            "rms_difference": float(np.sqrt(np.mean(difference**2))),
        }
        report[name]["maximum_location"] = [
            int(v) for v in report[name]["maximum_location"]
        ]
    return report


def _peak_mib():
    if sys.platform == "linux":
        # getrusage can retain the parent's high water across fork/exec. VmHWM
        # belongs to this fresh address space, so the two workers are isolated.
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
        raise RuntimeError("Linux process status did not report VmHWM.")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def _memory_worker(name, mode, columns):
    before = _peak_mib()
    case = build_workloads(columns)[name]
    values = _calculate(case, mode)
    return {
        "peak_rss_mib": _peak_mib(),
        "import_peak_rss_mib": before,
        "output_bytes": sum(a.nbytes for a in values),
        "rss_counter": "proc_self_status_VmHWM"
        if sys.platform == "linux"
        else "getrusage_process_history_high_water",
    }


def benchmark_kernel_pair(name, case, *, repetitions=3, measure_memory=True):
    """Gate all twelve outputs before timing the entire matched calculation."""
    reference = _calculate(case, "scalar")
    candidate = _calculate(case, "block")
    comparison = _compare(candidate, reference)
    depth = case["bottom"] - case["top"]
    heat_differences = {}
    for i in (0, 1):
        rates = (
            3600
            * ((candidate[i] - reference[i]) * depth).sum(axis=1)
            / depth.sum(axis=1)
        )
        heat_differences[OUTPUT_NAMES[i]] = float(np.max(abs(rates)))
        assert heat_differences[OUTPUT_NAMES[i]] <= 1e-10
    del reference, candidate
    timings = {}
    for mode in ("scalar", "block"):
        _calculate(case, mode)  # Untimed warm-up, separate from verification.
        measured = []
        for _ in range(repetitions):
            wall, cpu = time.perf_counter(), time.process_time()
            result = _calculate(case, mode)
            measured.append(
                {
                    "wall_seconds": time.perf_counter() - wall,
                    "cpu_seconds": time.process_time() - cpu,
                }
            )
            del result
        timings[mode] = {
            "measurements": measured,
            "median_wall_seconds": float(
                np.median([v["wall_seconds"] for v in measured])
            ),
            "median_cpu_seconds": float(
                np.median([v["cpu_seconds"] for v in measured])
            ),
        }
        if measure_memory:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--memory-worker",
                    mode,
                    "--workload",
                    name,
                    "--columns",
                    str(len(case["sp"])),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            timings[mode]["isolated_process_memory"] = json.loads(completed.stdout)
    speedup = (
        timings["scalar"]["median_wall_seconds"]
        / timings["block"]["median_wall_seconds"]
    )
    profile = cProfile.Profile()
    profile.runcall(_calculate, case, "block")
    phase = {}
    for entry in profile.getstats():
        code = entry.code
        if (
            not isinstance(code, str)
            and code.co_filename.endswith("surface_reconstruction.py")
            and code.co_name
            in (
                "_prepare_vertical_layout",
                "_classify_vertical_columns",
                "_fill_native_integrands",
                "_fill_reconstructed_integrands",
                "vertical_block_integrands",
            )
        ):
            phase[code.co_name] = {
                "calls": entry.callcount,
                "cumulative_seconds": entry.totaltime,
                "self_seconds": entry.inlinetime,
            }
    return {
        "columns": len(case["sp"]),
        "support_levels": len(case["p"]),
        "core_levels": len(case["core_p"]),
        "comparison_passed": True,
        "comparison": comparison,
        "timings": timings,
        "speedup": speedup,
        "maximum_column_integral_difference_K_per_hour": heat_differences,
        "target_speedup": 5.0,
        "target_met": speedup >= 5,
        "separate_profile_instrumented_block_phases": phase,
    }


def _provenance():
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()

    files = (
        "src/surface_reconstruction.py",
        "src/gradient_advection.py",
        "src/derivatives.py",
        "scripts/benchmark_vertical_reconstruction.py",
    )
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "commit": git("rev-parse", "HEAD"),
        "worktree_status": git("status", "--short"),
        "source_sha256": {
            name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
            for name in files
        },
        "scalar_baseline_commit": SCALAR_BASELINE,
        "scalar_function_sha256": hashlib.sha256(
            inspect.getsource(reconstruction.vertical_column_integrands).encode()
        ).hexdigest(),
        "python_executable": sys.executable,
        "python": sys.version,
        "numpy": np.__version__,
        "xarray": xr.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "thread_environment": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "EHB_DASK_N_WORKERS",
            )
        },
        "execution_kernel": reconstruction.VERTICAL_EXECUTION_KERNEL,
        "working_tile_columns": reconstruction.VERTICAL_WORKING_TILE_COLUMNS,
        "rng_seed": 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--columns", type=int, default=8192)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--memory-worker", choices=("scalar", "block"), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--workload",
        choices=("fixed_500_300", "surface_650", "surface_1"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if args.columns < 1 or args.repetitions < 1:
        parser.error("columns and repetitions must be positive.")
    if args.memory_worker:
        if args.workload is None:
            parser.error("memory worker requires a workload.")
        print(
            json.dumps(_memory_worker(args.workload, args.memory_worker, args.columns))
        )
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required.")
    # Reserve a fresh namespace before doing any work; never replace evidence.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    target = args.output_dir / "benchmark.json"
    report = {"provenance": _provenance(), "status": "running", "workloads": {}}
    target.write_text(json.dumps(report, indent=2) + "\n")
    try:
        for name, case in build_workloads(args.columns).items():
            report["workloads"][name] = benchmark_kernel_pair(
                name, case, repetitions=args.repetitions
            )
            result = report["workloads"][name]
            print(
                f"{name}: {result['speedup']:.2f}x; all twelve outputs pass", flush=True
            )
            target.write_text(json.dumps(report, indent=2) + "\n")
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        target.write_text(json.dumps(report, indent=2) + "\n")
        raise
    report["status"] = "completed"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
