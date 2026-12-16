"""Independent scalar oracle and declared roundoff gates for block execution."""

import numpy as np
import numpy.testing as npt
import xarray as xr
import xarray.testing as xrt

from src import surface_reconstruction as reconstruction
from src.gradient_advection import _plain

KERNEL_NAMES = (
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
CONTINUOUS_OUTPUTS = (0, 1, 8)
CONTINUOUS_BUDGET_OUTPUTS = {
    "vertical_gradient_advection_term",
    "gradient_advection_term",
    "gradient_advection_with_boundary_term",
    "gradient_diabatic_term",
    "advection_method_difference",
    "surface_advection_method_difference",
    "temperature_weighted_divergence_term",
    "native_surface_boundary_defect_term",
    "surface_omega_native_minus_kinematic_mean",
    "surface_omega_native_minus_kinematic_rms",
    "advection_discrete_identity_defect",
    "gradient_advection_lateral_equivalent",
    "advection_gradient_minus_benchmark",
}
COLUMN_OUTPUTS = (6, 7, 8)
VARYING_INPUTS = ("theta", "omega", "top", "bottom", "sp", "theta_s", "omega_s")
STATIC_INPUTS = ("p", "core_p", "nominal_top", "nominal_bottom")


def make_vertical_kernel_case(columns=12, *, surface=True, reverse=False):
    """Unequal levels, both surface-cell cases, collisions and overflow."""
    p = np.array([100.0, 300.0, 800.0, 2000.0, 5000.0, 10000.0, 20000.0])
    core_p = p.copy()
    nominal_top = np.r_[0.0, (p[1:] + p[:-1]) / 2]
    nominal_bottom = np.r_[(p[1:] + p[:-1]) / 2, 25000.0]
    positions = np.array(
        [
            350.0,
            900.0,
            1300.0,
            2000.0,
            2000.5,
            2001.0,
            7000.0,
            8500.0,
            9999.5,
            10000.0,
            23000.0,
            27000.0,
        ]
    )
    sp = np.resize(positions, columns) if surface else np.full(columns, 27000.0)
    index = np.arange(columns)[:, None]
    theta = 2.0 + 3e-4 * p + 2e-9 * p**2 + 0.01 * np.sin(index + p / 1000)
    omega = 0.05 + 2e-6 * p + 0.003 * np.cos(index + p / 3000)
    top = np.broadcast_to(np.maximum(nominal_top, 100.0), (columns, len(p))).copy()
    bottom = np.minimum(nominal_bottom, sp[:, None])
    if surface:
        bottom[:, -1] = np.maximum(bottom[:, -1], sp)
    else:
        bottom = np.minimum(bottom, 20000.0)
    # Existing occupied intervals collapse buried cells at their upper face.
    bottom = np.maximum(top, bottom)
    case = {
        "p": p,
        "core_p": core_p,
        "nominal_top": nominal_top,
        "nominal_bottom": nominal_bottom,
        "theta": theta,
        "omega": omega,
        "top": top,
        "bottom": bottom,
        "sp": sp,
        "theta_s": 2.0 + 3e-4 * sp + 2e-9 * sp**2 + 0.1,
        "omega_s": 0.05 + 2e-6 * sp - 0.003,
        "surface": surface,
        "separation_pa": 1.0,
    }
    if reverse:
        for name in (
            "p",
            "theta",
            "omega",
            "core_p",
            "nominal_top",
            "nominal_bottom",
            "top",
            "bottom",
        ):
            case[name] = case[name][..., ::-1]
    return case


def run_scalar_reference(case):
    """Broadcast and stack only the unchanged, pre-optimization scalar code."""
    arrays = [np.asarray(case[name]) for name in VARYING_INPUTS]
    shape = np.broadcast_shapes(
        *(a.shape[:-1] if i < 4 else a.shape for i, a in enumerate(arrays))
    )
    arrays = [
        np.broadcast_to(a, shape + a.shape[-1:] if i < 4 else shape)
        for i, a in enumerate(arrays)
    ]
    output = [[] for _ in KERNEL_NAMES]
    for index in np.ndindex(shape):
        varying = dict(zip(VARYING_INPUTS, (a[index] for a in arrays)))
        values = reconstruction.vertical_column_integrands(
            **{name: case[name] for name in STATIC_INPUTS},
            **varying,
            surface=case["surface"],
            separation_pa=case["separation_pa"],
        )
        for buffer, value in zip(output, values):
            buffer.append(value)
    return tuple(
        np.asarray(a).reshape(
            shape if i in COLUMN_OUTPUTS else shape + (len(case["core_p"]),)
        )
        for i, a in enumerate(output)
    )


def run_block(case, **kwargs):
    layout = reconstruction._prepare_vertical_layout(
        **{name: case[name] for name in STATIC_INPUTS}
    )
    return reconstruction.vertical_block_integrands(
        **{name: case[name] for name in VARYING_INPUTS},
        layout=layout,
        surface=case["surface"],
        separation_pa=case["separation_pa"],
        **kwargs,
    )


def assert_roundoff_equivalent(candidate, reference, *, name):
    c, r = np.asarray(candidate), np.asarray(reference)
    assert c.shape == r.shape, name
    assert c.dtype == r.dtype, name
    npt.assert_array_equal(np.isnan(c), np.isnan(r), err_msg=name)
    assert not np.isinf(c).any() and not np.isinf(r).any(), name
    finite = np.isfinite(r)
    scale = max(1.0, float(np.max(np.abs(r[finite]), initial=0.0)))
    npt.assert_allclose(
        c, r, rtol=1e-12, atol=64 * np.finfo(np.float64).eps * scale, err_msg=name
    )


def assert_vertical_kernel_equivalent(candidate, reference):
    assert len(candidate) == len(reference) == len(KERNEL_NAMES)
    for i, (c, r, name) in enumerate(zip(candidate, reference, KERNEL_NAMES)):
        if i in CONTINUOUS_OUTPUTS:
            assert_roundoff_equivalent(c, r, name=name)
        else:
            assert np.asarray(c).dtype == np.asarray(r).dtype, name
            npt.assert_array_equal(c, r, err_msg=name)


def assert_budget_roundoff_equivalent(candidate, reference, *, legacy=None):
    """Complete inventory check, including exact metadata and heat units."""
    assert dict(candidate.sizes) == dict(reference.sizes)
    assert set(candidate.data_vars) == set(reference.data_vars)
    assert set(candidate.coords) == set(reference.coords)
    for name in reference.coords:
        xrt.assert_identical(candidate.coords[name], reference.coords[name])
    execution = {"vertical_execution_kernel", "vertical_working_tile_columns"}
    assert {k: v for k, v in candidate.attrs.items() if k not in execution} == {
        k: v for k, v in reference.attrs.items() if k not in execution
    }
    if legacy is not None:
        for name in legacy.data_vars:
            xrt.assert_identical(candidate[name], legacy[name])
            xrt.assert_identical(reference[name], legacy[name])
    for name, r in reference.data_vars.items():
        c = candidate[name]
        assert c.dims == r.dims and c.attrs == r.attrs and c.dtype == r.dtype, name
        if name not in CONTINUOUS_BUDGET_OUTPUTS:
            npt.assert_array_equal(c, r, err_msg=name)
        else:
            assert_roundoff_equivalent(c, r, name=name)
        # Newly integrated heat fields have canonical units. Include inherited
        # heat terms explicitly because their historical attributes are retained.
        if r.attrs.get("units") == "K m2 Pa s-1" or name in (
            "advection_term",
            "adiabatic_term",
            "diabatic_term",
            "dT_dt",
            "residual_heat",
            "advection_error",
        ):
            difference = 3600 * (c - r) / reference.domain_volume
            assert float(abs(difference).max()) <= 1e-10, name


# Adapter copied from dd838e8; intentionally independent of block layout/helpers.
def scalar_vertical_adapter(
    core, support, mean, intervals, surface_state, surface_omega, domain, policy
):
    selected = support.sel(
        lat=core.lat, lon=core.lon, time=surface_omega.time
    ).reset_coords(drop=True)
    selected = selected.rename(level="support_level")
    theta = selected.T - mean
    inputs = [
        selected.support_level,
        theta,
        selected.w,
        core.level,
        intervals.top,
        intervals.bottom,
        _plain(core.p_end),
        _plain(core.p_start),
        _plain(core.sp),
        surface_state.theta_surface,
        surface_omega,
    ]
    # Join only the short pressure axis. Never join the time axis or a year cube.
    inputs = [
        a.chunk({d: -1 for d in ("level", "support_level") if d in a.dims})
        if a.chunks is not None
        else a
        for a in inputs
    ]
    inputs = xr.unify_chunks(*inputs)
    result = xr.apply_ufunc(
        reconstruction.vertical_column_integrands,
        *inputs,
        input_core_dims=[["support_level"]] * 3 + [["level"]] * 5 + [[]] * 3,
        output_core_dims=[["level"]] * 6 + [[]] * 3 + [["level"]] * 3,
        kwargs={
            "surface": domain.zg_bottom == "surface_pressure",
            "separation_pa": policy.minimum_surface_separation_pa,
        },
        vectorize=True,
        dask="parallelized",
        output_dtypes=[np.float64] * 12,
        join="exact",
    )
    names = (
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
    return xr.Dataset(dict(zip(names, result)))
