"""Scalar differential checks and independent analytic vertical integrals."""

import numpy as np
import numpy.testing as npt
import pytest
from vertical_kernel_reference_cases import (
    assert_vertical_kernel_equivalent,
    make_vertical_kernel_case,
    run_block,
    run_scalar_reference,
)

from src import surface_reconstruction as reconstruction


@pytest.mark.parametrize("surface", [False, True])
@pytest.mark.parametrize("ordering", ["ascending", "descending", "permuted"])
def test_all_outputs_and_pressure_orders(surface, ordering):
    case = make_vertical_kernel_case(surface=surface, reverse=ordering == "descending")
    if ordering == "permuted":
        permutation = [4, 2, 6, 1, 3, 0, 5]
        for name in ("p", "theta", "omega"):
            case[name] = case[name][..., permutation]
        for name in ("core_p", "top", "bottom", "nominal_top", "nominal_bottom"):
            case[name] = case[name][..., [2, 0, 5, 1, 6, 3, 4]]
    expected = run_scalar_reference(case)
    assert_vertical_kernel_equivalent(run_block(case, tile_columns=5), expected)


@pytest.mark.parametrize("columns", [1, 4095, 4096, 4097])
def test_column_tile_edges(columns):
    case = make_vertical_kernel_case(columns)
    assert_vertical_kernel_equivalent(run_block(case), run_scalar_reference(case))


def test_reconstructed_pair_batch_boundary():
    case = make_vertical_kernel_case(1025)
    case["sp"][:] = 27000.0
    case["top"] = np.broadcast_to(
        np.maximum(case["nominal_top"] + 1, case["p"]), (1025, 7)
    ).copy()
    case["bottom"] = np.broadcast_to(case["nominal_bottom"] - 1, (1025, 7)).copy()
    assert_vertical_kernel_equivalent(run_block(case), run_scalar_reference(case))


@pytest.mark.parametrize("scalar", [False, True])
def test_broadcast_outer_shapes_and_strided_inputs(scalar):
    case = make_vertical_kernel_case(6)
    for name in ("theta", "omega", "top", "bottom"):
        case[name] = case[name].reshape(2, 3, 7).transpose(1, 0, 2)
    for name in ("sp", "theta_s", "omega_s"):
        case[name] = case[name].reshape(2, 3).T
    case["theta"] = case["theta"][:1, :1]
    case["omega"] = case["omega"][:, :1]
    if scalar:
        for name in ("theta", "omega", "top", "bottom", "sp", "theta_s", "omega_s"):
            case[name] = case[name][0, 0]
    assert_vertical_kernel_equivalent(
        run_block(case, tile_columns=2), run_scalar_reference(case)
    )


@pytest.mark.parametrize("power", [0, 1, 2])
def test_native_q_independent_polynomial_derivatives(power):
    p = np.array([1000.0, 1900.0, 4200.0, 8000.0])
    top, bottom = p - 1, p + 1
    case = {
        "p": p,
        "core_p": p,
        "nominal_top": top,
        "nominal_bottom": bottom,
        "theta": 2 + (p / 10000) ** power,
        "omega": 0.05 + 2e-6 * p,
        "top": top,
        "bottom": bottom,
        "sp": 10000.0,
        "theta_s": 0.0,
        "omega_s": 0.0,
        "surface": True,
        "separation_pa": 1.0,
    }
    result = run_block(case)
    expected_dt = (
        np.zeros_like(p) if power == 0 else power * (p / 10000) ** (power - 1) / 10000
    )
    npt.assert_allclose(result[0], -case["omega"] * expected_dt, atol=2e-19, rtol=1e-12)
    npt.assert_allclose(result[1], case["theta"] * 2e-6, atol=2e-19, rtol=1e-12)
    assert_vertical_kernel_equivalent(result, run_scalar_reference(case))


def test_reconstructed_linear_integrals_across_knots_and_absent_center():
    p = np.array([100.0, 400.0, 900.0, 1500.0])
    lower = np.array([150.0, 250.0, 650.0, 1800.0])
    upper = np.array([1250.0, 900.0, 1900.0, 2100.0])
    a, b, c, d = 3.0, 0.02, -0.1, 1e-4
    case = {
        "p": p,
        "core_p": np.array([300.0, 400.0, 900.0, 1500.0]),
        "nominal_top": lower,
        "nominal_bottom": upper + 1,
        "theta": a + b * p,
        "omega": c + d * p,
        "top": lower,
        "bottom": upper,
        "sp": 2200.0,
        "theta_s": a + b * 2200,
        "omega_s": c + d * 2200,
        "surface": True,
        "separation_pa": 1.0,
    }
    result = run_block(case)
    npt.assert_allclose(result[0], -b * (c + d * (lower + upper) / 2), rtol=1e-14)
    npt.assert_allclose(result[1], d * (a + b * (lower + upper) / 2), rtol=1e-14)
    npt.assert_array_equal(result[3], 1)
    assert_vertical_kernel_equivalent(result, run_scalar_reference(case))


def test_collision_threshold_native_diagnostic_and_two_donor_fallback():
    case = make_vertical_kernel_case(3)
    case["sp"] = np.array(
        [np.nextafter(801.0, -np.inf), 801.0, np.nextafter(801.0, np.inf)]
    )
    case["bottom"] = np.maximum(
        case["top"], np.minimum(case["nominal_bottom"], case["sp"][:, None])
    )
    result = run_block(case)
    npt.assert_array_equal(result[7], [1, 0, 0])
    npt.assert_array_equal(result[6], case["sp"] - [300, 800, 800])
    p = case["p"]
    expected_native = case["omega"][:, 2] + (case["sp"] - p[2]) * (
        case["omega"][:, 2] - case["omega"][:, 1]
    ) / (p[2] - p[1])
    npt.assert_array_equal(result[8], expected_native)
    assert_vertical_kernel_equivalent(result, run_scalar_reference(case))


@pytest.mark.parametrize("missing", ["theta", "omega"])
def test_buried_values_are_ignored_but_collision_donors_are_validated(missing):
    case = make_vertical_kernel_case()
    expected = run_scalar_reference(case)
    case[missing][case["p"][None, :] > case["sp"][:, None]] = np.nan
    assert_vertical_kernel_equivalent(run_block(case), expected)
    # At sp=2000 the native center will be discarded, but is atmospheric first.
    case[missing][3, 3] = np.nan
    for calculate in (run_scalar_reference, run_block):
        with pytest.raises(ValueError, match="Missing atmospheric"):
            calculate(case)


@pytest.mark.parametrize(
    "kind",
    [
        "insufficient_native",
        "insufficient_usable",
        "duplicate",
        "coincident",
        "surface",
        "extrapolation",
    ],
)
def test_error_parity(kind):
    case = make_vertical_kernel_case(1)
    if kind == "insufficient_native":
        case["sp"][:] = 200
    elif kind == "insufficient_usable":
        case["sp"][:] = 300
    elif kind in ("duplicate", "coincident"):
        case["p"][1] = 100 if kind == "duplicate" else np.nextafter(100.0, np.inf)
        case["sp"][:] = 27000
    elif kind == "surface":
        case["theta_s"][:] = np.nan
    else:
        case["top"][:, 0] = 1
    with pytest.raises(ValueError) as reference:
        run_scalar_reference(case)
    with pytest.raises(ValueError, match=str(reference.value)):
        run_block(case)


def test_fixed_slab_ignores_surface_anchors_and_zero_depth_stays_zero():
    case = make_vertical_kernel_case(surface=False)
    case["bottom"][:, 3] = case["top"][:, 3]
    expected = run_scalar_reference(case)
    case["theta_s"][:] = np.nan
    case["omega_s"][:] = np.nan
    result = run_block(case)
    assert_vertical_kernel_equivalent(result, expected)
    for i in (0, 1, 2, 3, 4, 5, 9, 10, 11):
        npt.assert_array_equal(result[i][:, 3], 0)


def test_layout_is_immutable_and_block_does_not_dispatch_scalar(monkeypatch):
    case = make_vertical_kernel_case()
    expected = run_scalar_reference(case)
    layout = reconstruction._prepare_vertical_layout(
        **{k: case[k] for k in ("p", "core_p", "nominal_top", "nominal_bottom")}
    )
    with pytest.raises(ValueError, match="read-only"):
        layout.pressure[0] = 0

    def fail(*args, **kwargs):
        raise AssertionError("Scalar dispatch in optimized execution")

    for name in (
        "vertical_column_integrands",
        "build_atmospheric_profile",
        "partial_cell_quadrature",
        "evaluate_atmospheric_state",
    ):
        monkeypatch.setattr(reconstruction, name, fail)
    monkeypatch.setattr(np, "vectorize", fail)
    assert_vertical_kernel_equivalent(run_block(case), expected)


@pytest.mark.parametrize("tile", [0, -1, True, 1.5, 4097])
def test_invalid_tile_size(tile):
    with pytest.raises(ValueError, match="positive integer"):
        run_block(make_vertical_kernel_case(1), tile_columns=tile)


def test_empty_outer_dimension_and_float32_inputs():
    case = make_vertical_kernel_case(0)
    assert_vertical_kernel_equivalent(run_block(case), run_scalar_reference(case))
    case = make_vertical_kernel_case()
    for name in ("theta", "omega", "theta_s", "omega_s"):
        case[name] = case[name].astype(np.float32)
    assert_vertical_kernel_equivalent(run_block(case), run_scalar_reference(case))
