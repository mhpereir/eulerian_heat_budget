"""
Docstring for eulerian_heat_budget.src.terms

Computes individual budget components:

- `compute_storage(T)`
- `compute_advective_term(U, T)`
- `compute_adiabatic_term(omega, T)`
- `compute_diabatic_term(S,A,C)` #residual term

May call `integrals.py` internally.
"""

import numpy as np
import xarray as xr

from . import config, integrals, weights
from .grid import get_boundary_line_elements
from .specs import DomainRequest, DomainSpec, SurfaceBehaviour


def compute_domain_volume(
    ds_domain: xr.Dataset,
    ds_cell_volumes: xr.DataArray,
    ds_weights_volumes: xr.DataArray,
    DomainSpecs: DomainSpec,
) -> xr.DataArray:

    # temporary array, to hold 1s
    constant_arr = xr.zeros_like(ds_cell_volumes) + 1  # config.g #4D
    out = integrals.volume_integral_pcoords(
        constant_arr, ds_cell_volumes, ds_weights_volumes
    )

    return out.rename("V")


def compute_true_domain_volume(
    ds_domain: xr.Dataset,
    horizontal_cell_areas: xr.DataArray,
    DomainSpecs: DomainSpec,
) -> xr.DataArray:
    """Compute pressure-coordinate volume directly from top and bottom pressures."""
    sp = ds_domain["sp"].astype("float64")

    if DomainSpecs.zg_bottom == "surface_pressure":
        p_bottom = sp
    elif DomainSpecs.zg_bottom == "pressure_level":
        p_fixed = xr.DataArray(
            float(DomainSpecs.zg_bottom_pressure), attrs={"units": "Pa"}
        )  # type: ignore
        p_bottom = xr.ufuncs.minimum(p_fixed, sp)
    else:
        raise ValueError(f"Unsupported zg_bottom mode: {DomainSpecs.zg_bottom}")

    pressure_thickness = (p_bottom - float(DomainSpecs.zg_top_pressure)).clip(min=0.0)
    volume = (pressure_thickness * horizontal_cell_areas.astype("float64")).sum(
        dim=("lat", "lon")
    )
    volume = volume.rename("V_true").reset_coords(drop=True)
    volume.attrs.update(
        {
            "long_name": "True domain pressure-coordinate volume",
            "units": "m2 Pa",
            "formula": "integral_A max(p_bottom - zg_top_pressure, 0) dA",
            "zg_top_pressure_pa": float(DomainSpecs.zg_top_pressure),
            "zg_bottom_mode": str(DomainSpecs.zg_bottom),
            "zg_bottom_pressure_pa": (
                float(DomainSpecs.zg_bottom_pressure)  # type: ignore
                if DomainSpecs.zg_bottom == "pressure_level"
                else None
            ),
        }
    )

    return volume


def compute_time_derivative(da: xr.DataArray, method: str = "centered") -> xr.DataArray:
    """
    For a time step t_i, the different methods represent:
    centered:  [t_{i-1}, t_{i+1}]
    forward:   [t_i,     t_{i+1}]
    backward:  [t_{i-1}, t_i]
    """

    if da.name is None:
        raise ValueError("Input DataArray must have a name")

    if method == "centered":
        return compute_time_derivative_centered(da)  # valid at time[1:-1], len N-2

    elif method == "forward":
        out = compute_time_derivative_forward(da)  # valid at time[0:-1], last NaN
        return out.isel(time=slice(1, -1))  # align to time[1:-1]

    elif method == "backward":
        out = compute_time_derivative_backward(da)  # first NaN, valid at time[1:]
        return out.isel(time=slice(1, -1))  # align to time[1:-1]

    else:
        raise ValueError(
            "Invalid derivative method. Choose from 'centered', 'forward', or 'backward'."
        )


def compute_time_derivative_centered(da: xr.DataArray) -> xr.DataArray:

    # centered difference: (f[i+1] - f[i-1]) / (t[i+1] - t[i-1]), on interior points
    num = (da.shift(time=-1) - da.shift(time=1)).isel(time=slice(1, -1))
    den = (da["time"].shift(time=-1) - da["time"].shift(time=1)).isel(time=slice(1, -1))

    # if time is datetime64, convert timedelta to seconds
    if np.issubdtype(den.dtype, np.timedelta64):
        den = den / np.timedelta64(1, "s")

    ddt = num / den
    ddt.name = f"d{da.name}_dt"
    return ddt


def compute_time_derivative_forward(da: xr.DataArray) -> xr.DataArray:
    # forward difference: (f[i+1] - f[i]) / (t[i+1] - t[i]), on all but last point
    num = da.shift(time=-1) - da
    den = da["time"].shift(time=-1) - da["time"]

    # if time is datetime64, convert timedelta to seconds
    if np.issubdtype(den.dtype, np.timedelta64):
        den = den / np.timedelta64(1, "s")

    ddt = num / den
    ddt.name = f"d{da.name}_dt"
    return ddt


def compute_time_derivative_backward(da: xr.DataArray) -> xr.DataArray:
    # backward difference: (f[i] - f[i-1]) / (t[i] - t[i-1]), on all but first point
    num = da - da.shift(time=1)
    den = da["time"] - da["time"].shift(time=1)

    # if time is datetime64, convert timedelta to seconds
    if np.issubdtype(den.dtype, np.timedelta64):
        den = den / np.timedelta64(1, "s")

    ddt = num / den
    ddt.name = f"d{da.name}_dt"
    return ddt


def compute_storage(
    T: xr.DataArray,
    ds_cell_volumes: xr.DataArray,
    ds_weights_volumes: xr.DataArray,
    DomainSpecs: DomainSpec,
) -> xr.DataArray:  # S
    r"""
    Inputs: T (temperature field, 4D: time, level, lat, lon)
    Outputs: S (storage term, 3D: time-2)

    math term: d/dt \int T dV
    """
    # Compute local time tendency of temperature

    T_int = integrals.volume_integral_pcoords(
        T, ds_cell_volumes, ds_weights_volumes
    ).astype("float64")
    T_int = T_int.reset_coords(drop=True)

    T_int.name = "T"
    dT_dt = compute_time_derivative(T_int)

    return dT_dt


def _adjust_surface_field(
    da_var: xr.DataArray,
    da_var_surface: xr.DataArray,
    da_sp: xr.DataArray,
    DomainSpecs: DomainSpec,
    SurfaceSpecs: SurfaceBehaviour,
) -> xr.DataArray:
    """
    Calculation to change the effective velocity (u, v) of
    the layer that intersects the surface.
    V_effective =
        dP1 * V(level) + dP2 * 0.5* (V(level)+V(surface)) / (dP1 + dP2)
    where dP1+dP2= surface_pressure - pressure_level_top
    """

    sp = da_sp
    p_top = da_var["p_end"]
    p_mid = da_var["p_mid"]  # pressure level mid point
    p_bottom = da_var["p_start"]

    is_cut = (sp > p_top) & (sp < p_bottom)
    is_lowest_layer = da_var["level"] == da_var["level"].isel(level=0)
    if (
        SurfaceSpecs.allow_bottom_overflow
    ):  # sometime the surface will be below the lowest pressure level,
        # in that case we allow the bottom layer to be surface adjacent
        is_overflow = is_lowest_layer & (sp >= p_bottom)
        is_surface_adjacent = is_cut | is_overflow
    else:
        is_surface_adjacent = is_cut

    # ensure that surface_adjacent mask is only true once per time/lat/lon column
    assert np.all(is_surface_adjacent.sum(dim="level") <= 1), (
        "Surface adjacent mask is true for multiple levels in the same column, check pressure levels and surface pressure values."
    )

    pct_columns = is_surface_adjacent.any(dim="level").mean().compute().item() * 100
    active_columns = da_sp > DomainSpecs.zg_top_pressure
    pct_active = (
        is_surface_adjacent.any(dim="level")
        .where(active_columns)
        .mean()
        .compute()
        .item()
        * 100
    )
    print(f"Percent of columns that have surface adjacency: {pct_columns:.2f}%")
    print(
        f"Percent of active columns (surface pressure above top boundary) that have surface adjacency: {pct_active:.2f}%"
    )

    if pct_columns == 0.0:
        # Even an all-false xr.where can promote dtype and reorder dimensions,
        # changing subsequent face averages and reductions. Preserve an exact
        # no-op when the existing mask selects no surface or overflow cells.
        return da_var

    var_surface = da_var_surface  # velocity at surface pressure level
    var_level = da_var  # velocity at all levels

    # case A
    # Surface pressure >= P_bottom: then the entire layer is above the surface, keep original value
    var_effective = var_level.copy(deep=True)

    # case B
    # P_mid < Surface pressure < P_bottom: then the layer is cut by the surface, compute weighted average
    is_B = is_surface_adjacent & (sp > p_mid)  # includes overflow D naturally

    dp_upper_B = np.clip(p_mid - p_top, 0.0, None)
    dp_lower_B = np.clip(sp - p_mid, 0.0, None)
    dp_total_B = dp_upper_B + dp_lower_B

    v_eff_B = (
        dp_upper_B * var_level + dp_lower_B * 0.5 * (var_level + var_surface)
    ) / dp_total_B

    var_effective = xr.where(is_B, v_eff_B, var_effective)
    # case C
    # The center is underground but the cell can still have occupied volume.
    # Carry the next level to the upper edge, then average with the surface.
    is_C = is_surface_adjacent & (sp <= p_mid)
    var_above = var_level.shift(level=-1)
    var_above = var_above.fillna(var_surface)

    v_eff_C = 0.5 * (var_above + var_surface)

    var_effective = xr.where(is_C, v_eff_C, var_effective)

    return var_effective


def calculate_face_advection(
    core,
    halo,
    mean,
    cell_areas,
    area_weights,
    domain_spec,
    surface_spec,
    *,
    diagnostics=True,
):
    """Reuse the historical face algorithm without modifying the shared state."""
    core_values = {"T": core.T - mean}
    halo_values = {"T": halo.T - mean}
    if surface_spec.use_surface_variables:
        core_values["T2m"] = core.T2m - mean
        halo_values["T2m"] = halo.T2m - mean
    trimmed, faces = prepare_advective_faces(
        core.assign(core_values),
        halo.assign(halo_values),
        domain_spec,
        surface_spec,
        integral_diagnostics_flag=diagnostics,
    )
    return compute_advective_term(
        trimmed, faces, cell_areas, area_weights, domain_spec, diagnostics
    )


def _trim_advective_state(
    ds_domain: xr.Dataset,
    ds_halo: xr.Dataset,
    SurfaceSpecs: SurfaceBehaviour,
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Return reduced domain/halo datasets containing only variables needed by advection.
    """
    domain_vars = ["T"]
    halo_vars = ["T", "u", "v", "w", "sp"]

    if SurfaceSpecs.use_surface_variables:
        domain_vars += ["T2m"]
        halo_vars += ["T2m", "u10", "v10"]

    return ds_domain[domain_vars], ds_halo[halo_vars]


def _drop_face_coords(da: xr.DataArray, wall: str) -> xr.DataArray:
    """
    Drop scalar/bound coords that no longer make sense after face extraction.
    """
    if wall in {"west", "east"}:
        return weights._drop_if_present(
            da, ["lon", "lon_start", "lon_end", "lon_cell_id"]
        )
    if wall in {"south", "north"}:
        return weights._drop_if_present(
            da, ["lat", "lat_start", "lat_end", "lat_cell_id"]
        )
    if wall in {"top", "bottom"}:
        return weights._drop_if_present(da, ["p_mid", "p_start", "p_end", "p_cell_id"])
    return da


def prepare_advective_faces(
    ds_domain_adv: xr.Dataset,
    ds_halo_adv: xr.Dataset,
    DomainSpecs: DomainSpec,
    SurfaceSpecs: SurfaceBehaviour,
    *,
    integral_diagnostics_flag: bool,
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Prepare reduced advection inputs and precomputed face-centered arrays.

    Returns
    -------
    ds_domain_trim : xr.Dataset
        Minimal domain dataset used only for output time/lat/lon coordinates.
    ds_faces : xr.Dataset
        Face-centered arrays already cropped to the integration domain.
    """
    ds_domain_trim, ds_halo_trim = _trim_advective_state(
        ds_domain_adv, ds_halo_adv, SurfaceSpecs
    )

    if SurfaceSpecs.use_surface_variables:
        u_for_flux = _adjust_surface_field(
            ds_halo_trim["u"],
            ds_halo_trim["u10"],
            ds_halo_trim["sp"],
            DomainSpecs,
            SurfaceSpecs,
        )
        v_for_flux = _adjust_surface_field(
            ds_halo_trim["v"],
            ds_halo_trim["v10"],
            ds_halo_trim["sp"],
            DomainSpecs,
            SurfaceSpecs,
        )
        T_for_flux = _adjust_surface_field(
            ds_halo_trim["T"],
            ds_halo_trim["T2m"],
            ds_halo_trim["sp"],
            DomainSpecs,
            SurfaceSpecs,
        )
    else:
        u_for_flux = ds_halo_trim["u"]
        v_for_flux = ds_halo_trim["v"]
        T_for_flux = ds_halo_trim["T"]

    # horizontal faces
    u_west = 0.5 * (u_for_flux.isel(lon=0) + u_for_flux.isel(lon=1))
    u_east = 0.5 * (u_for_flux.isel(lon=-1) + u_for_flux.isel(lon=-2))
    v_south = 0.5 * (v_for_flux.isel(lat=0) + v_for_flux.isel(lat=1))
    v_north = 0.5 * (v_for_flux.isel(lat=-1) + v_for_flux.isel(lat=-2))

    T_west = 0.5 * (T_for_flux.isel(lon=0) + T_for_flux.isel(lon=1))
    T_east = 0.5 * (T_for_flux.isel(lon=-1) + T_for_flux.isel(lon=-2))
    T_south = 0.5 * (T_for_flux.isel(lat=0) + T_for_flux.isel(lat=1))
    T_north = 0.5 * (T_for_flux.isel(lat=-1) + T_for_flux.isel(lat=-2))

    # top / bottom
    w_top = ds_halo_trim["w"].sel(level=DomainSpecs.zg_top_pressure, method=None)
    T_top = ds_halo_trim["T"].sel(level=DomainSpecs.zg_top_pressure, method=None)

    if DomainSpecs.zg_bottom == "surface_pressure":
        w_bottom = None
        T_bottom = None
    elif DomainSpecs.zg_bottom == "pressure_level":
        w_bottom = ds_halo_trim["w"].sel(
            level=DomainSpecs.zg_bottom_pressure, method=None
        )
        T_bottom = ds_halo_trim["T"].sel(
            level=DomainSpecs.zg_bottom_pressure, method=None
        )
    else:
        raise ValueError(f"Invalid zg_bottom mode: {DomainSpecs.zg_bottom}")

    # crop to true domain coordinates
    u_west = u_west.sel(lat=ds_domain_trim.lat)
    u_east = u_east.sel(lat=ds_domain_trim.lat)
    T_west = T_west.sel(lat=ds_domain_trim.lat)
    T_east = T_east.sel(lat=ds_domain_trim.lat)

    v_south = v_south.sel(lon=ds_domain_trim.lon)
    v_north = v_north.sel(lon=ds_domain_trim.lon)
    T_south = T_south.sel(lon=ds_domain_trim.lon)
    T_north = T_north.sel(lon=ds_domain_trim.lon)

    w_top = w_top.sel(lat=ds_domain_trim.lat, lon=ds_domain_trim.lon)
    T_top = T_top.sel(lat=ds_domain_trim.lat, lon=ds_domain_trim.lon)

    if w_bottom is not None and T_bottom is not None:
        w_bottom = w_bottom.sel(lat=ds_domain_trim.lat, lon=ds_domain_trim.lon)
        T_bottom = T_bottom.sel(lat=ds_domain_trim.lat, lon=ds_domain_trim.lon)

    ds_faces = xr.Dataset(
        {
            "uT_west": _drop_face_coords(u_west * T_west, "west"),
            "uT_east": _drop_face_coords(u_east * T_east, "east"),
            "uT_south": _drop_face_coords(v_south * T_south, "south"),
            "uT_north": _drop_face_coords(v_north * T_north, "north"),
            "uT_top": _drop_face_coords(w_top * T_top, "top"),
        }
    )

    if integral_diagnostics_flag:
        ds_faces["u_west"] = _drop_face_coords(u_west, "west")
        ds_faces["u_east"] = _drop_face_coords(u_east, "east")
        ds_faces["u_south"] = _drop_face_coords(v_south, "south")
        ds_faces["u_north"] = _drop_face_coords(v_north, "north")
        ds_faces["u_top"] = _drop_face_coords(w_top, "top")

    if w_bottom is not None and T_bottom is not None:
        ds_faces["uT_bottom"] = _drop_face_coords(w_bottom * T_bottom, "bottom")
        if integral_diagnostics_flag:
            ds_faces["u_bottom"] = _drop_face_coords(w_bottom, "bottom")

    return ds_domain_trim, ds_faces


def compute_advective_term(
    ds_domain_adv: xr.Dataset,
    ds_faces: xr.Dataset,
    ds_cell_areas: xr.Dataset,
    ds_weights_areas: xr.Dataset,
    DomainSpecs: DomainSpec,
    integral_diagnostics_flag: bool,
) -> xr.Dataset:
    r"""
    math term: -\int T U \cdot dA
    """

    wall_list = ["west", "east", "south", "north", "top"]
    if "uT_bottom" in ds_faces:
        wall_list.append("bottom")

    out = xr.Dataset(
        data_vars={
            "net_heat_advection": xr.zeros_like(ds_domain_adv["time"], dtype="float64")
        }
    )
    out["net_heat_advection"].attrs.update(
        {"long_name": "Net advected heat", "units": "K m2 Pa s-1"}
    )

    if integral_diagnostics_flag:
        out["net_mass_advection"] = xr.zeros_like(
            ds_domain_adv["time"], dtype="float64"
        )
        out["net_mass_advection"].attrs.update(
            {"long_name": "Net advected mass", "units": "m2 Pa s-1"}
        )

    wall_sign = {
        "west": +1.0,
        "east": -1.0,
        "south": +1.0,
        "north": -1.0,
        "top": +1.0,
        "bottom": -1.0,
    }

    residual_denom = xr.zeros_like(ds_domain_adv["time"], dtype="float64")

    for wall in wall_list:
        cell_wall_name = "A_horizontal" if wall in {"top", "bottom"} else f"A_{wall}"

        adv_wall = integrals.area_integral(
            ds_faces[f"uT_{wall}"],
            ds_cell_areas[cell_wall_name],
            ds_weights_areas[f"W_{wall}"],
        )
        adv_wall = adv_wall.astype("float64").reset_coords(drop=True)

        out["net_heat_advection"] = (
            out["net_heat_advection"] + wall_sign[wall] * adv_wall
        )
        out[f"flux_contribution_{wall}"] = wall_sign[wall] * adv_wall

        if integral_diagnostics_flag:
            mass_adv_wall = integrals.area_integral(
                ds_faces[f"u_{wall}"],
                ds_cell_areas[cell_wall_name],
                ds_weights_areas[f"W_{wall}"],
            )
            mass_adv_wall = mass_adv_wall.astype("float64").reset_coords(drop=True)

            out["net_mass_advection"] = (
                out["net_mass_advection"] + wall_sign[wall] * mass_adv_wall
            )
            out[f"mass_flux_contribution_{wall}"] = wall_sign[wall] * mass_adv_wall
            residual_denom = residual_denom + np.abs(mass_adv_wall)

    if integral_diagnostics_flag:
        eps = np.abs(out["net_mass_advection"]) / residual_denom.where(
            residual_denom != 0
        )
        out["abs_mass_advection_residual_fraction"] = eps

    return out


r"""
def compute_advective_term(ds_domain: xr.Dataset,
                           ds_halo: xr.Dataset,
                           ds_cell_areas: xr.Dataset,
                           ds_weights_areas: xr.Dataset,
                           DomainSpecs: DomainSpec,
                           SurfaceSpecs: SurfaceBehaviour,
                           integral_diagnostics_flag: bool) -> xr.Dataset:
    r'''
    math term: $-\int T U \cdot dA$
    '''
    
    if SurfaceSpecs.use_surface_variables:
        
        u_for_flux = _adjust_surface_field(ds_halo['u'], ds_halo['u10'], ds_halo['sp'], DomainSpecs, SurfaceSpecs)
        v_for_flux = _adjust_surface_field(ds_halo['v'], ds_halo['v10'], ds_halo['sp'], DomainSpecs, SurfaceSpecs)
        T_for_flux = _adjust_surface_field(ds_halo['T'], ds_halo['T2m'], ds_halo['sp'], DomainSpecs, SurfaceSpecs)

        du = (u_for_flux - ds_halo["u"]).where(np.isfinite(u_for_flux))
        dv = (v_for_flux - ds_halo["v"]).where(np.isfinite(v_for_flux))
        dT = (T_for_flux - ds_halo["T"]).where(np.isfinite(T_for_flux))

        print("max |du|:", np.abs(du).max().compute().item())
        print("mean |du| on changed cells:", np.abs(du).where(du != 0).mean().compute().item()) #type: ignore
        print("max |dv|:", np.abs(dv).max().compute().item())
        print("mean |dv| on changed cells:", np.abs(dv).where(dv != 0).mean().compute().item()) #type: ignore
        print("max |dT|:", np.abs(dT).max().compute().item())
        print("mean |dT| on changed cells:", np.abs(dT).where(dT != 0).mean().compute().item()) #type: ignore

    else:

        u_for_flux = ds_halo['u']
        v_for_flux = ds_halo['v']
        T_for_flux = ds_halo['T']


    # Compute velocity at cell faces for advection term
    # top/bottom - vertical velocity at top/bottom walls needed for advective fluxes
    w_top = ds_halo['w'].sel(level=DomainSpecs.zg_top_pressure, method=None)  # vertical velocity at top wall
    T_top = ds_halo['T'].sel(level=DomainSpecs.zg_top_pressure, method=None)  # temperature at top wall
    wT_top = w_top * T_top
    if DomainSpecs.zg_bottom == "surface_pressure":
        w_bottom  = None
        T_bottom  = None
        wT_bottom = None
    elif DomainSpecs.zg_bottom == "pressure_level":
        w_bottom  = ds_halo['w'].sel(level=DomainSpecs.zg_bottom_pressure, method=None)  # vertical velocity at bottom wall (fixed pressure)
        T_bottom  = ds_halo['T'].sel(level=DomainSpecs.zg_bottom_pressure, method=None)  # temperature at bottom wall
        wT_bottom = w_bottom * T_bottom
    else:
        raise ValueError(f"Invalid zg_bottom mode: {DomainSpecs.zg_bottom}")
    


    # Compute normal velocity components at east/west/north/south walls for advective fluxes
    # also compute cell face T for advective fluxes
    # halo cells are needed to compute these at the domain boundaries
    # note lat/lon monotonic ascending;
    u_west = 0.5 * (u_for_flux.isel(lon=0)   + u_for_flux.isel(lon=1))
    T_west = 0.5 * (T_for_flux.isel(lon=0) + T_for_flux.isel(lon=1))
    uT_west = u_west * T_west

    u_east = 0.5 * (u_for_flux.isel(lon=-1)   + u_for_flux.isel(lon=-2))
    T_east = 0.5 * (T_for_flux.isel(lon=-1) + T_for_flux.isel(lon=-2))
    uT_east = u_east * T_east

    v_south = 0.5 * (v_for_flux.isel(lat=0)   + v_for_flux.isel(lat=1))
    T_south = 0.5 * (T_for_flux.isel(lat=0) + T_for_flux.isel(lat=1))
    vT_south = v_south * T_south

    v_north = 0.5 * (v_for_flux.isel(lat=-1)   + v_for_flux.isel(lat=-2))
    T_north = 0.5 * (T_for_flux.isel(lat=-1) + T_for_flux.isel(lat=-2))
    vT_north = v_north * T_north

    # Ensure ds_halo derived variables are cropped to ds_domain
    uT_west  = uT_west.sel(lat=ds_domain.lat)
    uT_east  = uT_east.sel(lat=ds_domain.lat)

    vT_south = vT_south.sel(lon=ds_domain.lon)
    vT_north = vT_north.sel(lon=ds_domain.lon)

    wT_top   = wT_top.sel(lat=ds_domain.lat, lon=ds_domain.lon)
    if wT_bottom is not None:
        wT_bottom = wT_bottom.sel(lat=ds_domain.lat, lon=ds_domain.lon)

    uT_west  = weights._drop_if_present(uT_west, ["lon", "lon_start", "lon_end", "lon_cell_id"])
    uT_east  = weights._drop_if_present(uT_east, ["lon", "lon_start", "lon_end", "lon_cell_id"])
    vT_north = weights._drop_if_present(vT_north, ["lat", "lat_start", "lat_end", "lat_cell_id"])
    vT_south = weights._drop_if_present(vT_south, ["lat", "lat_start", "lat_end", "lat_cell_id"])
    wT_top   = weights._drop_if_present(wT_top, ["p_mid", "p_start", "p_end", "p_cell_id"])
    if wT_bottom is not None:
        wT_bottom = weights._drop_if_present(wT_bottom, ["p_mid", "p_start", "p_end", "p_cell_id"])


    if integral_diagnostics_flag:
        # prep mass continuity diagnostic variables (same croppping & variable control)
        u_west = u_west.sel(lat=ds_domain.lat)
        u_east = u_east.sel(lat=ds_domain.lat)

        v_south = v_south.sel(lon=ds_domain.lon)
        v_north = v_north.sel(lon=ds_domain.lon)

        w_top  = w_top.sel(lat=ds_domain.lat, lon=ds_domain.lon)
        if w_bottom is not None:
            w_bottom = w_bottom.sel(lat=ds_domain.lat, lon=ds_domain.lon)


        u_west  = weights._drop_if_present(u_west, ["lon", "lon_start", "lon_end", "lon_cell_id"])
        u_east  = weights._drop_if_present(u_east, ["lon", "lon_start", "lon_end", "lon_cell_id"])
        v_north = weights._drop_if_present(v_north, ["lat", "lat_start", "lat_end", "lat_cell_id"])
        v_south = weights._drop_if_present(v_south, ["lat", "lat_start", "lat_end", "lat_cell_id"])
        w_top   = weights._drop_if_present(w_top, ["p_mid", "p_start", "p_end", "p_cell_id"])
        if w_bottom is not None:
            w_bottom = weights._drop_if_present(w_bottom, ["p_mid", "p_start", "p_end", "p_cell_id"])
        

    wall_list = ['west', 'east', 'south', 'north', 'top']
    ds_uT_integrands = xr.Dataset({
        'uT_west':  uT_west,
        'uT_east':  uT_east,
        'uT_south': vT_south,
        'uT_north': vT_north,
        'uT_top':   wT_top,
    })
    if w_bottom is not None and T_bottom is not None:
        ds_uT_integrands['uT_bottom'] = wT_bottom
        wall_list.append('bottom')


    if integral_diagnostics_flag:
        ds_u_integrands = xr.Dataset({
            'u_west':  u_west,
            'u_east':  u_east,
            'u_south': v_south,
            'u_north': v_north,
            'u_top':   w_top,
        })
        if w_bottom is not None and T_bottom is not None:
            ds_u_integrands['u_bottom'] = w_bottom

    # Net advection is constrained to a 1D time series.
    advection_walls = xr.zeros_like(ds_domain["time"], dtype="float64").rename("uT_integral")
    
    out = xr.Dataset(
        data_vars={
            "net_heat_advection": advection_walls,
        }
    )
    out["net_heat_advection"].attrs.update(
        {"long_name": "Net advected heat", "units": "K m2 Pa s-1"}
    )

    if integral_diagnostics_flag:
        mass_advection_walls = xr.zeros_like(ds_domain["time"], dtype="float64")
        out["net_mass_advection"] = mass_advection_walls
        out["net_mass_advection"].attrs.update(
            {"long_name": "Net advected mass", "units": "m2 Pa s-1"}
        )

    wall_sign = {
        "west":   -1.0, #winds are west to east, west wall's normal is west facing
        "east":   +1.0, #winds are west to east, east wall's normal is east facing
        "south":  -1.0, #winds are south to north, south wall's normal is south facing
        "north":  +1.0, #winds are south to north, north wall's normal is north facing
        "top":    -1.0, #omega is top to bottom, top wall's normal is top facing
        "bottom": +1.0,  # only used when fixed-pressure bottom is enabled
    }

    residual_num   = xr.zeros_like(ds_domain["time"], dtype="float64")
    residual_denom = xr.zeros_like(ds_domain["time"], dtype="float64")
    for wall in wall_list:
        if wall == 'top' or wall == 'bottom':
            cell_wall_name = 'A_horizontal'
        else:
            cell_wall_name = f'A_{wall}'

        adv_wall = integrals.area_integral(ds_uT_integrands[f'uT_{wall}'],
                                           ds_cell_areas[cell_wall_name],
                                           ds_weights_areas[f'W_{wall}'])
        
        adv_wall = adv_wall.astype("float64").reset_coords(drop=True)
        out["net_heat_advection"] = out["net_heat_advection"] + wall_sign[wall] * adv_wall
        out["flux_contribution_" + wall] = wall_sign[wall] * adv_wall

        if integral_diagnostics_flag:
            mass_adv_wall = integrals.area_integral(ds_u_integrands[f'u_{wall}'], #type: ignore condition guarded behind if-statements
                                                    ds_cell_areas[cell_wall_name],
                                                    ds_weights_areas[f'W_{wall}'])

            mass_adv_wall = mass_adv_wall.astype("float64").reset_coords(drop=True)
            out["net_mass_advection"] = out["net_mass_advection"] + wall_sign[wall] * mass_adv_wall #type: ignore
            out["mass_flux_contribution_" + wall] = wall_sign[wall] * mass_adv_wall

            residual_denom = residual_denom + np.abs(mass_adv_wall)

    if integral_diagnostics_flag:
        residual_num = np.abs(out["net_mass_advection"])

        eps= residual_num / residual_denom

        out["abs_mass_advection_residual_fraction"] = eps

        # print(f"Residual from mass advection into domain through the surfaces: \n MEAN={eps.mean().values}, MAX={eps.max().values} of time series.")
    
    return out
"""


def compute_adiabatic_term(
    ds_domain: xr.Dataset,
    ds_cell_volumes: xr.DataArray,
    ds_weights_volumes: xr.DataArray,
    DomainSpecs: DomainSpec,
) -> xr.DataArray:  # C
    r"""
    math term: \int_{V(t)} \omega \frac{RT}{c_p p} dV
    """
    # Compute adiabatic term (vertical motion)
    integrand = (
        ds_domain["w"]
        * config.R_value
        * ds_domain["T"]
        / ds_domain["level"]
        / config.cp
    )

    adiabatic_heating = integrals.volume_integral_pcoords(
        integrand, ds_cell_volumes, ds_weights_volumes
    )

    adiabatic_heating = adiabatic_heating.rename("adiabatic_heating")

    return adiabatic_heating


def compute_diabatic_term(
    S: xr.DataArray,  # storage, dT_dt
    A: xr.DataArray,  # advection, net_heat_advection
    C: xr.DataArray,  # adiabatic, adiabatic_heating
) -> xr.DataArray:  # D
    r"""
    math term: S = A + C + D => D = S - A - C
    """
    # Compute diabatic term as residual
    return S - A - C


# extra terms


def compute_T_domain_average(
    T: xr.DataArray,
    domain_volume: xr.DataArray,
    ds_cell_volumes: xr.DataArray,
    ds_weights_volumes: xr.DataArray,
    DomainSpecs: DomainSpec,
) -> xr.DataArray:
    r"""
    math term: \int T dV / \int dV
    """
    T_integral = integrals.volume_integral_pcoords(
        T, ds_cell_volumes, ds_weights_volumes
    )
    # volume_integral = compute_domain_volume(ds_domain=None, ds_cell_volumes=ds_cell_volumes, ds_weights_volumes=ds_weights_volumes, DomainSpecs=DomainSpecs)

    T_domain_avg = T_integral / domain_volume
    T_domain_avg.name = "T_domain_avg"

    return T_domain_avg


## benchmark terms for testing


def _wall_centered_benchmark_flux(
    flux: xr.DataArray,
    *,
    dim: str,
    boundary: float,
) -> xr.DataArray:
    """Interpolate a cell-centered ERA5 flux to a geometric domain wall."""
    coordinate = np.asarray(flux[dim].values, dtype=float)
    lower = coordinate[coordinate < boundary]
    upper = coordinate[coordinate > boundary]
    if lower.size == 0 or upper.size == 0:
        raise ValueError(
            f"Cannot center {flux.name!r} at {dim}={boundary:g}: "
            "both domain and halo centers are required."
        )

    lower_center = float(lower.max())
    upper_center = float(upper.min())
    lower_distance = boundary - lower_center
    upper_distance = upper_center - boundary
    tolerance = max(abs(lower_distance), abs(upper_distance), 1.0) * 1.0e-10
    if not np.isclose(lower_distance, upper_distance, rtol=0.0, atol=tolerance):
        raise ValueError(
            f"Cannot average {flux.name!r} at {dim}={boundary:g}: adjacent "
            f"centers {lower_center:g} and {upper_center:g} do not bracket "
            "the wall symmetrically."
        )

    centered = 0.5 * (flux.sel({dim: lower_center}) + flux.sel({dim: upper_center}))
    centered.attrs = dict(flux.attrs)
    centered.attrs["wall_centering"] = (
        f"arithmetic mean of adjacent centers at {lower_center:g} and {upper_center:g}"
    )
    return centered


def compute_advective_benchmark_fluxes(
    benchmark_ds: xr.Dataset, ds_domain: xr.Dataset, DomainSpecs: DomainSpec
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    arco provide vertical integral of mass fluxes for the two horizontal directions in kg/m/s
    we can convert to our code units by multiplying by g
    """

    dl = get_boundary_line_elements(ds_domain)

    north_mass = _wall_centered_benchmark_flux(
        benchmark_ds["Fy_mass"],
        dim="lat",
        boundary=DomainSpecs.lat_max,
    )
    south_mass = _wall_centered_benchmark_flux(
        benchmark_ds["Fy_mass"],
        dim="lat",
        boundary=DomainSpecs.lat_min,
    )
    east_mass = _wall_centered_benchmark_flux(
        benchmark_ds["Fx_mass"],
        dim="lon",
        boundary=DomainSpecs.lon_max,
    )
    west_mass = _wall_centered_benchmark_flux(
        benchmark_ds["Fx_mass"],
        dim="lon",
        boundary=DomainSpecs.lon_min,
    )

    north_face_mass_flux = (dl["dl_north"] * north_mass).sum(dim="lon") * config.g
    south_face_mass_flux = (dl["dl_south"] * south_mass).sum(dim="lon") * config.g
    east_face_mass_flux = (dl["dl_east"] * east_mass).sum(dim="lat") * config.g
    west_face_mass_flux = (dl["dl_west"] * west_mass).sum(dim="lat") * config.g

    north_face_mass_flux = weights._drop_if_present(
        north_face_mass_flux, ["lat", "lat_start", "lat_end", "lat_cell_id"]
    )
    south_face_mass_flux = weights._drop_if_present(
        south_face_mass_flux, ["lat", "lat_start", "lat_end", "lat_cell_id"]
    )
    east_face_mass_flux = weights._drop_if_present(
        east_face_mass_flux, ["lon", "lon_start", "lon_end", "lon_cell_id"]
    )
    west_face_mass_flux = weights._drop_if_present(
        west_face_mass_flux, ["lon", "lon_start", "lon_end", "lon_cell_id"]
    )

    sign_convention = {"north": +1.0, "south": -1.0, "east": +1.0, "west": -1.0}

    net_mass_flux = (
        sign_convention["north"] * north_face_mass_flux
        + sign_convention["south"] * south_face_mass_flux
        + sign_convention["east"] * east_face_mass_flux
        + sign_convention["west"] * west_face_mass_flux
    )

    advective_mass_fluxes = xr.Dataset(
        {
            "benchmark_mass_flux_north": sign_convention["north"]
            * north_face_mass_flux,
            "benchmark_mass_flux_south": sign_convention["south"]
            * south_face_mass_flux,
            "benchmark_mass_flux_east": sign_convention["east"] * east_face_mass_flux,
            "benchmark_mass_flux_west": sign_convention["west"] * west_face_mass_flux,
            "benchmark_mass_flux_net": net_mass_flux,
        }
    )

    north_heat = _wall_centered_benchmark_flux(
        benchmark_ds["Fy_heat"],
        dim="lat",
        boundary=DomainSpecs.lat_max,
    )
    south_heat = _wall_centered_benchmark_flux(
        benchmark_ds["Fy_heat"],
        dim="lat",
        boundary=DomainSpecs.lat_min,
    )
    east_heat = _wall_centered_benchmark_flux(
        benchmark_ds["Fx_heat"],
        dim="lon",
        boundary=DomainSpecs.lon_max,
    )
    west_heat = _wall_centered_benchmark_flux(
        benchmark_ds["Fx_heat"],
        dim="lon",
        boundary=DomainSpecs.lon_min,
    )

    north_face_heat_flux = (
        (dl["dl_north"] * north_heat).sum(dim="lon") * config.g / config.cp
    )
    south_face_heat_flux = (
        (dl["dl_south"] * south_heat).sum(dim="lon") * config.g / config.cp
    )
    east_face_heat_flux = (
        (dl["dl_east"] * east_heat).sum(dim="lat") * config.g / config.cp
    )
    west_face_heat_flux = (
        (dl["dl_west"] * west_heat).sum(dim="lat") * config.g / config.cp
    )

    north_face_heat_flux = weights._drop_if_present(
        north_face_heat_flux, ["lat", "lat_start", "lat_end", "lat_cell_id"]
    )
    south_face_heat_flux = weights._drop_if_present(
        south_face_heat_flux, ["lat", "lat_start", "lat_end", "lat_cell_id"]
    )
    east_face_heat_flux = weights._drop_if_present(
        east_face_heat_flux, ["lon", "lon_start", "lon_end", "lon_cell_id"]
    )
    west_face_heat_flux = weights._drop_if_present(
        west_face_heat_flux, ["lon", "lon_start", "lon_end", "lon_cell_id"]
    )

    net_heat_flux = (
        sign_convention["north"] * north_face_heat_flux
        + sign_convention["south"] * south_face_heat_flux
        + sign_convention["east"] * east_face_heat_flux
        + sign_convention["west"] * west_face_heat_flux
    )

    advective_heat_fluxes = xr.Dataset(
        {
            "benchmark_heat_flux_north": sign_convention["north"]
            * north_face_heat_flux,
            "benchmark_heat_flux_south": sign_convention["south"]
            * south_face_heat_flux,
            "benchmark_heat_flux_east": sign_convention["east"] * east_face_heat_flux,
            "benchmark_heat_flux_west": sign_convention["west"] * west_face_heat_flux,
            "benchmark_heat_flux_net": net_heat_flux,
        }
    )

    return advective_mass_fluxes, advective_heat_fluxes


def compute_benchmark_diagnostic_totals(
    benchmark_mass_fluxes: xr.Dataset,
    benchmark_heat_fluxes: xr.Dataset,
    results: xr.Dataset,
    advection_terms: xr.Dataset,
) -> xr.Dataset:
    """Return the six net mass and heat flux series plotted in Figure 5.1."""
    output_time = advection_terms["time"]

    # The ARCO benchmark uses the opposite sign convention from the calculated
    # advection terms. Limit it to the centered-derivative output time axis.
    benchmark_mass_fluxes = -benchmark_mass_fluxes.sel(time=output_time)
    benchmark_heat_fluxes = -benchmark_heat_fluxes.sel(time=output_time)

    mass_lateral = (
        advection_terms["net_mass_advection"]
        - advection_terms[
            "mass_flux_contribution_top"
        ]  # wonder if this should be here....
    )
    heat_lateral = (
        advection_terms["advection_term"]
        - advection_terms[
            "flux_contribution_top"
        ]  # same thing here, should we be substracting top?
    )

    ## in practice these settings should never run with benchmark test....
    if "mass_flux_contribution_bottom" in advection_terms:
        mass_lateral = mass_lateral - advection_terms["mass_flux_contribution_bottom"]
    if "flux_contribution_bottom" in advection_terms:
        heat_lateral = heat_lateral - advection_terms["flux_contribution_bottom"]

    T_average = results["T_domain_avg"].sel(time=output_time)
    results["dV_dt_true"].sel(time=output_time)
    benchmark_mass_net = benchmark_mass_fluxes["benchmark_mass_flux_net"]
    benchmark_heat_net = benchmark_heat_fluxes["benchmark_heat_flux_net"]
    heat_lateral_full = heat_lateral + T_average * mass_lateral
    heat_lateral_full_benchmark_mass = heat_lateral + T_average * benchmark_mass_net
    benchmark_heat_lateral_prime = benchmark_heat_net - (benchmark_mass_net) * T_average

    out = xr.Dataset(
        {
            "benchmark_mass_flux_net": benchmark_mass_net,
            "calculated_mass_flux_net_lateral": mass_lateral,
            "benchmark_heat_flux_net": benchmark_heat_net,
            "calculated_heat_flux_net_lateral_full": heat_lateral_full,
            "calculated_heat_flux_net_lateral_full_benchmark_mass": (
                heat_lateral_full_benchmark_mass
            ),
            "calculated_heat_flux_net_lateral": heat_lateral,
            "benchmark_heat_flux_net_lateral_prime": benchmark_heat_lateral_prime,
        }
    )

    mass_units = "m2 Pa s-1"
    heat_units = "K m2 Pa s-1"
    out["benchmark_mass_flux_net"].attrs.update(
        {
            "long_name": "Benchmark net lateral mass flux",
            "units": mass_units,
            "sign_convention": "positive into domain",
            "diagnostic_figure": "5.1",
        }
    )
    out["calculated_mass_flux_net_lateral"].attrs.update(
        {
            "long_name": "Calculated net lateral mass flux",
            "units": mass_units,
            "sign_convention": "positive into domain",
            "diagnostic_figure": "5.1",
        }
    )
    out["benchmark_heat_flux_net"].attrs.update(
        {
            "long_name": "Benchmark net lateral full-temperature heat flux",
            "units": heat_units,
            "sign_convention": "positive into domain",
            "diagnostic_figure": "5.1",
        }
    )
    out["calculated_heat_flux_net_lateral_full"].attrs.update(
        {
            "long_name": "Calculated net lateral temperature heat flux plus mass-closure correction",
            "units": heat_units,
            "diagnostic_figure": "5.1",
            "formula": (
                "calculated_heat_flux_net_lateral + "
                "T_domain_avg * calculated_mass_flux_net_lateral"
            ),
        }
    )
    out["calculated_heat_flux_net_lateral_full_benchmark_mass"].attrs.update(
        {
            "long_name": (
                "Calculated net lateral full-temperature heat flux plus "
                "benchmark mass flux for mass-closure correction"
            ),
            "units": heat_units,
            "diagnostic_figure": "5.1",
            "formula": (
                "calculated_heat_flux_net_lateral + "
                "T_domain_avg * benchmark_mass_flux_net"
            ),
        }
    )
    out["calculated_heat_flux_net_lateral"].attrs.update(
        {
            "long_name": "Calculated net lateral temperature heat flux",
            "units": heat_units,
            "diagnostic_figure": "5.1",
        }
    )
    out["benchmark_heat_flux_net_lateral_prime"].attrs.update(
        {
            "long_name": "Benchmark net lateral temperature-anomaly heat flux",
            "units": heat_units,
            "diagnostic_figure": "5.1",
            "formula": (
                "benchmark_heat_flux_net - benchmark_mass_flux_net * T_domain_avg"
            ),
        }
    )

    return out


def require_full_column_benchmark_domain(
    DomainSpecs: DomainRequest | DomainSpec,
) -> None:
    """Reject ERA5 full-column diagnostics for a partial atmospheric domain."""
    if DomainSpecs.zg_bottom != "surface_pressure":
        raise ValueError(
            "ERA5 vithe/viec/vithed/vimad benchmarks require "
            "zg_bottom='surface_pressure'."
        )
    required_top_pressure = config.FULL_COLUMN_BENCHMARK_TOP_PRESSURE_PA
    if not np.isclose(
        float(DomainSpecs.zg_top_pressure),
        required_top_pressure,
        rtol=0.0,
        atol=1.0e-6,
    ):
        raise ValueError(
            "ERA5 vithe/viec/vithed/vimad benchmarks require a full-atmosphere "
            "pressure-level domain with zg_top_pressure = "
            f"{required_top_pressure:g} Pa (1 hPa)."
        )


def compute_full_column_benchmark_terms(
    benchmark_ds: xr.Dataset,
    horizontal_cell_areas: xr.DataArray,
    *,
    output_time: xr.DataArray,
    domain_volume: xr.DataArray,
    T_domain_avg: xr.DataArray,
    dV_dt: xr.DataArray,
    benchmark_mass_flux_net: xr.DataArray,
    benchmark_heat_flux_net: xr.DataArray,
) -> xr.Dataset:
    """Return ERA5 full-column heating benchmarks on the budget output axis."""
    required = ("vithe", "viec", "vithed", "vimad")
    missing = [name for name in required if name not in benchmark_ds]
    if missing:
        raise ValueError(
            f"ERA5 full-column benchmark dataset is missing variables: {missing}"
        )

    expected_dims = ("time", "lat", "lon")
    for name in required:
        if benchmark_ds[name].dims != expected_dims:
            raise ValueError(
                f"Benchmark variable {name!r} must have dims "
                f"{expected_dims}, got {benchmark_ds[name].dims}."
            )

    if horizontal_cell_areas.dims != ("lat", "lon"):
        raise ValueError(
            "Horizontal cell areas must have dims ('lat', 'lon') for "
            "full-column benchmark integration."
        )

    area_weights = xr.ones_like(horizontal_cell_areas, dtype="float64")

    def _area_integral(name: str) -> xr.DataArray:
        integrated = integrals.area_integral(
            benchmark_ds[name].astype("float64"),
            horizontal_cell_areas,
            area_weights,
        )
        return integrated.reset_coords(drop=True).rename(f"benchmark_{name}")

    benchmark_vithe_full = _area_integral("vithe")
    benchmark_viec_full = _area_integral("viec")
    benchmark_vithed_full = _area_integral("vithed")
    benchmark_vimad_full = _area_integral("vimad")

    conversion = config.g / config.cp
    thermal_content_full = (benchmark_vithe_full * conversion).rename(
        "benchmark_thermal_content"
    )
    storage_full = compute_time_derivative(thermal_content_full).rename(
        "benchmark_storage_term"
    )
    benchmark_T_domain_avg_full = (thermal_content_full / domain_volume).rename(
        "benchmark_T_domain_avg"
    )
    benchmark_mean_temperature_storage_full = (
        compute_time_derivative(benchmark_T_domain_avg_full)
        * domain_volume.sel(time=output_time)
    ).rename("benchmark_mean_temperature_storage_term")
    benchmark_volume_change_storage_full = (
        benchmark_T_domain_avg_full.sel(time=output_time)
        * compute_time_derivative(domain_volume)
    ).rename("benchmark_volume_change_storage_term")

    benchmark_vithe = benchmark_vithe_full.sel(time=output_time)
    benchmark_viec = benchmark_viec_full.sel(time=output_time)
    benchmark_vithed = benchmark_vithed_full.sel(time=output_time)
    benchmark_vimad = benchmark_vimad_full.sel(time=output_time)
    thermal_content = thermal_content_full.sel(time=output_time)
    storage = storage_full.sel(time=output_time)
    benchmark_T_domain_avg = benchmark_T_domain_avg_full.sel(time=output_time)
    benchmark_mean_temperature_storage = benchmark_mean_temperature_storage_full.sel(
        time=output_time
    )
    benchmark_volume_change_storage = benchmark_volume_change_storage_full.sel(
        time=output_time
    )
    adiabatic = (benchmark_viec * conversion).rename("benchmark_adiabatic_term")
    heat_flux_divergence = (benchmark_vithed * conversion).rename(
        "benchmark_heat_flux_divergence"
    )
    heat_flux_divergence_from_walls = (
        -benchmark_heat_flux_net.sel(time=output_time)
    ).rename("benchmark_heat_flux_divergence_from_walls")
    mass_flux_divergence = (benchmark_vimad * config.g).rename(
        "benchmark_mass_flux_divergence"
    )
    mass_flux_divergence_from_walls = (
        -benchmark_mass_flux_net.sel(time=output_time)
    ).rename("benchmark_mass_flux_divergence_from_walls")
    diabatic_physical = (storage + heat_flux_divergence - adiabatic).rename(
        "benchmark_diabatic_term_physical"
    )

    benchmark_mass_residual = (
        benchmark_mass_flux_net.sel(time=output_time) - dV_dt.sel(time=output_time)
    ).rename("benchmark_mass_residual")
    benchmark_residual_heat = (
        benchmark_mass_residual * T_domain_avg.sel(time=output_time)
    ).rename("benchmark_residual_heat")
    diabatic_workflow = (diabatic_physical + benchmark_residual_heat).rename(
        "benchmark_diabatic_term"
    )

    out = xr.Dataset(
        {
            "benchmark_vithe": benchmark_vithe,
            "benchmark_viec": benchmark_viec,
            "benchmark_vithed": benchmark_vithed,
            "benchmark_vimad": benchmark_vimad,
            "benchmark_thermal_content": thermal_content,
            "benchmark_storage_term": storage,
            "benchmark_T_domain_avg": benchmark_T_domain_avg,
            "benchmark_mean_temperature_storage_term": (
                benchmark_mean_temperature_storage
            ),
            "benchmark_volume_change_storage_term": (benchmark_volume_change_storage),
            "benchmark_adiabatic_term": adiabatic,
            "benchmark_heat_flux_divergence": heat_flux_divergence,
            "benchmark_heat_flux_divergence_from_walls": (
                heat_flux_divergence_from_walls
            ),
            "benchmark_mass_flux_divergence": mass_flux_divergence,
            "benchmark_mass_flux_divergence_from_walls": (
                mass_flux_divergence_from_walls
            ),
            "benchmark_mass_residual": benchmark_mass_residual,
            "benchmark_residual_heat": benchmark_residual_heat,
            "benchmark_diabatic_term_physical": diabatic_physical,
            "benchmark_diabatic_term": diabatic_workflow,
        }
    )

    source_attrs = {
        "benchmark_vithe": (
            "Area integral of ERA5 vertical integral of thermal energy",
            "J",
            "vithe",
            162060,
        ),
        "benchmark_viec": (
            "Area integral of ERA5 vertical integral of energy conversion",
            "W",
            "viec",
            162064,
        ),
        "benchmark_vithed": (
            "Area integral of ERA5 divergence of vertically integrated thermal energy flux",
            "W",
            "vithed",
            162083,
        ),
        "benchmark_vimad": (
            "Area integral of ERA5 divergence of vertically integrated mass flux",
            "kg s-1",
            "vimad",
            162081,
        ),
    }
    for name, (long_name, units, short_name, param_id) in source_attrs.items():
        out[name].attrs.update(
            {
                "long_name": long_name,
                "units": units,
                "source_short_name": short_name,
                "source_param_id": param_id,
                "spatial_reduction": "horizontal cell-area integral over domain",
                "time_semantics": "instantaneous ERA5 analysis",
            }
        )

    project_units = "K m2 Pa s-1"
    out["benchmark_thermal_content"].attrs.update(
        {
            "long_name": "ERA5 benchmark pressure-volume thermal content",
            "units": "K m2 Pa",
            "formula": "(g / cp) * benchmark_vithe",
        }
    )
    out["benchmark_storage_term"].attrs.update(
        {
            "long_name": "ERA5 benchmark full-column thermal storage tendency",
            "units": project_units,
            "formula": "centered_time_derivative(benchmark_thermal_content)",
        }
    )
    out["benchmark_T_domain_avg"].attrs = {
        "long_name": "ERA5 benchmark full-column volume-mean temperature",
        "units": "K",
        "formula": "benchmark_thermal_content / domain_volume_true",
    }
    out["benchmark_mean_temperature_storage_term"].attrs = {
        "long_name": "ERA5 benchmark mean-temperature storage tendency",
        "units": project_units,
        "formula": (
            "domain_volume_true * centered_time_derivative(benchmark_T_domain_avg)"
        ),
    }
    out["benchmark_volume_change_storage_term"].attrs = {
        "long_name": "ERA5 benchmark volume-change storage tendency",
        "units": project_units,
        "formula": (
            "benchmark_T_domain_avg * centered_time_derivative(domain_volume_true)"
        ),
    }
    out["benchmark_adiabatic_term"].attrs.update(
        {
            "long_name": "ERA5 benchmark adiabatic pressure-work term",
            "units": project_units,
            "formula": "(g / cp) * benchmark_viec",
            "sign_convention": "positive compressional warming",
        }
    )
    out["benchmark_heat_flux_divergence"].attrs.update(
        {
            "long_name": "ERA5 benchmark thermal-energy flux divergence",
            "units": project_units,
            "formula": "(g / cp) * benchmark_vithed",
            "sign_convention": "positive divergence out of domain",
        }
    )
    out["benchmark_heat_flux_divergence_from_walls"].attrs = {
        "long_name": "ERA5 thermal-energy flux divergence from wall fluxes",
        "units": project_units,
        "formula": "-benchmark_heat_flux_net",
        "sign_convention": "positive divergence out of domain",
    }
    out["benchmark_mass_flux_divergence"].attrs = {
        "long_name": "ERA5 mass-flux divergence",
        "units": "m2 Pa s-1",
        "formula": "g * benchmark_vimad",
        "sign_convention": "positive divergence out of domain",
    }
    out["benchmark_mass_flux_divergence_from_walls"].attrs = {
        "long_name": "ERA5 mass-flux divergence from wall fluxes",
        "units": "m2 Pa s-1",
        "formula": "-benchmark_mass_flux_net",
        "sign_convention": "positive divergence out of domain",
    }
    out["benchmark_mass_residual"].attrs.update(
        {
            "long_name": "ERA5 benchmark full-column mass-closure residual",
            "units": "m2 Pa s-1",
            "formula": "benchmark_mass_flux_net - dV_dt_true",
            "sign_convention": "positive net inflow exceeds volume tendency",
        }
    )
    out["benchmark_residual_heat"].attrs.update(
        {
            "long_name": "ERA5 heat-scaled mass-closure residual",
            "units": project_units,
            "formula": "benchmark_mass_residual * T_domain_avg",
        }
    )
    out["benchmark_diabatic_term_physical"].attrs.update(
        {
            "long_name": "ERA5 physical full-temperature diabatic residual",
            "units": project_units,
            "formula": (
                "benchmark_storage_term + benchmark_heat_flux_divergence "
                "- benchmark_adiabatic_term"
            ),
        }
    )
    out["benchmark_diabatic_term"].attrs.update(
        {
            "long_name": "ERA5 workflow-defined volume-average diabatic residual",
            "units": project_units,
            "formula": ("benchmark_diabatic_term_physical + benchmark_residual_heat"),
        }
    )
    return out


def compute_benchmark_output_face_fluxes(
    benchmark_mass_fluxes: xr.Dataset,
    benchmark_heat_fluxes: xr.Dataset,
    output_time: xr.DataArray,
) -> xr.Dataset:
    """Return per-face benchmark fluxes in the output-file sign convention."""
    faces = ("north", "south", "east", "west")
    mass_face_names = [
        f"benchmark_mass_flux_{face}"
        for face in faces
        if f"benchmark_mass_flux_{face}" in benchmark_mass_fluxes
    ]
    heat_face_names = [
        f"benchmark_heat_flux_{face}"
        for face in faces
        if f"benchmark_heat_flux_{face}" in benchmark_heat_fluxes
    ]

    parts = []
    if mass_face_names:
        parts.append(-benchmark_mass_fluxes[mass_face_names].sel(time=output_time))
    if heat_face_names:
        parts.append(-benchmark_heat_fluxes[heat_face_names].sel(time=output_time))

    if parts:
        out = xr.merge(parts, compat="equals", join="exact")
    else:
        out = xr.Dataset(coords={"time": output_time})

    for name in mass_face_names:
        out[name].attrs.update(
            {
                "long_name": name.replace("_", " ").title(),
                "units": "m2 Pa s-1",
                "sign_convention": "positive into domain",
                "diagnostic_figure": "5",
            }
        )
    for name in heat_face_names:
        out[name].attrs.update(
            {
                "long_name": name.replace("_", " ").title(),
                "units": "K m2 Pa s-1",
                "sign_convention": "positive into domain",
                "diagnostic_figure": "5",
            }
        )

    return out
