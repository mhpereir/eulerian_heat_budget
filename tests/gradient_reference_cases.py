"""Deterministic states shared by independent legacy-reference capture and tests."""

from dataclasses import replace

import numpy as np
import xarray as xr

from src.specs import DomainRequest


def make_case(name):
    time = np.arange("2021-06-01T00", "2021-06-01T05", dtype="datetime64[h]")
    level = [
        100000.0,
        92500.0,
        85000.0,
        70000.0,
        60000.0,
        50000.0,
        40000.0,
        30000.0,
        20000.0,
    ]
    ds = xr.Dataset(
        coords={
            "time": time,
            "level": level,
            "lat": np.arange(40.0, 47.0),
            "lon": np.arange(-126.0, -119.0),
        }
    )
    ones = xr.DataArray(
        np.ones((5, 9, 7, 7)), dims=("time", "level", "lat", "lon"), coords=ds.coords
    )
    hours = xr.DataArray(np.arange(5), dims="time", coords={"time": time})
    x, y = ds.lon + 123, ds.lat - 43
    ds["T"] = (
        (270 + 2e-4 * ds.level + 0.03 * x**2 + 0.05 * y + 0.02 * hours)
        .broadcast_like(ones)
        .assign_attrs(units="K")
    )
    ds["u"] = (2 + 0.1 * x).broadcast_like(ones)
    ds["v"] = (-1 + 0.03 * y).broadcast_like(ones)
    ds["w"] = (0.02 + 1e-7 * ds.level + 0.0001 * x).broadcast_like(ones)
    sp = (91000 + 260 * hours + 800 * x + 400 * y).broadcast_like(
        ones.isel(level=0, drop=True)
    )
    request = DomainRequest(
        (40.0, 46.0, -126.0, -120.0), 1, 30000.0, "surface_pressure", None
    )
    if name == "fixed":
        sp = xr.full_like(sp, 105000.0)
        request = replace(
            request, zg_bottom="pressure_level", zg_bottom_pressure=70000.0
        )
    elif name == "overflow":
        sp = sp + 15000
    elif name != "terrain":
        raise ValueError(name)
    ds["sp"] = sp
    ds["T2m"] = 270 + 2e-4 * sp + 0.03 * x**2 + 0.05 * y + 0.02 * hours
    ds["u10"] = (1 + 0.1 * x).broadcast_like(sp)
    ds["v10"] = (-0.5 + 0.03 * y).broadcast_like(sp)
    return ds, request
