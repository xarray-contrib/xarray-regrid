"""Tests verifying Dask laziness and NumPy/Dask equivalence across all methods."""

from typing import Any

import numpy as np
import pytest
import xarray as xr

import xarray_regrid
from xarray_regrid.utils import format_for_regrid

try:
    import dask.array as da
    from dask.callbacks import Callback
except ImportError:
    da = None
    Callback = object  # type: ignore[assignment,misc]

HAS_DASK = da is not None
LABELS = np.array([0, 1, 2, 3], dtype=np.int32)
DASK_CHUNK_SCHEMES = [
    pytest.param({}, id="single-chunk"),
    pytest.param({"time": 1}, id="time-chunked"),
    pytest.param({"latitude": 9, "longitude": 18}, id="spatial-chunked"),
]


class _RaiseOnCompute(Callback):
    """Dask callback that fails if any computation is triggered."""

    def _start(self, dsk: Any) -> None:
        del dsk
        msg = "Unexpected Dask computation triggered during lazy regridding."
        raise AssertionError(msg)


def _is_dask_backed(obj: xr.DataArray | xr.Dataset) -> bool:
    if da is None:
        return False
    if isinstance(obj, xr.DataArray):
        return isinstance(obj.data, da.Array)
    return bool(obj.data_vars) and all(
        isinstance(var.data, da.Array) for var in obj.data_vars.values()
    )


@pytest.fixture
def synthetic_float_ds() -> xr.Dataset:
    """Global-ish finite float dataset exercising polar and wraparound padding."""
    rng = np.random.default_rng(42)
    lat = np.linspace(-85.0, 85.0, 18)
    lon = np.linspace(5.0, 355.0, 36)
    time = np.arange(3)
    temp = rng.normal(loc=280.0, scale=10.0, size=(3, 18, 36))
    precip = rng.uniform(0.0, 5.0, size=(3, 18, 36))
    return xr.Dataset(
        {
            "temp": (("time", "latitude", "longitude"), temp),
            "precip": (("time", "latitude", "longitude"), precip),
        },
        coords={"time": time, "latitude": lat, "longitude": lon},
    )


@pytest.fixture
def synthetic_nan_ds(synthetic_float_ds: xr.Dataset) -> xr.Dataset:
    """Copy of synthetic_float_ds with NaN values to test skipna behavior."""
    ds = synthetic_float_ds.copy(deep=True)
    ds["precip"].values[0, 2:4, 5:8] = np.nan
    return ds


@pytest.fixture
def synthetic_categorical_da() -> xr.DataArray:
    """Integer DataArray for mode/anti-mode regridding."""
    rng = np.random.default_rng(123)
    lat = np.linspace(0.0, 40.0, 18)
    lon = np.linspace(0.0, 40.0, 18)
    time = np.arange(2)
    data = rng.integers(0, len(LABELS), size=(2, 18, 18), dtype=np.int32)
    return xr.DataArray(
        data,
        dims=("time", "latitude", "longitude"),
        coords={"time": time, "latitude": lat, "longitude": lon},
        name="lc",
    )


@pytest.fixture
def global_target_grid() -> xr.Dataset:
    return xarray_regrid.Grid(
        north=90,
        east=180,
        south=-90,
        west=-180,
        resolution_lat=20,
        resolution_lon=20,
    ).create_regridding_dataset()


@pytest.fixture
def regional_target_grid() -> xr.Dataset:
    return xarray_regrid.Grid(
        north=40,
        east=40,
        south=0,
        west=0,
        resolution_lat=10,
        resolution_lon=10,
    ).create_regridding_dataset()


@pytest.mark.skipif(not HAS_DASK, reason="dask required")
@pytest.mark.parametrize("method", ["linear", "nearest", "cubic"])
@pytest.mark.parametrize("as_dataarray", [True, False], ids=["DataArray", "Dataset"])
@pytest.mark.parametrize("chunks", DASK_CHUNK_SCHEMES)
def test_interp_methods_are_lazy_and_match_eager(
    synthetic_float_ds: xr.Dataset,
    global_target_grid: xr.Dataset,
    method: str,
    as_dataarray: bool,
    chunks: dict[str, int],
) -> None:
    eager_in: xr.DataArray | xr.Dataset = (
        synthetic_float_ds["temp"] if as_dataarray else synthetic_float_ds
    )
    lazy_in = eager_in.chunk(chunks)

    expected = getattr(eager_in.regrid, method)(global_target_grid)
    assert not _is_dask_backed(expected)

    with _RaiseOnCompute():
        lazy_out = getattr(lazy_in.regrid, method)(global_target_grid)

    assert _is_dask_backed(lazy_out)
    xr.testing.assert_allclose(lazy_out.compute(), expected)


@pytest.mark.skipif(not HAS_DASK, reason="dask required")
@pytest.mark.parametrize("skipna", [True, False], ids=["skipna-True", "skipna-False"])
@pytest.mark.parametrize("as_dataarray", [True, False], ids=["DataArray", "Dataset"])
@pytest.mark.parametrize("chunks", DASK_CHUNK_SCHEMES)
def test_conservative_is_lazy_and_match_eager(
    synthetic_nan_ds: xr.Dataset,
    global_target_grid: xr.Dataset,
    skipna: bool,
    as_dataarray: bool,
    chunks: dict[str, int],
) -> None:
    eager_in: xr.DataArray | xr.Dataset = (
        synthetic_nan_ds["precip"] if as_dataarray else synthetic_nan_ds
    )
    lazy_in = eager_in.chunk(chunks)

    expected = eager_in.regrid.conservative(
        global_target_grid, latitude_coord="latitude", skipna=skipna
    )
    assert not _is_dask_backed(expected)

    with _RaiseOnCompute():
        lazy_out = lazy_in.regrid.conservative(
            global_target_grid, latitude_coord="latitude", skipna=skipna
        )

    assert _is_dask_backed(lazy_out)
    xr.testing.assert_allclose(lazy_out.compute(), expected)


@pytest.mark.skipif(not HAS_DASK, reason="dask required")
def test_conservative_output_chunks_is_lazy(
    synthetic_float_ds: xr.Dataset,
    global_target_grid: xr.Dataset,
) -> None:
    lazy_in = synthetic_float_ds["temp"].chunk({"latitude": 9, "longitude": 18})
    expected = synthetic_float_ds["temp"].regrid.conservative(
        global_target_grid, latitude_coord="latitude"
    )

    with _RaiseOnCompute():
        lazy_out = lazy_in.regrid.conservative(
            global_target_grid,
            latitude_coord="latitude",
            output_chunks={"latitude": 5, "longitude": 10},
        )

    assert _is_dask_backed(lazy_out)
    assert lazy_out.chunksizes["latitude"] == (5, 5)
    assert lazy_out.chunksizes["longitude"] == (10, 9)
    xr.testing.assert_allclose(lazy_out.compute(), expected)


@pytest.mark.skipif(not HAS_DASK, reason="dask required")
@pytest.mark.parametrize("stat", ["sum", "mean", "var", "std", "min", "max"])
@pytest.mark.parametrize("chunks", DASK_CHUNK_SCHEMES)
def test_stat_dataarray_is_lazy_and_match_eager(
    synthetic_float_ds: xr.Dataset,
    global_target_grid: xr.Dataset,
    stat: str,
    chunks: dict[str, int],
) -> None:
    eager_in = synthetic_float_ds["temp"]
    lazy_in = eager_in.chunk(chunks)

    expected = eager_in.regrid.stat(global_target_grid, stat)
    assert not _is_dask_backed(expected)

    with _RaiseOnCompute():
        lazy_out = lazy_in.regrid.stat(global_target_grid, stat)

    assert _is_dask_backed(lazy_out)
    xr.testing.assert_allclose(lazy_out.compute(), expected)


@pytest.mark.skipif(not HAS_DASK, reason="dask required")
@pytest.mark.parametrize("chunks", [{}, {"time": 1}], ids=["single", "time-chunked"])
def test_stat_median_is_lazy_and_match_eager(
    synthetic_float_ds: xr.Dataset,
    global_target_grid: xr.Dataset,
    chunks: dict[str, int],
) -> None:
    eager_in = synthetic_float_ds["temp"]
    lazy_in = eager_in.chunk(chunks)

    expected = eager_in.regrid.stat(global_target_grid, "median")
    assert not _is_dask_backed(expected)

    with _RaiseOnCompute():
        lazy_out = lazy_in.regrid.stat(global_target_grid, "median")

    assert _is_dask_backed(lazy_out)
    xr.testing.assert_allclose(lazy_out.compute(), expected)


@pytest.mark.skipif(not HAS_DASK, reason="dask required")
@pytest.mark.parametrize("chunks", DASK_CHUNK_SCHEMES)
def test_stat_dataset_is_lazy_and_match_eager(
    synthetic_float_ds: xr.Dataset,
    global_target_grid: xr.Dataset,
    chunks: dict[str, int],
) -> None:
    eager_in = synthetic_float_ds
    lazy_in = eager_in.chunk(chunks)

    expected = eager_in.regrid.stat(global_target_grid, "mean", fill_value=np.nan)
    assert not _is_dask_backed(expected)

    with _RaiseOnCompute():
        lazy_out = lazy_in.regrid.stat(global_target_grid, "mean", fill_value=np.nan)

    assert _is_dask_backed(lazy_out)
    xr.testing.assert_allclose(lazy_out.compute(), expected)


@pytest.mark.skipif(not HAS_DASK, reason="dask required")
@pytest.mark.parametrize("method", ["most_common", "least_common"])
@pytest.mark.parametrize("chunks", DASK_CHUNK_SCHEMES)
def test_mode_methods_are_lazy_and_match_eager(
    synthetic_categorical_da: xr.DataArray,
    regional_target_grid: xr.Dataset,
    method: str,
    chunks: dict[str, int],
) -> None:
    eager_in = synthetic_categorical_da
    lazy_in = eager_in.chunk(chunks)

    expected = getattr(eager_in.regrid, method)(regional_target_grid, values=LABELS)
    assert not _is_dask_backed(expected)

    with _RaiseOnCompute():
        lazy_out = getattr(lazy_in.regrid, method)(regional_target_grid, values=LABELS)

    assert _is_dask_backed(lazy_out)
    xr.testing.assert_equal(lazy_out.compute(), expected)


@pytest.mark.skipif(not HAS_DASK, reason="dask required")
@pytest.mark.parametrize("chunks", DASK_CHUNK_SCHEMES)
def test_format_for_regrid_is_lazy(
    synthetic_float_ds: xr.Dataset,
    global_target_grid: xr.Dataset,
    chunks: dict[str, int],
) -> None:
    lazy_in = synthetic_float_ds.chunk(chunks)

    with _RaiseOnCompute():
        formatted = format_for_regrid(lazy_in, global_target_grid)

    assert _is_dask_backed(formatted)
    expected = format_for_regrid(synthetic_float_ds, global_target_grid)
    xr.testing.assert_allclose(formatted.compute(), expected)


def test_all_methods_run_eagerly_without_dask(
    synthetic_float_ds: xr.Dataset,
    synthetic_categorical_da: xr.DataArray,
    global_target_grid: xr.Dataset,
    regional_target_grid: xr.Dataset,
) -> None:
    """Verify every regridding method works on NumPy inputs and stays non-Dask."""
    for method in ["linear", "nearest", "cubic"]:
        out_ds = getattr(synthetic_float_ds.regrid, method)(global_target_grid)
        out_da = getattr(synthetic_float_ds["temp"].regrid, method)(global_target_grid)
        assert not _is_dask_backed(out_ds)
        assert not _is_dask_backed(out_da)

    out_cons = synthetic_float_ds.regrid.conservative(
        global_target_grid, latitude_coord="latitude"
    )
    assert not _is_dask_backed(out_cons)

    out_stat = synthetic_float_ds["temp"].regrid.stat(global_target_grid, "mean")
    assert not _is_dask_backed(out_stat)

    out_mode = synthetic_categorical_da.regrid.most_common(
        regional_target_grid, values=LABELS
    )
    out_anti = synthetic_categorical_da.regrid.least_common(
        regional_target_grid, values=LABELS
    )
    assert not _is_dask_backed(out_mode)
    assert not _is_dask_backed(out_anti)
