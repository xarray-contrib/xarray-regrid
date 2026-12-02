import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_array_equal

from xarray_regrid import Grid, create_regridding_dataset

EXP_LABELS = np.array([0, 1, 2, 3])  # labels that are in the dummy data


@pytest.fixture
def dummy_lc_data():
    data = np.array(
        [
            [2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0],
            [2, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [3, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
            [3, 3, 3, 3, 0, 0, 0, 0, 1, 1, 1],
            [3, 3, 0, 3, 0, 0, 0, 0, 1, 1, 1],
        ]
    )
    lat_coords = np.linspace(0, 40, num=11)
    lon_coords = np.linspace(0, 40, num=11)

    ds = xr.Dataset(
        data_vars={
            "lc": (["longitude", "latitude"], data),
        },
        coords={
            "longitude": (["longitude"], lon_coords),
            "latitude": (["latitude"], lat_coords),
        },
        attrs={"test": "not empty"},
    )
    ds["longitude"].attrs = {"units": "degrees_east"}
    ds["latitude"].attrs = {"units": "degrees_north"}
    return ds


def make_expected_ds(expected_data) -> xr.Dataset:
    lat_coords = np.linspace(0, 40, num=6)
    lon_coords = np.linspace(0, 40, num=6)

    return xr.Dataset(
        data_vars={
            "lc": (["longitude", "latitude"], expected_data),
        },
        coords={
            "longitude": (["longitude"], lon_coords),
            "latitude": (["latitude"], lat_coords),
        },
    )


@pytest.fixture
def dummy_target_grid():
    new_grid = Grid(
        north=40,
        east=40,
        south=0,
        west=0,
        resolution_lat=8,
        resolution_lon=8,
    )
    return create_regridding_dataset(new_grid)


@pytest.fixture
def oversized_dummy_target_grid():
    new_grid = Grid(
        north=48,
        east=48,
        south=-8,
        west=-8,
        resolution_lat=8,
        resolution_lon=8,
    )
    return create_regridding_dataset(new_grid)


def test_most_common(dummy_lc_data, dummy_target_grid):
    expected_data = np.array(
        [
            [2, 2, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [3, 3, 0, 0, 0, 1],
        ],
        dtype="uint8",
    )
    input_data_int = dummy_lc_data["lc"].astype("uint8")

    regrid_result = input_data_int.regrid.most_common(
        dummy_target_grid,
        values=EXP_LABELS,
    )
    xr.testing.assert_equal(
        regrid_result,
        make_expected_ds(expected_data)["lc"],
    )

    assert regrid_result.dtype == input_data_int.dtype


def test_least_common(dummy_lc_data, dummy_target_grid):
    # Currently just test if the method runs: code is 99% the same as most_common
    dummy_lc_data["lc"].regrid.least_common(
        dummy_target_grid,
        values=EXP_LABELS,
    )


def test_oversized_most_common(dummy_lc_data, oversized_dummy_target_grid):
    expected_data = np.array(
        [
            [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            [np.nan, 2, 2, 0, 0, 0, 0, np.nan],
            [np.nan, 0, 0, 0, 0, 0, 0, np.nan],
            [np.nan, 0, 0, 0, 0, 0, 0, np.nan],
            [np.nan, 0, 0, 0, 0, 0, 0, np.nan],
            [np.nan, 0, 0, 0, 0, 0, 0, np.nan],
            [np.nan, 3, 3, 0, 0, 0, 1, np.nan],
            [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        ]
    )

    lat_coords = np.linspace(-8, 48, num=8)
    lon_coords = np.linspace(-8, 48, num=8)

    expected = xr.Dataset(
        data_vars={
            "lc": (["longitude", "latitude"], expected_data),
        },
        coords={
            "longitude": (["longitude"], lon_coords),
            "latitude": (["latitude"], lat_coords),
        },
    )
    xr.testing.assert_equal(
        dummy_lc_data["lc"].regrid.most_common(
            oversized_dummy_target_grid,
            values=EXP_LABELS,
        ),
        expected["lc"],
    )


def test_attrs_dataarray(dummy_lc_data, dummy_target_grid):
    dummy_lc_data["lc"].attrs = {"test": "testing"}
    da_regrid = dummy_lc_data["lc"].regrid.most_common(
        dummy_target_grid,
        values=EXP_LABELS,
    )
    assert da_regrid.attrs != {}
    assert da_regrid.attrs == dummy_lc_data["lc"].attrs
    assert da_regrid["longitude"].attrs == dummy_target_grid["longitude"].attrs


@pytest.mark.xfail  # most common currently does not work for datasets
def test_attrs_dataset(dummy_lc_data, dummy_target_grid):
    ds_regrid = dummy_lc_data.regrid.most_common(
        dummy_target_grid,
        values=EXP_LABELS,
    )
    assert ds_regrid.attrs != {}
    assert ds_regrid.attrs == dummy_lc_data.attrs
    assert ds_regrid["longitude"].attrs == dummy_target_grid["longitude"].attrs


@pytest.mark.parametrize("dataarray", [True])  # most common does not work for datasets
def test_coord_order_original(dummy_lc_data, dummy_target_grid, dataarray):
    input_data = dummy_lc_data["lc"] if dataarray else dummy_lc_data
    ds_regrid = input_data.regrid.most_common(
        dummy_target_grid,
        values=EXP_LABELS,
    )
    assert_array_equal(ds_regrid["latitude"], dummy_target_grid["latitude"])
    assert_array_equal(ds_regrid["longitude"], dummy_target_grid["longitude"])


@pytest.mark.parametrize("coord", ["latitude", "longitude"])
@pytest.mark.parametrize("dataarray", [True])  # most common does not work for datasets
def test_coord_order_reversed(dummy_lc_data, dummy_target_grid, coord, dataarray):
    input_data = dummy_lc_data["lc"] if dataarray else dummy_lc_data
    dummy_target_grid[coord] = list(reversed(dummy_target_grid[coord]))
    ds_regrid = input_data.regrid.most_common(
        dummy_target_grid,
        values=EXP_LABELS,
    )
    assert_array_equal(ds_regrid["latitude"], dummy_target_grid["latitude"])
    assert_array_equal(ds_regrid["longitude"], dummy_target_grid["longitude"])


def test_min(dummy_lc_data, dummy_target_grid):
    expected_data = np.array(
        [
            [2.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    )

    xr.testing.assert_equal(
        dummy_lc_data["lc"].astype(float).regrid.stat(dummy_target_grid, "min"),
        make_expected_ds(expected_data)["lc"],
    )


@pytest.mark.filterwarnings("error:No fill_value is provided")
def test_stat_float_dataset_with_default_fill(
    dummy_lc_data, oversized_dummy_target_grid
):
    data = dummy_lc_data.astype("float32")
    actual = data.regrid.stat(oversized_dummy_target_grid, "sum")
    expected = data.regrid.stat(oversized_dummy_target_grid, "sum", fill_value=np.nan)

    xr.testing.assert_identical(actual, expected)
    assert actual["lc"].isnull().any()
    assert actual["lc"].notnull().any()


def test_stat_mixed_dataset_warns_for_integer_default_fill(dummy_lc_data):
    data = dummy_lc_data.assign(fraction=dummy_lc_data["lc"].astype("float32") / 2)
    # The outer bins contain source samples, but their centers lie outside the grid.
    target = Grid(
        north=41, east=41, south=-1, west=-1, resolution_lat=6, resolution_lon=6
    ).create_regridding_dataset()

    with pytest.warns(UserWarning, match="No fill_value is provided"):
        actual = data.regrid.stat(target, "sum")
    with pytest.warns(UserWarning, match="No fill_value is provided"):
        expected_lc = data["lc"].regrid.stat(target, "sum")
    expected = xr.Dataset(
        {"lc": expected_lc, "fraction": data["fraction"].regrid.stat(target, "sum")},
        attrs=data.attrs,
    )

    xr.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("dataarray", [False, True], ids=["dataset", "dataarray"])
@pytest.mark.filterwarnings("error:No fill_value is provided")
def test_stat_timedelta_keeps_nat_padding(
    dummy_lc_data, oversized_dummy_target_grid, dataarray
):
    data = dummy_lc_data.astype("timedelta64[h]")
    if dataarray:
        data = data["lc"]
    actual = data.regrid.stat(oversized_dummy_target_grid, "sum")
    if not dataarray:
        actual = actual["lc"]

    assert np.issubdtype(actual.dtype, np.timedelta64)
    assert actual.isnull().any()
    assert actual.notnull().any()


def test_var(dummy_lc_data, dummy_target_grid):
    expected_data = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.75, 0.75, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [2.25, 0.0, 0.0, 0.0, 0.0, 0.25],
            [0.0, 1.6875, 2.25, 0.0, 0.25, 0.0],
        ]
    )

    xr.testing.assert_equal(
        dummy_lc_data["lc"].astype(float).regrid.stat(dummy_target_grid, "var"),
        make_expected_ds(expected_data)["lc"],
    )


def test_unsorted_coords(dummy_lc_data, dummy_target_grid):
    """Should pass if the input data has coords that are not ordered."""
    expected_data = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.75, 0.75, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [2.25, 0.0, 0.0, 0.0, 0.0, 0.25],
            [0.0, 1.6875, 2.25, 0.0, 0.25, 0.0],
        ]
    )
    lc_data = dummy_lc_data.copy()

    lc_data["scramble_order"] = lc_data["latitude"] * 0 + np.array(
        [1, 3, 7, 0, 2, 8, 9, -1, 5, 11, 12]
    )
    lc_data = lc_data.sortby("scramble_order")

    xr.testing.assert_equal(
        lc_data["lc"].astype(float).regrid.stat(dummy_target_grid, "var"),
        make_expected_ds(expected_data)["lc"],
    )
