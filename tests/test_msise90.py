import os
from pathlib import Path
from shutil import which

import numpy as np
import pytest
from scipy.constants import atomic_mass

from metablate.atmosphere import AtmMSISE90, compile_msise90


@pytest.fixture(scope="module")
def nasa_archive(tmp_path_factory):
    archive = os.environ.get("MSISE90_ARCHIVE_DIR")
    if archive is None or which("gfortran") is None:
        pytest.skip("Set MSISE90_ARCHIVE_DIR to the NASA reference files and install gfortran.")
    source = Path(archive) / "msise90_sub.for"
    reference = Path(archive) / "msise90_out.txt"
    library = compile_msise90(source, tmp_path_factory.mktemp("msise90") / "msise90.so")
    return library, reference


def test_msise90_matches_nasa_archived_driver(nasa_archive):
    """NASA CCMC MSISE-90 msise90_driver.for and msise90_out.txt at 21b2dfad."""
    library, reference = nasa_archive
    # The archived output starts with 17 blocks of 5 lines. The first two
    # lines of each block give species densities, total density and temperatures.
    lines = reference.read_text().splitlines()[2:]
    expected = np.stack([
        np.fromstring(lines[i] + lines[i + 1], sep=" ") for i in range(0, 85, 5)
    ])
    units = np.array([1e6, 1e6, 1e6, 1e6, 1e6, 1e3, 1e6, 1e6, 1, 1])
    output_names = (
        "He", "O", "N2", "O2", "Ar", "Total", "H", "N", "ExosphericTemperature", "Temperature"
    )

    # Vary each GTD6 input as in the NASA driver, including independently
    # specified local time. Cases 16 and 17 use the seven-element Ap history.
    day = [172, 81] + [172] * 15
    seconds = [29000, 29000, 75000] + [29000] * 14
    altitude = [400, 400, 400, 100] + [400] * 6 + [0, 10, 30, 50, 70, 400, 100]
    latitude = [60] * 4 + [0] + [60] * 12
    longitude = [-70] * 5 + [0] + [-70] * 11
    local_time = [16] * 6 + [4] + [16] * 10
    average_flux = [150] * 7 + [70] + [150] * 9
    flux = [150] * 8 + [180] + [150] * 8
    daily_ap = [4] * 9 + [40] + [4] * 5
    daily = AtmMSISE90(library)
    history = AtmMSISE90(library, geomagnetic_activity=-1)
    actual = []
    for i in range(17):
        time = np.datetime64("2005-01-01") + np.timedelta64(day[i] - 1, "D")
        time += np.timedelta64(seconds[i], "s")
        model, ap = (daily, daily_ap[i]) if i < 15 else (history, [100] * 7)
        density = model.density(
            time, latitude[i], longitude[i], altitude[i] * 1e3,
            f107=flux[i], f107s=average_flux[i], aps=ap,
            local_solar_time=local_time[i], as_dataset=False,
        )
        actual.append([density[name].values.item() for name in output_names])
    np.testing.assert_allclose(actual, expected * units, rtol=0.005, atol=0)

    # All instances share the Fortran switches. A daily call after the history
    # calls must return to the daily-Ap result.
    weather = {"f107": 150, "f107s": 150, "aps": 4, "local_solar_time": 16}
    time = np.datetime64("2005-06-21T08:03:20")
    grid = daily.density(time, 60, -70, [400e3, 100e3, 70e3], **weather)
    assert grid["Total"].dims == ("time", "lon", "lat", "alt")
    np.testing.assert_allclose(grid["Total"].values.ravel(), np.array(actual)[[0, 3, 14], 5])
    np.testing.assert_allclose(
        daily.total_density(time, 60, -70, [400e3, 100e3, 70e3], **weather), grid["Total"].values
    )
    mass = daily.density(time, 60, -70, [400e3, 100e3, 70e3], mass_densities=True, **weather)
    np.testing.assert_allclose(mass["N2"].values, grid["N2"].values * 28.014 * atomic_mass)
    np.testing.assert_allclose(mass["Total"].values, grid["Total"].values)
