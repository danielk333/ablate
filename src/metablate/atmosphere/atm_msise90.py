"""Hedin's MSISE-90 atmosphere and NASA CCMC reference files."""

from __future__ import annotations

from ctypes import CDLL, POINTER, byref, c_float, c_int
from hashlib import sha256
from os import PathLike
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any
from urllib.request import urlopen

import numpy as np
import xarray as xr
from scipy.constants import atomic_mass

from ..types import ArrayLike, AtmosphereData
from .atmosphere import Atmosphere

_ARCHIVE = (
    "https://git.smce.nasa.gov/ccmc-share/modelwebarchive/-/raw/"
    "21b2dfadc8a9c126d55f0e77d28aeb8f85b36b81/MSIS/MSIS90"
)
_CHECKSUMS = {
    "msise90_sub.for": "9d6977284f8060ac4c9c903c173ec9cf0e071df12706df31408e1ce98138994a",
    "msise90_driver.for": "17078461be354513498c961d4baa99d96f717d8401600ed0ec458cd283316721",
    "msise90_out.txt": "69d4de28c816269d4b700071d8457c95883d0d1c055a5a5ae592df35d567541b",
}
_fortran_lock = Lock()


def _download_archive_file(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / name
    checksum = _CHECKSUMS[name]
    if destination.is_file() and sha256(destination.read_bytes()).hexdigest() == checksum:
        return destination
    with urlopen(f"{_ARCHIVE}/{name}", timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected SHA-256 checksum for NASA MSISE-90 file {name}")
    with TemporaryDirectory(dir=directory) as temporary:
        path = Path(temporary) / name
        path.write_bytes(data)
        path.replace(destination)
    return destination


def download_msise90_source(directory: str | PathLike[str]) -> Path:
    """Download the pinned NASA CCMC GTD6 Fortran source and return its path."""
    return _download_archive_file(Path(directory), "msise90_sub.for")


def download_msise90_reference(directory: str | PathLike[str]) -> tuple[Path, Path]:
    """Return paths to NASA's archived test driver and expected CGS output."""
    directory = Path(directory)
    return (
        _download_archive_file(directory, "msise90_driver.for"),
        _download_archive_file(directory, "msise90_out.txt"),
    )


def compile_msise90(
    source: str | PathLike[str],
    library: str | PathLike[str] | None = None,
    compiler: str = "gfortran",
) -> Path:
    """Build the unmodified GTD6 source with GNU Fortran and return the library path."""
    source = Path(source).resolve(strict=True)
    library = source.with_name("msise90.so") if library is None else Path(library).absolute()
    library.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=library.parent) as temporary:
        output = Path(temporary) / library.name
        run(
            [compiler, "-fdec", "-std=legacy", "-fPIC", "-shared", "-O2", source, "-o", output],
            check=True,
        )
        output.replace(library)
    return library


class AtmMSISE90(Atmosphere):
    """MSISE-90 from the archived GTD6 implementation of Hedin (1991).[^1]

    Pass the path to a library built with `compile_msise90`. Density outputs
    always use SI units. The default uses daily Ap. Set
    `geomagnetic_activity=-1` to use the seven-element Ap history.

    [^1]: Hedin AE (1991) Extension of the MSIS thermosphere model into the
        middle and lower atmosphere. J Geophys Res 96:1159-1172.
        https://doi.org/10.1029/90JA02125
    """

    _variables = ("He", "O", "N2", "O2", "Ar", "Total", "H", "N", "ExosphericTemperature", "Temperature")

    def __init__(self, library: str | PathLike[str], geomagnetic_activity: int = 1) -> None:
        super().__init__(["He", "O", "N2", "O2", "Ar", "H", "N"])
        if geomagnetic_activity not in (1, -1):
            raise ValueError("Use 1 for daily Ap or -1 for the seven-element Ap history.")
        self.geomagnetic_activity = geomagnetic_activity
        lib = CDLL(str(Path(library).resolve(strict=True)))
        self._gtd6 = lib.gtd6_
        self._gtd6.argtypes = [
            POINTER(c_int), *[POINTER(c_float)] * 8,
            POINTER(c_int), POINTER(c_float), POINTER(c_float),
        ]
        self._gtd6.restype = None
        self._select = lib.tselec_
        self._select.argtypes = [POINTER(c_float)]
        self._select.restype = None
        lib.meter6_.argtypes = [POINTER(c_int)]
        lib.meter6_.restype = None
        with _fortran_lock:
            lib.meter6_(byref(c_int(1)))  # GNU Fortran LOGICAL, true

    def density(
        self,
        time: ArrayLike,
        lat: ArrayLike,
        lon: ArrayLike,
        alt: ArrayLike,
        f107: ArrayLike | None = None,
        f107s: ArrayLike | None = None,
        aps: ArrayLike | None = None,
        mass_densities: bool = False,
        as_dataset: bool = True,
        local_solar_time: ArrayLike | None = None,
        **kwargs: Any,
    ) -> AtmosphereData:
        """Return density and temperatures on (time, lon, lat, alt) grid axes.

        Inputs use UTC, degrees and metres. `f107` is the previous day's flux and
        `f107s` is the centered 81-day average. Flux and local solar time values
        can be scalar or per time. Daily Ap can be scalar or have shape
        (len(time), 1). Ap history can have shape (7,) or (len(time), 7).
        Missing weather uses PyMSIS historical indices. Local solar time
        defaults to UTC hours plus longitude / 15.

        `Total` is in kg/m^3 and both temperatures are in K. Species are in m^-3
        by default and in kg/m^3 with `mass_densities=True`.
        """
        if kwargs:
            raise TypeError(f"Unexpected MSISE-90 options: {', '.join(kwargs)}")
        dates = np.atleast_1d(np.asarray(time, dtype="datetime64[us]"))
        longitudes, latitudes, altitudes = (
            np.atleast_1d(np.asarray(axis, dtype=float)) for axis in (lon, lat, alt)
        )
        axes = (dates, longitudes, latitudes, altitudes)
        if any(axis.ndim != 1 for axis in axes):
            raise ValueError("MSISE-90 grid coordinates must be scalar or one-dimensional.")
        if np.any(np.isnat(dates)):
            raise ValueError("MSISE-90 time must not be NaT.")

        if f107 is None or f107s is None or aps is None:
            from pymsis.utils import get_f107_ap

            daily_flux, mean_flux, ap_history = get_f107_ap(dates)
            f107 = daily_flux if f107 is None else f107
            f107s = mean_flux if f107s is None else f107s
            aps = ap_history if aps is None else aps
        previous_flux = np.broadcast_to(np.asarray(f107, float), dates.shape)
        average_flux = np.broadcast_to(np.asarray(f107s, float), dates.shape)
        ap = np.asarray(aps, dtype=float)
        if self.geomagnetic_activity == -1 and ap.shape[-1:] != (7,):
            raise ValueError("MSISE-90 geomagnetic_activity=-1 requires the seven-element Ap history.")
        ap = np.broadcast_to(ap, (len(dates), 7))
        if self.geomagnetic_activity == 1:
            # Legacy GTD6 still reads all seven slots while testing for changed input.
            ap = np.broadcast_to(ap[:, :1], ap.shape)
        local_hours = None
        if local_solar_time is not None:
            local_hours = np.broadcast_to(np.asarray(local_solar_time, float), dates.shape)
        for values in (*axes[1:], previous_flux, average_flux, ap, local_hours):
            if values is not None and not np.all(np.isfinite(values)):
                raise ValueError("MSISE-90 coordinates and drivers must be finite.")

        day = dates.astype("datetime64[D]")
        day_of_year = (day - day.astype("datetime64[Y]")).astype(int) + 1
        seconds = (dates - day) / np.timedelta64(1, "s")
        shape = tuple(len(axis) for axis in axes)
        data = np.empty((*shape, len(self._variables)), dtype=np.float64)
        densities, temperatures = (c_float * 8)(), (c_float * 2)()
        switches = (c_float * 25)(*([1] * 8 + [self.geomagnetic_activity] + [1] * 16))
        with _fortran_lock:
            self._select(switches)
            for i, j, k, m in np.ndindex(shape):
                local_hour = (
                    (seconds[i] / 3600 + longitudes[j] / 15) % 24
                    if local_hours is None
                    else local_hours[i]
                )
                inputs = (
                    seconds[i], altitudes[m] / 1000, latitudes[k], longitudes[j],
                    local_hour, average_flux[i], previous_flux[i],
                )
                self._gtd6(
                    byref(c_int(day_of_year[i])),
                    *(byref(c_float(float(value))) for value in inputs),
                    (c_float * 7)(*ap[i]),
                    byref(c_int(48)),
                    densities,
                    temperatures,
                )
                data[i, j, k, m, :8] = densities
                data[i, j, k, m, 8:] = temperatures

        dims = ("time", "lon", "lat", "alt")
        variables = {name: xr.Variable(dims, data[..., index]) for index, name in enumerate(self._variables)}
        if mass_densities:
            for name, species in self.species.items():
                variables[name] = variables[name] * (species.A * atomic_mass)
        if as_dataset:
            return xr.Dataset(variables, coords=dict(zip(dims, axes)), attrs={"mass_densities": mass_densities})
        return variables
