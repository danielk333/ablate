"""Build NASA MSISE-90 and compare it with PyMSIS.

MSISE-90 is used by many earlier publication so we have 
implemented a easy way to download and compile it in order
to reproduce earlier model runs.

Install GNU Fortran (`gfortran`) and install `metablate`. 
Then run from the repository root.

```sh
python docs/examples/compare_msise90.py --install-dir ./build/msise90 --output msis_comparison.png
```

`--install-dir` holds the NASA CCMC Fortran source, reference driver and
reference output, and the compiled `msise90.so`. The download helpers reuse
files that match the archive checksums. Use `--compiler` if GNU Fortran is
available under a different name or path. Omit `--output` to display the plot.
GNU Fortran can emit warnings while compiling the archived source. The
reference check runs after a successful build.

The script checks the first NASA driver case and then compares the models
at the same UTC, latitude, longitude and altitudes. Explicit solar flux and
daily Ap inputs make the comparison independent of local space-weather
data caches. `AtmPymsis` selects NRLMSISE-00 with `version=0` and NRLMSIS 2.1
with `version=2.1`.[^1][^2]

Load the compiled library again with `AtmMSISE90("build/msise90/msise90.so")`.

[^1]: NASA CCMC ModelWeb archive, MSIS/MSIS90, revision `21b2dfad`.
    https://git.smce.nasa.gov/ccmc-share/modelwebarchive/-/tree/21b2dfadc8a9c126d55f0e77d28aeb8f85b36b81/MSIS/MSIS90
[^2]: PyMSIS `calculate` documentation.
    https://swxtrec.github.io/pymsis/reference/generated/pymsis.calculate.html
"""

from __future__ import annotations

import argparse
from pathlib import Path
from shutil import which

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from metablate.atmosphere import (
    AtmMSISE90,
    AtmPymsis,
    compile_msise90,
    download_msise90_reference,
    download_msise90_source,
)


def check_reference(model: AtmMSISE90, reference: Path) -> None:
    """Check local temperature and mass density against the first NASA GTD6 case."""
    # The NASA driver explicitly sets local solar time to 16 h for this case.
    sample = model.density(
        np.datetime64("2005-06-21T08:03:20"), 60, -70, 400e3,
        f107=150, f107s=150, aps=4, local_solar_time=16,
    )
    lines = reference.read_text().splitlines()
    density = float(lines[2].split()[5]) * 1e3  # g/cm^3 to kg/m^3
    temperature = float(lines[3].split()[1])  # local temperature in K
    actual = [sample["Total"].values.item(), sample["Temperature"].values.item()]
    np.testing.assert_allclose(actual, [density, temperature], rtol=0.005, atol=0)
    print(f"NASA reference case passed: {actual[0]:.3e} kg/m^3, {actual[1]:.1f} K at 400 km")


def plot_comparison(model: AtmMSISE90) -> Figure:
    """Compare mass density, composition and temperature for one atmosphere column."""
    altitude_km = np.linspace(60, 200, 281)
    time, latitude, longitude = np.datetime64("2005-09-22T03:00"), 68.9, 21.9
    profile = (time, latitude, longitude, altitude_km * 1e3)
    f107, mean_f107, daily_ap = 86, 96, 6
    msise90 = model.density(*profile, f107=f107, f107s=mean_f107, aps=daily_ap)
    pymsis = AtmPymsis()
    weather = (f107, mean_f107, np.full((1, 7), daily_ap))
    msise00 = pymsis.density(*profile, *weather, version=0, geomagnetic_activity=1)
    msis21 = pymsis.density(*profile, *weather, version=2.1, geomagnetic_activity=1)

    fig, axes = plt.subplots(2, 3, layout="constrained", figsize=(11, 7), sharey=True)
    mass_ax, difference_ax, temperature_ax = axes[0]
    baseline_density = msise90["Total"].values.ravel()
    for label, data, style in (
        ("MSISE-90", msise90, "-"),
        ("PyMSIS NRLMSISE-00", msise00, "--"),
        ("PyMSIS NRLMSIS 2.1", msis21, "-."),
    ):
        density = data["Total"].values.ravel()
        mass_ax.semilogx(density, altitude_km, style, label=label)
        difference_ax.plot(100 * (density / baseline_density - 1), altitude_km, style)
        temperature_ax.plot(data["Temperature"].values.ravel(), altitude_km, style)
        for ax, species in zip(axes[1], ("O", "N2", "O2")):
            number_density = data[species].values.ravel()
            ax.semilogx(np.where(number_density > 0, number_density, np.nan), altitude_km, style)

    mass_ax.set(xlabel="Total mass density [kg/m³]", ylabel="Altitude [km]")
    mass_ax.legend()
    difference_ax.set(xlabel="Mass density difference vs MSISE-90 [%]")
    temperature_ax.set(xlabel="Neutral temperature [K]")
    axes[1, 0].set(ylabel="Altitude [km]")
    for ax, label in zip(axes[1], ("O", "N₂", "O₂")):
        ax.set(xlabel=f"{label} number density [m⁻³]")
    return fig


def main(install_dir: Path, output: Path | None = None, compiler: str = "gfortran") -> None:
    source = download_msise90_source(install_dir)
    _, reference = download_msise90_reference(install_dir)
    library = compile_msise90(source, compiler=compiler)
    print(f"Compiled MSISE-90 library: {library}")
    model = AtmMSISE90(library)
    check_reference(model, reference)
    fig = plot_comparison(model)
    if output is None:
        plt.show()
    else:
        fig.savefig(output, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build NASA MSISE-90 and compare it with PyMSIS.")
    parser.add_argument("--install-dir", type=Path, required=True, help="Directory for NASA files and msise90.so")
    parser.add_argument("--compiler", default="gfortran", help="GNU Fortran executable (default: gfortran)")
    parser.add_argument("--output", type=Path, help="Path to save the comparison figure")
    args = parser.parse_args()
    if which(args.compiler) is None:
        parser.error(f"GNU Fortran executable {args.compiler!r} was not found. Install gfortran or set --compiler.")
    main(args.install_dir, args.output, args.compiler)
