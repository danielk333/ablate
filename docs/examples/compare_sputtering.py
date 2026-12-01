"""Compare sputtering by meteoroid material and speed.

Compare the Rogers rate used by Kero, the Guttormsen angular model and the
chondritic mean yield from Popova Fig. 2a at 150 km. All curves use the
same incident O + N2 + O2 flux for normalization. Guttormsen's rate itself
covers Ar, N2 and O2. Its angular fits are calibrated at 59.8 km/s and
used here as speed-independent angular factors.

### Trajectory comparison assumptions and limitations

- All three runs use the same entry conditions, NRLMSISE-00 atmosphere,
  and thermal ablation model in `ThermalAndSputtering`.
- Rogers and Guttormsen use the asteroidal preset's SiO2 sputtering
  parameters. Guttormsen uses its quartz angular fit.
- Popova uses a chondritic yield curve calculated with a 4 eV surface binding
  energy. The run uses 24 u per ejected atom and the asteroidal preset's bulk
  density and thermal properties.
- The Popova run uses the local speed and O, N2, and O2 number densities.
  At a given speed, the yield per impact comes from the 150 km mixture
  throughout the trajectory and the yield curve covers 11-72 km/s.

```sh
python docs/examples/compare_sputtering.py --altitude 150 --output-dir ~/data/ablate/sputtering
```

Pass `--reference-plots` for computed Guttormsen yields, relative light
from Popova's first-collision model, and the Kero no-thermal-ablation plot.

References

- Rogers et al. (2005), https://doi.org/10.1016/j.pss.2005.07.002
- Guttormsen et al. (2020), https://doi.org/10.1029/2020JA028229
- Popova et al. (2007), https://doi.org/10.1016/j.asr.2006.05.008
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.figure import Figure
from scipy.constants import atomic_mass
from spacecoords import frames

from metablate.atmosphere import AtmPymsis
from metablate.material import get
from metablate.models.kero_szasz_2008 import KeroSzasz2008, KeroSzaszInitialState, KeroSzaszOptions
from metablate.models.thermal_and_sputtering_ablation import (
    ThermalAndSputtering,
    ThermalAndSputteringInitialState,
    ThermalAndSputteringOptions,
)
from metablate.physics.sputtering import (
    angular_yield_ratio_guttormsen_2020,
    chondritic_yield_popova_2007,
    normal_yield_guttormsen_2020,
    sputtering_guttormsen_2020,
    sputtering_popova_2007,
    sputtering_rogers_et_al_2005,
)
from metablate.physics.sputtering_light import emission_line_power
from metablate.types import Kwargs, Target

EPOCH = np.datetime64("2005-09-22T03:00")
LATITUDE, LONGITUDE = 68.9, 21.9
ATM_KWARGS: Kwargs = {"f107": 86, "f107s": 96, "aps": np.full((1, 7), 6), "version": 0}
PROJECTILES = ("O", "N2", "O2")
SPHERE = (9 * np.pi / 16)**(1 / 3)
SILICATE = get("asteroidal", as_dict=False)
CHONDRITIC_PROXY = replace(SILICATE, mean_atomic_mass=24 * atomic_mass, surface_binding_energy=4)


def plot_yield_comparison(altitude: float = 150) -> Figure:
    profile = AtmPymsis().density(EPOCH, LATITUDE, LONGITUDE, altitude * 1e3, **ATM_KWARGS)
    air = {species: xr.Variable((), profile[species].values.item()) for species in (*PROJECTILES, "He", "Ar", "H", "N")}
    reference_mixture = np.isclose(altitude, 150)
    mass = 1e-6
    speeds = np.linspace(11e3, 72e3, 241)
    number_density = sum(float(np.nan_to_num(air[species].values).item()) for species in PROJECTILES)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained", sharex=True)
    fig.suptitle(f"Spherical sputtering yields at {altitude:g} km (NRLMSISE-00)")
    targets = (Target.IRON, Target.QUARTZ, None, None)
    for ax, title, target, guttormsen_target in zip(
        axes.flat, ("Iron", "SiO₂", "Chondritic proxy", "Carbonaceous preset"),
        (get("iron", as_dict=False), SILICATE, CHONDRITIC_PROXY, get("cometary", as_dict=False)),
        targets,
    ):
        flux = SPHERE * (mass / target.bulk_density)**(2 / 3) * speeds * number_density
        denominator = target.mean_atomic_mass * flux
        ax.plot(speeds / 1e3, -sputtering_rogers_et_al_2005(mass, speeds, target, air, SPHERE) / denominator,
                label="Rogers (Kero)", color="C0")
        if guttormsen_target is not None:
            rate = sputtering_guttormsen_2020(guttormsen_target, mass, speeds, target, air, SPHERE)
            ax.plot(speeds / 1e3, -rate / denominator, label="Guttormsen", color="C1")
        if target is CHONDRITIC_PROXY and reference_mixture:
            ax.plot(speeds / 1e3, chondritic_yield_popova_2007(speeds), color="C2", label="Popova Fig. 2a")
        if title == "Carbonaceous preset" and reference_mixture:
            ax.scatter(70, 6, color="C2", marker="D", label="Popova cometary estimate")
        ax.set(title=title, ylim=(0, None))
        ax.legend(loc="upper left")
    fig.supxlabel("Relative speed [km/s]")
    fig.supylabel("Yield [atoms per incident O, N₂ or O₂]")
    return fig


def plot_trajectory_comparison() -> Figure:
    entry = ThermalAndSputteringInitialState(
        epoch=EPOCH, latitude=LATITUDE, longitude=LONGITUDE, height=170e3,
        velocity=70e3, mass=1e-6, zenith_angle=np.deg2rad(35),
    )
    options = ThermalAndSputteringOptions(
        material=SILICATE, sputtering=sputtering_rogers_et_al_2005,
        atmosphere_kwargs=ATM_KWARGS, minimum_altitude=80e3,
    )
    fig, axes = plt.subplots(2, 3, layout="constrained", figsize=(13, 7), sharex=True)
    mass_ax, velocity_ax, temperature_ax, total_ax, sputtering_ax, thermal_ax = axes.flat
    fig.suptitle("1 mg, 70 km/s, 35 degree entry (NRLMSISE-00)")
    for label, target, law, min_speed, style in (
        ("Rogers (Kero), SiO2", SILICATE, sputtering_rogers_et_al_2005, options.minimum_velocity, "-"),
        (
            "Guttormsen, quartz", SILICATE,
            partial(sputtering_guttormsen_2020, Target.QUARTZ), options.minimum_velocity, "--",
        ),
        (
            "Popova, chondritic proxy", CHONDRITIC_PROXY,
            partial(sputtering_popova_2007, chondritic_yield_popova_2007), 11e3, ":",
        ),
    ):
        config = replace(options, material=target, sputtering=law, minimum_velocity=min_speed)
        result = ThermalAndSputtering(config).run(entry)
        height = result.height / 1e3
        mass_ax.plot(height, result.mass / entry.mass, style, label=label)
        velocity_ax.plot(height, result.velocity / 1e3, style)
        temperature_ax.plot(height, result.temperature, style)
        total_ax.plot(height, -result.massloss * 1e9, style)
        sputtering_ax.plot(height, -result.sputtering_massloss * 1e9, style)
        thermal_ax.plot(height, -result.thermal_massloss * 1e9, style)
    mass_ax.set(ylabel="Remaining mass fraction", ylim=(0, 1.02), xlim=(170, 90))
    velocity_ax.set(ylabel="Speed [km/s]")
    temperature_ax.set(ylabel="Temperature [K]")
    total_ax.set(ylabel="Total mass-loss rate [µg/s]", ylim=(0, None))
    sputtering_ax.set(ylabel="Sputtering mass-loss rate [µg/s]", ylim=(0, None))
    thermal_ax.set(ylabel="Thermal mass-loss rate [µg/s]", ylim=(0, None))
    mass_ax.legend(loc="lower left")
    fig.supxlabel("Altitude [km]")
    return fig


def plot_popova_relative_light() -> Figure:
    """Compute relative light from Popova et al. (2007), Sect. 5.3."""
    altitudes = np.linspace(120, 160, 161)
    profile = AtmPymsis().density(EPOCH, LATITUDE, LONGITUDE, altitudes * 1e3, **ATM_KWARGS)
    air = {name: xr.Variable("alt", profile[name].values.ravel()) for name in PROJECTILES}
    speeds = np.full(altitudes.shape, 70e3)
    mass = (4 * np.pi / 3) * 0.05**3 * CHONDRITIC_PROXY.bulk_density
    massloss = sputtering_popova_2007(chondritic_yield_popova_2007, mass, speeds, CHONDRITIC_PROXY, air, SPHERE)
    relative_power = emission_line_power(
        massloss, CHONDRITIC_PROXY.mean_atomic_mass, photons_per_atom=1.0, wavelength_nm=777.0,
    )
    relative_magnitude = -2.5 * np.log10(relative_power / np.interp(150, altitudes, relative_power))
    fig, ax = plt.subplots(layout="constrained", figsize=(7, 5))
    ax.plot(altitudes, relative_magnitude)
    ax.set(title="Popova first-collision light at 70 km/s (NRLMSISE-00)", xlabel="Altitude [km]",
           ylabel="Magnitude change from 150 km", xlim=(160, 120))
    ax.invert_yaxis()
    return fig


def plot_guttormsen_reference() -> tuple[Figure, Figure]:
    speeds = np.linspace(12, 80, 300)
    angles = np.linspace(0, 89, 300)
    normal_fig, normal_axes = plt.subplots(2, 3, layout="constrained", figsize=(9, 5), sharex=True, sharey="row")
    angular_fig, angular_axes = plt.subplots(2, 3, layout="constrained", figsize=(9, 5), sharex=True, sharey="row")
    for row, target in enumerate((Target.IRON, Target.QUARTZ)):
        material = get("iron" if target is Target.IRON else "asteroidal", as_dict=False)
        for column, projectile in enumerate(("Ar", "O2", "N2")):
            title = f"{projectile} on {target}"
            ax = normal_axes[row, column]
            values = normal_yield_guttormsen_2020(speeds * 1e3, projectile, material)
            ax.plot(speeds, np.where(values > 0, values, np.nan), label="Tielens model")
            ax.set(title=title, yscale="log", ylim=(0.01, 10))
            ax = angular_axes[row, column]
            angular_ratio = angular_yield_ratio_guttormsen_2020(np.deg2rad(angles), target, projectile)
            ax.plot(angles, angular_ratio, label="Angular fit")
            ax.set(title=title, ylim=(0, None))
    normal_axes[0, 0].legend()
    angular_axes[0, 0].legend()
    normal_fig.supxlabel("Impact speed [km/s]")
    normal_fig.supylabel("Normal yield [atoms/projectile]")
    angular_fig.supxlabel("Angle from surface normal [degrees]")
    angular_fig.supylabel("Yield relative to normal incidence")
    return normal_fig, angular_fig


def plot_kero_drag() -> Figure:
    """Compare fixed-drag Kero trajectories with and without thermal ablation."""
    position = frames.geodetic_wgs84_to_ecef(LATITUDE, LONGITUDE, 97.18e3, degrees=True)
    direction = frames.azel_to_ecef(LATITUDE, LONGITUDE, az=0, el=55, degrees=True)
    entry = KeroSzaszInitialState(EPOCH, position, -60e3 * direction, 1e-6, heat_transfer_coefficient=0.6)
    options = KeroSzaszOptions(
        atmosphere_kwargs={**ATM_KWARGS, "as_dataset": False}, material=SILICATE, sputtering=True,
        thermal_ablation=False, start_altitude=500e3, max_time=16, max_step_size=0.02,
        method_kwargs={"rtol": 1e-8, "atol": [1e-5, 1e-16, 1e-5, 1e-5]},
    )

    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(10, 7), sharex=True)
    mass_ax, velocity_ax, sputtering_ax, total_ax = axes.flat
    fig.suptitle("Kero, 1 mg at 60 km/s (NRLMSISE-00)")
    for gamma, thermal_ablation, label, style in (
        (1.0, False, "Γ = 1, sputtering only", "-"),
        (0.4, False, "Γ = 0.4, sputtering only", "-"),
        (1.0, True, "Γ = 1, thermal + sputtering", "--"),
    ):
        model = KeroSzasz2008(replace(options, thermal_ablation=thermal_ablation))
        result = model.run(replace(entry, drag_coefficient=gamma))
        x, y, z = result.position_ecef
        altitude = frames.ecef_to_geodetic_wgs84(x, y, z, degrees=True)[2] / 1e3
        mass_ax.plot(altitude, result.mass / entry.mass, style, label=label)
        velocity_ax.plot(altitude, result.velocity / 1e3, style)
        sputtering_ax.plot(altitude, -result.sputtering_massloss * 1e9, style)
        total_ax.plot(altitude, -result.massloss * 1e9, style)
    mass_ax.set(ylabel="Remaining mass fraction", xlim=(160, 50))
    velocity_ax.set(ylabel="Speed [km/s]")
    sputtering_ax.set(ylabel="Sputtering mass-loss rate [µg/s]", ylim=(0, None))
    total_ax.set(ylabel="Total mass-loss rate [µg/s]", ylim=(0, None))
    mass_ax.legend()
    fig.supxlabel("Altitude [km]")
    return fig


def main(
    altitude: float = 150, output_dir: Path | None = None, reference_plots: bool = False,
) -> None:
    figures = {
        "sputtering-yields": plot_yield_comparison(altitude),
        "sputtering-trajectory": plot_trajectory_comparison(),
    }
    if reference_plots:
        figures["guttormsen-normal-yields"], figures["guttormsen-angular-yields"] = plot_guttormsen_reference()
        figures["popova-relative-light"] = plot_popova_relative_light()
        figures["kero-drag"] = plot_kero_drag()
    if output_dir is None:
        plt.show()
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            figure.savefig(output_dir / f"{name}.png", dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare meteoroid sputtering models.")
    parser.add_argument("--altitude", type=float, default=150, help="Altitude for the yield comparison [km]")
    parser.add_argument("--output-dir", type=Path, help="Directory for the comparison figures")
    parser.add_argument("--reference-plots", action="store_true", help="Include computed yields, light and drag plots")
    args = parser.parse_args(None if "__file__" in globals() else [])
    main(args.altitude, args.output_dir, args.reference_plots)
