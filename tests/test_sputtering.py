from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from scipy import constants
from scipy.integrate import cumulative_trapezoid
from spacecoords import frames

from metablate import material
from metablate.atmosphere import Atmosphere
from metablate.models.kero_szasz_2008 import KeroSzasz2008, KeroSzaszInitialState, KeroSzaszOptions
from metablate.models.thermal_and_sputtering_ablation import (
    ThermalAndSputtering,
    ThermalAndSputteringInitialState,
    ThermalAndSputteringOptions,
)
from metablate.physics.sputtering import (
    chondritic_yield_popova_2007,
    sputtering_popova_2007,
    sputtering_rogers_et_al_2005,
)

# Kero (2008), Tables 1--2 and Eqs. 20--28. For O on Fe at 60 km/s,
# E = 298.479773 eV, E_th = 19.213861 eV, and epsilon = 0.0101554545
# (using e^2 = 14.39964547 eV angstrom in Eq. 26). Eq. 28 gives this
# normal-incidence yield in Fe atoms per projectile.
O_ON_FE_YIELD = 0.547635317807


def test_oxygen_sputtering_matches_kero_flux_and_threshold():
    mass, speed, density = 1e-8, 60e3, 1e18
    atom_mass = 56 * constants.atomic_mass
    radius = (3 * mass / (4 * np.pi * 7800)) ** (1 / 3)
    area = np.pi * radius**2
    shape_factor = area / (mass / 7800) ** (2 / 3)
    rate = -2 * O_ON_FE_YIELD * area * speed * density * atom_mass
    below_threshold = np.sqrt(2 * 19.21 * constants.e / (15.9994 * constants.atomic_mass))

    actual = sputtering_rogers_et_al_2005(
        mass=np.array([[mass], [8 * mass]]),
        velocity=np.array([speed, speed, speed, below_threshold]),
        material_data=material.get("iron", as_dict=False),
        density={"O": xr.Variable("sample", [density, 100 * density, np.nan, density])},
        shape_factor=shape_factor,
    )
    expected = rate * np.array([[1, 100, 0, 0], [4, 400, 0, 0]])
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)


class _AtomicOxygenAtmosphere(Atmosphere):
    def __init__(self, number_density):
        super().__init__(["O"])
        self.number_density = number_density

    def density(self, time, lat, lon, alt, mass_densities=False, **kwargs):
        mass_density = self.number_density * self.mean_mass
        oxygen = mass_density if mass_densities else self.number_density
        return {"Total": xr.Variable((), mass_density), "O": xr.Variable((), oxygen)}


@pytest.mark.parametrize("sputtering", [False, True])
def test_kero_mass_loss_rates_match_trajectory_budgets(sputtering):
    target = material.get("iron", as_dict=False)
    options = KeroSzaszOptions(
        atmosphere=_AtomicOxygenAtmosphere(2e19),
        atmosphere_kwargs={"mass_densities": True},
        material=target,
        sputtering=sputtering,
        effective_atmospheric_temperature=2150,
        emissivity=0,
        max_time=0.05,
        max_step_size=5e-4,
    )
    initial = KeroSzaszInitialState(
        epoch=np.datetime64("2005-03-21"),
        position_ecef=frames.geodetic_wgs84_to_ecef(0, 0, options.start_altitude, degrees=True),
        velocity_ecef=np.array([-60e3, 0, 0]),
        mass=1e-8,
        drag_coefficient=0,
        heat_transfer_coefficient=0,
    )
    result = KeroSzasz2008(options).run(initial)

    # With no collisional heating or radiation, the cooling budget gives
    # thermal mass loss through m c dT = L dm_thermal, even with sputtering.
    thermal_from_cooling = target.specific_heat / target.latent_heat_of_fusion_vapourization * (
        cumulative_trapezoid(result.mass, result.temperature, initial=0)
    )
    total_from_mass = result.mass - initial.mass
    thermal_reported = cumulative_trapezoid(result.thermal_massloss, result.t, initial=0)
    total_reported = cumulative_trapezoid(result.massloss, result.t, initial=0)
    np.testing.assert_allclose(thermal_reported, thermal_from_cooling, rtol=2e-4, atol=1e-18)
    np.testing.assert_allclose(total_reported, total_from_mass, rtol=2e-4, atol=1e-18)
    assert thermal_from_cooling[-1] < -1e-3 * initial.mass
    if sputtering:
        assert total_from_mass[-1] - thermal_from_cooling[-1] < -1e-3 * initial.mass
    else:
        np.testing.assert_array_equal(result.sputtering_massloss, np.zeros_like(result.t))


def test_kero_sputtering_only_freezes_temperature_with_dynamic_drag():
    options = KeroSzaszOptions(
        atmosphere=_AtomicOxygenAtmosphere(2e19), material=material.get("iron", as_dict=False),
        sputtering=True, thermal_ablation=False, effective_atmospheric_temperature=2150, max_time=0.05,
    )
    entry = KeroSzaszInitialState(
        epoch=np.datetime64("2005-03-21"),
        position_ecef=frames.geodetic_wgs84_to_ecef(0, 0, options.start_altitude, degrees=True),
        velocity_ecef=np.array([-60e3, 0, 0]), mass=1e-8,
    )
    result = KeroSzasz2008(options).run(entry)
    np.testing.assert_array_equal(result.temperature, np.full_like(result.t, 2150))
    np.testing.assert_array_equal(result.thermal_massloss, np.zeros_like(result.t))
    np.testing.assert_array_equal(result.massloss, result.sputtering_massloss)
    assert result.velocity[-1] < result.velocity[0]
    assert result.mass[-1] < entry.mass


def test_popova_chondritic_yield_matches_published_leonid_estimate(plot: bool) -> None:
    # Popova et al. (2007), Sect. 3 reports about two atoms per impact near 70 km/s.
    speed, published = 70e3, 2.0
    computed = chondritic_yield_popova_2007(speed)
    if plot:
        import matplotlib.pyplot as plt

        speeds = np.linspace(11e3, 72e3, 301)
        fig, ax = plt.subplots(layout="constrained")
        ax.plot(speeds / 1e3, chondritic_yield_popova_2007(speeds), label="Figure 2a interpolant")
        ax.plot(speed / 1e3, computed, "x", color="C0", label="Tested value")
        ax.plot(speed / 1e3, published, "o", markerfacecolor="none", color="black", label="Sect. 3 estimate")
        ax.set(title="Popova chondritic yield at 150 km", xlabel="Relative speed [km/s]",
               ylabel="Yield [atoms per incident particle]")
        ax.legend()
        output = Path(__file__).resolve().parents[1] / "build/test-plots"
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "popova-chondritic-yield.png", dpi=180)
        plt.close(fig)

    assert computed == pytest.approx(published, rel=0.05)


@pytest.mark.parametrize("speed", [10e3, 73e3])
def test_popova_chondritic_yield_rejects_extrapolation(speed: float) -> None:
    with pytest.raises(ValueError, match="11 to 72 km/s"):
        chondritic_yield_popova_2007(speed)


def test_popova_chondritic_flux_matches_fluence_for_a_shrinking_sphere(plot: bool) -> None:
    target = replace(material.get("asteroidal", as_dict=False), mean_atomic_mass=24 * constants.atomic_mass)
    number_density = 1e17
    options = ThermalAndSputteringOptions(
        atmosphere=_AtomicOxygenAtmosphere(number_density), material=target,
        sputtering=partial(sputtering_popova_2007, 2), max_time=0.25,
    )
    entry = ThermalAndSputteringInitialState(
        epoch=np.datetime64("2005-09-22"), latitude=0, longitude=0, height=150e3, velocity=70e3,
        mass=1e-9, zenith_angle=0, drag_coefficient=0, heat_transfer_coefficient=0,
    )
    result = ThermalAndSputtering(options).run(entry)

    # For fixed speed and uniform O, the collision fluence removes a fixed
    # thickness from the sphere per unit time (projected area / surface = 1/4).
    # Popova Sect. 3 gives about two chondritic atoms per impact near 70 km/s.
    initial_radius = (3 * entry.mass / (4 * np.pi * target.bulk_density))**(1 / 3)
    recession = 2 * (24 * constants.atomic_mass) * number_density * entry.velocity / (4 * target.bulk_density)
    expected_mass = entry.mass * (1 - recession * result.t / initial_radius)**3
    model_loss = entry.mass - result.mass
    analytic_loss = entry.mass - expected_mass
    rtol, atol = 1e-4, 1e-18
    if plot:
        import matplotlib.pyplot as plt

        fig, (mass_ax, residual_ax) = plt.subplots(2, 1, sharex=True, figsize=(7, 5), layout="constrained")
        mass_ax.plot(result.t, analytic_loss * 1e15, color="black", label="Analytic")
        mass_ax.plot(result.t, model_loss * 1e15, ".", label="Model")
        mass_ax.set(ylabel="Mass lost [pg]")
        mass_ax.legend()

        tolerance = (atol + rtol * np.abs(analytic_loss)) * 1e18
        residual_ax.fill_between(result.t, -tolerance, tolerance, alpha=0.15, label="Test tolerance")
        residual_ax.plot(result.t, (model_loss - analytic_loss) * 1e18, ".-", label="Model minus analytic")
        residual_ax.set(xlabel="Time [s]", ylabel="Mass-loss residual [fg]")
        residual_ax.legend()
        fig.suptitle("Popova chondritic sputtering in uniform atomic oxygen")
        output = Path(__file__).resolve().parents[1] / "build/test-plots"
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "popova-shrinking-sphere.png", dpi=180)
        plt.close(fig)

    np.testing.assert_allclose(model_loss, analytic_loss, rtol=rtol, atol=atol)
