from functools import partial
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.constants import Stefan_Boltzmann, atomic_mass, elementary_charge
from scipy.integrate import cumulative_trapezoid

from metablate.atmosphere import Atmosphere
from metablate.material import get
from metablate.models.thermal_and_sputtering_ablation import (
    ThermalAndSputtering,
    ThermalAndSputteringInitialState,
    ThermalAndSputteringOptions,
)
from metablate.physics.sputtering import (
    _spherical_yield_factor,
    angular_yield_ratio_guttormsen_2020,
    normal_yield_guttormsen_2020,
    sputtering_guttormsen_2020,
)
from metablate.types import ArrayLike, AtmosphereData, Kwargs, Target


def test_spherical_yield_factor_matches_guttormsen_section_3_2(plot: bool) -> None:
    # Guttormsen et al. (2020), Sect. 3.2 gives these spherical averages at 59.8 km/s.
    cases: tuple[tuple[Target, str, float], ...] = (
        (Target.IRON, "Ar", 1.137), (Target.IRON, "O2", 1.124), (Target.IRON, "N2", 1.088),
        (Target.QUARTZ, "Ar", 3.466), (Target.QUARTZ, "O2", 1.840), (Target.QUARTZ, "N2", 2.018),
    )
    actual = [_spherical_yield_factor(target, projectile) for target, projectile, _ in cases]
    if plot:
        import matplotlib.pyplot as plt

        angles = np.linspace(0, np.pi / 2, 1001)
        fig, axes = plt.subplots(2, 3, sharex=True, figsize=(10, 5), layout="constrained")
        for ax, (target, projectile, expected), model in zip(axes.flat, cases, actual):
            ratio = angular_yield_ratio_guttormsen_2020(angles, target, projectile)
            cumulative = cumulative_trapezoid(ratio * np.sin(2 * angles), angles, initial=0)
            ax.plot(np.rad2deg(angles), cumulative, label="Model integral")
            ax.plot(90, model, "x", color="C0", label="Tested endpoint")
            ax.plot(90, expected, "o", markerfacecolor="none", color="black", label="Published average")
            ax.set(title=f"{projectile} on {target}", xlim=(0, 94), ylim=(0, None))
        axes[0, 0].legend()
        fig.supxlabel("Upper incidence angle of integration [degrees]")
        fig.supylabel("Accumulated spherical yield factor")
        fig.suptitle("Guttormsen et al., Section 3.2 (59.8 km/s)")
        output = Path(__file__).resolve().parents[1] / "build/test-plots"
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "guttormsen-spherical-yield-factors.png", dpi=180)
        plt.close(fig)

    for (target, projectile, expected), model in zip(cases, actual):
        np.testing.assert_allclose(model, expected, rtol=0, atol=0.005, err_msg=f"{projectile} on {target}")


def test_molecular_sputtering_threshold_uses_molecule_mass() -> None:
    # Tielens Eq. 4.9 for a 32 u O2 projectile on a 20 u SiO2 target atom.
    material = get("asteroidal", as_dict=False)
    threshold = 8 * 6.4 * (32 / 20)**(1 / 3) * elementary_charge
    speed = np.sqrt(2 * threshold / (32 * atomic_mass))
    assert normal_yield_guttormsen_2020(0.999 * speed, "O2", material) == 0
    assert normal_yield_guttormsen_2020(1.001 * speed, "O2", material) > 0


class ArgonColumn(Atmosphere):
    def __init__(self, number_density: float) -> None:
        super().__init__(supported_species=["Ar"])
        self.number_density = number_density

    def density(
        self, time: ArrayLike, lat: ArrayLike, lon: ArrayLike, alt: ArrayLike, **kwargs: Kwargs,
    ) -> AtmosphereData:
        assert kwargs["mass_densities"] is False
        return {
            "Total": xr.Variable((), 39.948 * atomic_mass * self.number_density),
            "Ar": xr.Variable((), self.number_density),
        }


def test_thermal_sputtering_trajectory_matches_uniform_argon_solution(plot: bool) -> None:
    number_density = 1e18
    target = get("iron", as_dict=False)
    options = ThermalAndSputteringOptions(
        material=target, sputtering=partial(sputtering_guttormsen_2020, Target.IRON),
        atmosphere=ArgonColumn(number_density), max_time=0.5,
    )
    entry = ThermalAndSputteringInitialState(
        epoch=np.datetime64("2020-01-01"), latitude=0, longitude=0, height=150e3,
        velocity=65e3, mass=1e-9, zenith_angle=np.pi / 4, drag_coefficient=0,
        heat_transfer_coefficient=0,
    )
    result = ThermalAndSputtering(options).run(entry)

    # Constant flux over a shrinking sphere gives d(m^(1/3))/dt = constant.
    # Use the rate law's constant normal yield and the angle factor stated in Sect. 3.2.
    atom_mass = 56 * atomic_mass
    area_per_mass_power = np.pi * (3 / (4 * np.pi * 7800))**(2 / 3)
    coefficient = area_per_mass_power * entry.velocity * number_density * normal_yield_guttormsen_2020(
        entry.velocity, "Ar", target,
    ) * 1.137 * atom_mass
    expected_mass = (entry.mass**(1 / 3) - coefficient * result.t / 3)**3
    expected_rate = -coefficient * expected_mass**(2 / 3)
    expected_height = entry.height - entry.velocity * np.cos(entry.zenith_angle) * result.t
    if plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, sharex=True, figsize=(9, 6), layout="constrained")
        series = (
            ("Mass lost [ng]", (entry.mass - result.mass) * 1e12, (entry.mass - expected_mass) * 1e12),
            ("Sputtering mass-loss rate [ng/s]", -result.sputtering_massloss * 1e12, -expected_rate * 1e12),
            ("Altitude [km]", result.height / 1e3, expected_height / 1e3),
            ("Thermal mass-loss rate [kg/s]", -result.thermal_massloss, np.zeros_like(result.t)),
        )
        for ax, (label, model, analytic) in zip(axes.flat, series):
            ax.plot(result.t, analytic, color="black", label="Analytic")
            ax.plot(result.t, model, ".", label="Model")
            ax.set(ylabel=label)
        axes[0, 0].legend()
        fig.supxlabel("Time [s]")
        fig.suptitle("Guttormsen sputtering of iron in uniform Ar")
        output = Path(__file__).resolve().parents[1] / "build/test-plots"
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "guttormsen-uniform-argon-trajectory.png", dpi=180)
        plt.close(fig)

    np.testing.assert_allclose(result.mass - entry.mass, expected_mass - entry.mass, rtol=0.005, atol=1e-18)
    np.testing.assert_allclose(result.sputtering_massloss, expected_rate, rtol=0.005)
    np.testing.assert_allclose(result.height, expected_height)
    assert np.all(np.abs(result.thermal_massloss) < 1e-45)


def test_thermal_balance_without_sputtering_matches_radiative_cooling() -> None:
    target = get("iron", as_dict=False)
    options = ThermalAndSputteringOptions(
        material=target, sputtering=None, atmosphere=ArgonColumn(0),
        effective_atmospheric_temperature=0, max_time=1,
    )
    entry = ThermalAndSputteringInitialState(
        epoch=np.datetime64("2020-01-01"), latitude=0, longitude=0, height=150e3,
        velocity=40e3, mass=1e-9, zenith_angle=np.pi / 4, temperature=600,
    )
    result = ThermalAndSputtering(options).run(entry)
    surface = 4 * np.pi * (3 * entry.mass / (4 * np.pi * target.bulk_density))**(2 / 3)
    cooling = options.emissivity * Stefan_Boltzmann * surface / (target.specific_heat * entry.mass)
    expected = (entry.temperature**-3 + 3 * cooling * result.t)**(-1 / 3)
    np.testing.assert_allclose(result.temperature, expected, rtol=1e-6)
    np.testing.assert_allclose(result.mass, entry.mass, rtol=1e-10)


def test_evaporative_cooling_matches_analytic_temperature_mass_relation() -> None:
    target = get("iron", as_dict=False)
    options = ThermalAndSputteringOptions(
        material=target, sputtering=None, atmosphere=ArgonColumn(0), emissivity=0, max_time=0.25,
    )
    entry = ThermalAndSputteringInitialState(
        epoch=np.datetime64("2020-01-01"), latitude=0, longitude=0, height=150e3,
        velocity=40e3, mass=1e-9, zenith_angle=np.pi / 4, temperature=2600,
    )
    result = ThermalAndSputtering(options).run(entry)

    # With evaporation as the only energy sink, m c dT = L dm. Integration
    # gives the temperature drop from the mass ratio alone, independent of
    # the evaporation rate law or how quickly the mass loss occurs.
    assert result.mass[-1] < 0.95 * entry.mass
    latent_temperature = target.latent_heat_of_fusion_vapourization / target.specific_heat
    expected = entry.temperature + latent_temperature * np.log(result.mass / entry.mass)
    np.testing.assert_allclose(result.temperature, expected, rtol=0, atol=0.01)


def test_collisional_heating_matches_fraction_of_drag_work() -> None:
    target = get("iron", as_dict=False)
    options = ThermalAndSputteringOptions(
        material=target, sputtering=None, atmosphere=ArgonColumn(1e17), emissivity=0, max_time=1,
    )
    entry = ThermalAndSputteringInitialState(
        epoch=np.datetime64("2020-01-01"), latitude=0, longitude=0, height=150e3,
        velocity=40e3, mass=1e-9, zenith_angle=np.pi / 4,
        drag_coefficient=1, heat_transfer_coefficient=0.5,
    )
    result = ThermalAndSputtering(options).run(entry)

    # For a body of constant mass without cooling, heat gain is Lambda/(2 Gamma)
    # times the kinetic energy lost to drag, regardless of the density profile.
    assert result.velocity[-1] < entry.velocity - 10
    np.testing.assert_allclose(result.mass, entry.mass, rtol=1e-10, atol=0)
    specific_heat_gain = (entry.velocity**2 - result.velocity**2) / 8  # J/kg for Lambda=0.5 and Gamma=1
    expected = entry.temperature + specific_heat_gain / target.specific_heat
    np.testing.assert_allclose(result.temperature, expected, rtol=0, atol=0.01)
