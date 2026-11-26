import numpy as np
import pytest
import xarray as xr
from scipy import constants
from scipy.integrate import cumulative_trapezoid
from spacecoords import frames

from metablate import material
from metablate.atmosphere import Atmosphere
from metablate.models.kero_szasz_2008 import KeroSzasz2008, KeroSzaszInitialState, KeroSzaszOptions
from metablate.physics.sputtering import sputtering_kero_szasz_2008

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

    actual = sputtering_kero_szasz_2008(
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
