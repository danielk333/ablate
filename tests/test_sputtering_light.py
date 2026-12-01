import numpy as np
import pytest
from scipy.constants import atomic_mass

from metablate.physics.sputtering_light import emission_line_power, sputtering_photon_rate


def test_oxygen_triplet_emission_from_known_atom_flux() -> None:
    atom_mass = 24 * atomic_mass
    # At 4e18 atoms/s, one photon per four atoms gives 1e18 photons/s.
    # A 777 nm photon carries about 1.596 eV.
    massloss = np.array([0, -4e18 * atom_mass, -4e18 * atom_mass])
    efficiency = np.array([0.25, 0.25, 0])
    photons = sputtering_photon_rate(massloss, atom_mass, efficiency)
    power = emission_line_power(massloss, atom_mass, efficiency, wavelength_nm=777.0)
    np.testing.assert_allclose(photons, [0, 1e18, 0])
    np.testing.assert_allclose(power, [0, 0.2557, 0], rtol=2e-4, atol=0)


def test_emission_line_power_rejects_zero_wavelength() -> None:
    with pytest.raises(ValueError, match="Wavelength"):
        emission_line_power(-1e-6, 24 * atomic_mass, 0.25, wavelength_nm=0.0)
