"""
# Sputtering physics
"""

import numpy as np
from scipy import constants

from ..types import AtmosphereData, Material, Numeric


def sputtering_kero_szasz_2008(
    mass: Numeric,
    velocity: Numeric,
    material_data: Material,
    density: AtmosphereData,
    shape_factor: float = 1.21,
) -> Numeric:
    """Calculate the sputtering mass derivative from Kero (2008), Eqs. 20--30.[^1]

    Parameters
    ----------
    mass : float/numpy.ndarray
        Meteoroid mass [kg].
    velocity : float/numpy.ndarray
        Meteoroid speed [m/s].
    material_data : Material
        Target properties, including surface binding energy [eV] and bulk density [kg/m^3].
    density : AtmosphereData
        Atmospheric species number densities [m^-3] sampled at the meteoroid states.
        Missing species and NaN densities contribute zero at the affected samples.
    shape_factor : float
        Projected area divided by volume^(2/3). The default is for a sphere.

    Returns
    -------
    float or numpy.ndarray
        Signed mass derivative [kg/s], negative for erosion.

    [^1]: Kero J (2008) High-resolution meteor exploration with tristatic radar methods.
        IRF Scientific Report 293, Sect. 3.4.2.
        https://www.diva-portal.org/smash/get/diva2:141525/FULLTEXT01.pdf
    [^2]: Rogers LA, Hill KA, Hawkes RL (2005) Mass loss due to sputtering and thermal
        processes in meteoroid ablation. Planet Space Sci 53:1341-1354.
        https://doi.org/10.1016/j.pss.2005.07.002
    """
    velocity, m = np.broadcast_arrays(np.asarray(velocity, float), np.asarray(mass, float))

    # Universal constants
    u = constants.u
    elem = constants.value("elementary charge")
    a0 = constants.value("Bohr radius")

    # Kero Table 2 uses constituent-atom masses/charges with molecular number densities.
    # TODO: Validate the neutral N2 and O2 yields against laboratory data.
    species = ("O", "N2", "O2", "He", "Ar", "H", "N")
    m1 = np.array([15.9994, 14.007, 15.999, 4.0026, 39.948, 1.0079, 14.007]) * u
    z1 = np.array([8, 7, 8, 2, 18, 1, 7])
    use_species = np.full(m1.shape, False, dtype=bool)

    # A leading projectile axis is summed out of the yield, never included in
    # the body's geometrical area. Keep body mass on the original sample axes.
    shape = (len(m1),) + velocity.shape
    m1 = np.broadcast_to(m1.reshape((-1,) + (1,) * velocity.ndim), shape)
    z1 = np.broadcast_to(z1.reshape((-1,) + (1,) * velocity.ndim), shape)
    v = np.broadcast_to(velocity, shape)

    _density = np.empty(m1.shape, dtype=np.float64)
    for ind, key in enumerate(species):
        if key in density:
            number_density = density[key].values
            if number_density.ndim > velocity.ndim:
                number_density = number_density.squeeze()
                if number_density.shape == velocity.squeeze().shape:
                    number_density = number_density.reshape(velocity.shape)
            _density[ind, ...] = np.where(np.isnan(number_density), 0.0, number_density)
            use_species[ind] = True

    m1 = m1[use_species, ...]
    z1 = z1[use_species, ...]
    _density = _density[use_species, ...]

    v = v[use_species, ...]

    m2 = material_data.mean_atomic_mass
    u0 = material_data.surface_binding_energy
    k = material_data.penetration_correction_parameter_K
    z2 = material_data.average_atomic_number
    rho_m = material_data.bulk_density

    beta = 4 * m1 * m2 / (m1 + m2) ** 2

    m1_m2 = m1 / m2
    E_th = 8 * u0 * m1_m2 ** (1.0 / 3.0)

    # Kero Eq. 20 gives both branches in eV.
    less03 = m1_m2 <= 0.3
    E_th[less03] = u0 / (beta[less03] * (1 - beta[less03]))

    alpha = 0.3 * (m2 / m1) ** (2.0 / 3.0)

    less05 = (m2 / m1) < 0.5
    alpha[less05] = 0.2

    Rp_R = (k * m2 / m1 + 1.0) ** (-1.0)
    # Use the Bohr radius as in Rogers Eq. 9 [^2]. Kero Eq. 24 mislabels this constant.
    a = 0.885 * a0 / np.sqrt(z1 ** (2.0 / 3.0) + z2 ** (2.0 / 3.0))

    energy_joule = m1 * v**2 / 2
    E = energy_joule / elem  # [eV], for comparison with the threshold
    yes = E > E_th

    Y = np.zeros(yes.shape, dtype=np.float64)
    # Rogers (2005), Eq. 8: use the SI Coulomb energy times length [J m].
    coulomb_energy_length = elem**2 / (4 * np.pi * constants.epsilon_0)
    reduced_energy = (
        m2 / (m1[yes] + m2) * a[yes] * energy_joule[yes] / (z1[yes] * z2 * coulomb_energy_length)
    )

    # Kero (2008), Eq. 25, gives the dimensionless reduced stopping function.
    sqrt_energy = np.sqrt(reduced_energy)
    sn_1 = 3.441 * sqrt_energy * np.log(reduced_energy + 2.718)
    sn_2 = 1.0 + 6.35 * sqrt_energy + reduced_energy * (-1.708 + 6.882 * sqrt_energy)
    sn = sn_1 / sn_2  # dimensionless reduced stopping function

    # Valid for E > E_th:
    Y[yes] = (
        3.56
        / u0
        * m1[yes]
        / (m1[yes] + m2)
        * z1[yes]
        * z2
        / np.sqrt(z1[yes] ** (2.0 / 3.0) + z2 ** (2.0 / 3.0))
    )
    Y[yes] *= (
        alpha[yes]
        * Rp_R[yes]
        * sn
        * (1.0 - (E_th[yes] / E[yes]) ** (2.0 / 3.0))
        * (1.0 - E_th[yes] / E[yes]) ** 2.0
    )
    # Kero (2008), Eqs. 29--30: area [m^2] x speed [m/s] x number
    # density [m^-3] x yield [atoms/projectile] x target atom mass [kg].
    cross_section = shape_factor * (m / rho_m) ** (2.0 / 3.0)
    return -2.0 * m2 * cross_section * velocity * np.sum(_density * Y, axis=0)
