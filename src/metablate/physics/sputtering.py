"""
# Sputtering physics
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import numpy as np
from scipy import constants
from scipy.integrate import quad

from ..atmosphere.atmosphere import SPECIES
from ..types import AtmosphereData, Material, Numeric, Target


def sputtering_mass_loss_rate(
    mass: Numeric,
    velocity: Numeric,
    material: Material,
    yield_weighted_number_density: Numeric,
    shape_factor: float = 1.21,
) -> Numeric:
    """Return the signed sputtering mass-loss rate [kg/s].

    Parameters
    ----------
    mass : Numeric
        Meteoroid mass [kg].
    velocity : Numeric
        Relative speed [m/s].
    material : Material
        Target bulk density and mean atom mass.
    yield_weighted_number_density : Numeric
        Angle-averaged yield multiplies by projectile number density, summed over species.
    shape_factor : float
        Projected area divided by volume^(2/3).
    """
    area = shape_factor * (mass / material.bulk_density)**(2 / 3)
    return -material.mean_atomic_mass * area * velocity * yield_weighted_number_density


def sputtering_rogers_et_al_2005(
    mass: Numeric,
    velocity: Numeric,
    material_data: Material,
    density: AtmosphereData,
    shape_factor: float = 1.21,
) -> Numeric:
    """Return the signed sputtering rate from Rogers et al. (2005) in kg/s.[^1]

    Rogers et al. apply the Tielens et al. normal-incidence yield to meteor
    impacts.[^2] This implementation follows Kero's Eqs. 20-30, including the
    factor of two for oblique impacts and the projectile convention in his
    Table 2. Supply atmospheric number densities in SI units.[^3]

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

    [^1]: Rogers LA, Hill KA, Hawkes RL (2005) Mass loss due to sputtering and thermal
        processes in meteoroid ablation. Planet Space Sci 53:1341-1354.
        https://doi.org/10.1016/j.pss.2005.07.002
    [^2]: Tielens AGGM, McKee CF, Seab CG, Hollenbach DJ (1994) The physics of
        grain-grain collisions and gas-grain sputtering in interstellar shocks.
        Astrophys J 431:321-340. https://doi.org/10.1086/174488
    [^3]: Kero J (2008) High-resolution meteor exploration with tristatic radar methods.
        IRF Scientific Report 293, Sect. 3.4.2.
        https://www.diva-portal.org/smash/get/diva2:141525/FULLTEXT01.pdf
    """
    velocity, m = np.broadcast_arrays(np.asarray(velocity, float), np.asarray(mass, float))

    # Universal constants
    u = constants.u
    elem = constants.value("elementary charge")
    a0 = constants.value("Bohr radius")

    # Table 2 uses constituent-atom masses/charges with molecular number densities.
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
    # Use the Bohr radius as in Rogers Eq. 9 [^1]. Kero Eq. 24 mislabels this constant.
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
    # Kero (2008), Eqs. 29--30: double the normal-incidence yield for a sphere.
    yield_weighted_density = 2.0 * np.sum(_density * Y, axis=0)
    return sputtering_mass_loss_rate(m, velocity, material_data, yield_weighted_density, shape_factor)


# Guttormsen et al. (2020), Fig. 4. Parameters (b, c, f) at 59.8 km/s.
_ANGLE_FITS = {
    Target.IRON: {
        "Ar": (2.6893, 0.5098, 3.9608),
        "O2": (3.4767, 0.4119, 4.9394),
        "N2": (2.5265, 0.4981, 3.635),
    },
    Target.QUARTZ: {
        "Ar": (3.8286, 0.6957, 8.0088),
        "O2": (2.4515, 0.6206, 4.742),
        "N2": (2.0599, 0.644, 4.3829),
    },
}


def normal_yield_guttormsen_2020(velocity: Numeric, projectile: str, material: Material) -> Numeric:
    """Return target atoms ejected per incident Ar, O2 or N2 at normal incidence.

    Speed is in m/s. The Tielens atomic-projectile formula is used as an
    effective model for molecules with total mass and nuclear charge. The
    Guttormsen et al. (2020) Eq. 1 comparison uses this formula [^1].
    Screening, the stopping function and the threshold follow the source
    equations of Tielens et al. (1994), Sect. 4 in [^2]

    [^1]: Guttormsen G, Fletcher AC, Oppenheim MM (2020) Atomic-scale simulations
        of meteor ablation. J Geophys Res Space Physics 125:e2020JA028229.
        https://doi.org/10.1029/2020JA028229
    [^2]: Tielens AGGM et al. (1994) The physics of grain-grain collisions and
        gas-grain sputtering in interstellar shocks. Astrophys J 431:321-340.
        https://doi.org/10.1086/174488
    """
    if projectile not in _ANGLE_FITS[Target.IRON]:
        raise ValueError(f"projectile {projectile!r} not supported by the model.")
    species = SPECIES[projectile]
    mass1, z1 = species.A * constants.u, species.Z
    mass2, z2 = material.mean_atomic_mass, material.average_atomic_number
    mass_ratio = mass1 / mass2
    binding = material.surface_binding_energy
    if mass_ratio < 0.3:
        transfer = 4 * mass_ratio / (1 + mass_ratio)**2
        threshold_ev = binding / (transfer * (1 - transfer))
    else:
        threshold_ev = 8 * binding * mass_ratio**(1 / 3)

    energy = 0.5 * mass1 * np.asarray(velocity)**2
    screening = np.sqrt(z1**(2 / 3) + z2**(2 / 3))
    screening_length = 0.885 * constants.value("Bohr radius") / screening
    coulomb_energy_length = constants.elementary_charge**2 / (4 * np.pi * constants.epsilon_0)
    reduced = screening_length * energy / ((1 + mass_ratio) * z1 * z2 * coulomb_energy_length)
    root = np.sqrt(reduced)
    # Tielens Eq. 4.4 gives 3.441 and places sqrt(reduced) only on the 6.882 term.
    stopping = 3.441 * root * np.log(reduced + 2.718) / (1 + 6.35 * root + reduced * (-1.708 + 6.882 * root))
    alpha = 0.2 if mass_ratio >= 2 else 0.3 * mass_ratio**(-2 / 3)
    range_correction = 1 / (1 + material.penetration_correction_parameter_K / mass_ratio)
    threshold = threshold_ev * constants.elementary_charge
    ratio = threshold / np.maximum(energy, threshold)
    return (
        3.56 / binding * mass_ratio / (1 + mass_ratio) * z1 * z2 / screening
        * stopping * alpha * range_correction * (1 - ratio**(2 / 3)) * (1 - ratio)**2
    )


def angular_yield_ratio_guttormsen_2020(angle: Numeric, target: Target, projectile: str) -> Numeric:
    """Return the sputtering yield relative to normal incidence.

    `angle` is measured from the surface normal in radians. Guttormsen et
    al. fitted the angular distribution to molecular-dynamics simulations
    at 59.8 km/s [^1]. The model assumes this normalized distribution
    applies at all speeds and uses the normal-incidence yield to account
    for speed dependence.

    Note
    ----
        The fit uses theta_star = pi/2, the zero projectile-binding limit of Eq. 6.

    [^1]: Guttormsen G, Fletcher AC, Oppenheim MM (2020) Atomic-scale simulations
        of meteor ablation. J Geophys Res Space Physics 125:e2020JA028229.
        Sect. 2.3, Eqs. 5-6 and Fig. 4. https://doi.org/10.1029/2020JA028229
    """
    b, c, f = _ANGLE_FITS[target][projectile]
    angle = np.asarray(angle)
    if np.any((angle < 0) | (angle > np.pi / 2)):
        raise ValueError("Incidence angle must be between 0 and pi/2 radians.")
    cosine = np.cos(angle**c)
    return np.exp(-f * np.log(cosine) + b * (1 - 1 / cosine))


@cache
def _spherical_yield_factor(target: Target, projectile: str) -> float:
    """Return the flux-weighted angular correction for a spherical target."""
    # A ring at incidence angle theta intercepts sin(2*theta) dtheta of the flux.
    average, _ = quad(
        lambda angle: float(angular_yield_ratio_guttormsen_2020(angle, target, projectile)) * np.sin(2 * angle),
        0,
        np.pi / 2,
    )
    return float(average)


def sputtering_guttormsen_2020(
    target: Target,
    mass: Numeric,
    velocity: Numeric,
    material: Material,
    density: AtmosphereData,
    shape_factor: float,
) -> Numeric:
    """Return the signed sputtering rate [kg/s] for a spherical iron or quartz target.

    Supply the material properties for the selected target and atmospheric
    number densities [m^-3]. The normal-incidence yield varies with speed.
    The spherical angular correction from the 59.8 km/s simulation is used
    at all speeds. Missing or NaN Ar, O2 and N2 densities contribute zero.
    """
    velocity, mass = np.broadcast_arrays(np.asarray(velocity), np.asarray(mass))
    yield_weighted_density = np.zeros_like(velocity, dtype=float)
    for projectile in _ANGLE_FITS[target]:
        if projectile in density:
            number_density = density[projectile].values

            # TODO: Cludge to make sure dimensions are correct - is there a better way?
            if number_density.ndim > velocity.ndim:
                number_density = number_density.squeeze()
                if number_density.shape == velocity.squeeze().shape:
                    number_density = number_density.reshape(velocity.shape)

            if np.any(np.isinf(number_density) | (number_density < 0)):
                raise ValueError(f"Invalid number density for {projectile}.")

            yield_weighted_density = yield_weighted_density + (
                np.where(np.isnan(number_density), 0.0, number_density)
                * normal_yield_guttormsen_2020(velocity, projectile, material)
                * _spherical_yield_factor(target, projectile)
            )
    # Guttormsen et al. (2020), Eq. 8. Projected area times particle flux.
    return sputtering_mass_loss_rate(mass, velocity, material, yield_weighted_density, shape_factor)


# Attempt to digitize the diamond centers in the original PDF image, Fig. 2a, p. 569.
# The axes are linear. Speeds are rounded to 1 km/s and yields to 0.01 atoms/impact.
_CHONDRITIC_SPEED_KM_S = (11, 15, 20, 30, 40, 50, 60, 72)
_CHONDRITIC_YIELD = (0.00, 0.01, 0.06, 0.27, 0.57, 0.91, 1.32, 2.05)


def chondritic_yield_popova_2007(velocity: Numeric) -> Numeric:
    """Interpolate the chondritic yield in atoms per incident particle.[^1]

    ``velocity`` is the relative speed in m/s. The piecewise-linear curve
    comes from the eight plotted simulation points in Figure 2a and applies
    to the O, N2 and O2 mixture at 150 km. The input range is 11-72 km/s.

    [^1]: Popova OP, Strelkov AS, Sidneva SN (2007) Sputtering of fast
        meteoroids' surface. Adv Space Res 39:567-573. Sect. 3 and Fig. 2a.
        https://doi.org/10.1016/j.asr.2006.05.008
    """
    speed = np.asarray(velocity, dtype=float) / 1e3
    if np.any(~np.isfinite(speed) | (speed < _CHONDRITIC_SPEED_KM_S[0]) | (speed > _CHONDRITIC_SPEED_KM_S[-1])):
        raise ValueError("The Popova chondritic yield covers speeds from 11 to 72 km/s.")
    return np.interp(speed, _CHONDRITIC_SPEED_KM_S, _CHONDRITIC_YIELD)


def sputtering_popova_2007(
    yield_per_projectile: Numeric | Callable[[Numeric], Numeric], mass: Numeric, velocity: Numeric, material: Material,
    density: AtmosphereData, shape_factor: float = 1.21,
) -> Numeric:
    """Return signed sputtering dm/dt [kg/s] from a supplied mean yield.[^1]

    Supply ``yield_per_projectile`` in ejected atoms per incident particle
    for the target and air mixture being modeled. A callable takes relative
    speed in m/s. The incident flux uses O, N2 and O2 number densities [m^-3].

    Note
    ----
        Section 2 of the paper uses a mean chondritic atom mass of 24 u.

    [^1]: Popova OP, Strelkov AS, Sidneva SN (2007) Sputtering of fast
        meteoroids' surface. Adv Space Res 39:567-573. Sect. 5.3.
        https://doi.org/10.1016/j.asr.2006.05.008
    """
    velocity, mass = np.broadcast_arrays(np.asarray(velocity, dtype=float), np.asarray(mass, dtype=float))
    incident_density = np.zeros_like(velocity)
    for projectile in ("O", "N2", "O2"):
        if projectile in density:
            number_density = density[projectile].values

            # TODO: Cludge to make sure dimensions are correct - is there a better way?
            if number_density.ndim > velocity.ndim:
                number_density = number_density.squeeze()
                if number_density.shape == velocity.squeeze().shape:
                    number_density = number_density.reshape(velocity.shape)

            if np.any(np.isinf(number_density) | (number_density < 0)):
                raise ValueError(f"Invalid number density for {projectile}.")

            # nan densities are just treated as 0
            incident_density = incident_density + np.where(np.isnan(number_density), 0.0, number_density)

    # Popova et al. (2007), Sect. 5.3, N = n_air * projected area * Y * speed.
    yield_value = yield_per_projectile(velocity) if callable(yield_per_projectile) else yield_per_projectile
    yield_weighted_density = incident_density * np.asarray(yield_value)
    return sputtering_mass_loss_rate(mass, velocity, material, yield_weighted_density, shape_factor)
