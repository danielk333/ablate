"""Optical emission from sputtered meteoroid material."""

from __future__ import annotations

import numpy as np
from scipy import constants

from ..types import Numeric


def sputtering_photon_rate(
    sputtering_massloss: Numeric,
    mean_atomic_mass: float,
    photons_per_atom: Numeric,
) -> Numeric:
    """Return photon production rate [photons/s] from sputtering[^1].

    [^1]: Popova OP, Strelkov AS, Sidneva SN (2007) Sputtering of fast
        meteoroids' surface. Adv Space Res 39:567-573. Sect. 5.3.
        https://doi.org/10.1016/j.asr.2006.05.008
    """
    massloss = np.asarray(sputtering_massloss, dtype=float)
    photon_yield = np.asarray(photons_per_atom, dtype=float)
    return (-massloss / mean_atomic_mass) * photon_yield


def emission_line_power(
    sputtering_massloss: Numeric,
    mean_atomic_mass: float,
    photons_per_atom: Numeric,
    wavelength_nm: float,
) -> Numeric:
    """Return emitted line power [W] given a first-collision approximation.

    When using the total sputtering rate, the effective ``photons_per_atom``
    must include the abundance of the emitting species and the relevant
    collision-partner probabilities. A measured emission cross section alone
    does not give the photon yield.
    """
    if not np.isfinite(wavelength_nm) or wavelength_nm <= 0:
        raise ValueError("Wavelength must be finite and positive.")
    photon_energy = constants.h * constants.c / (wavelength_nm * 1e-9)
    return photon_energy * sputtering_photon_rate(
        sputtering_massloss, mean_atomic_mass, photons_per_atom,
    )
