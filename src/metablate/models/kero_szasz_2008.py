"""Single-body ablation and fixed-direction trajectory from Kero (2008).

The model combines thermal ablation and the energy balance of Hill et al.
(2005) with the Rogers et al. (2005) implementation of the Tielens et al.
(1994) sputtering law. Kero (2008), Sects. 3.4-3.7, describes how the
equations were combined for the EISCAT trajectory fits.[^1][^2][^3]

[^1]: Kero J (2008) High-resolution meteor exploration with tristatic radar methods.
    https://www.diva-portal.org/smash/get/diva2:141525/FULLTEXT01.pdf
[^2]: Hill KA, Rogers LA, Hawkes RL (2005) High geocentric velocity meteor ablation.
    Astron Astrophys 444:615-624. https://doi.org/10.1051/0004-6361:20053053
[^3]: Rogers LA, Hill KA, Hawkes RL (2005) Mass loss due to sputtering and thermal
    processes in meteoroid ablation. Planet Space Sci 53:1341-1354.
    https://doi.org/10.1016/j.pss.2005.07.002
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from spacecoords import frames
from spacecoords.constants import WGS84

from .. import material, physics
from ..atmosphere import Atmosphere, AtmPymsis
from ..types import (
    Kwargs,
    Material,
    NDArray_3,
    NDArray_3xN,
    NDArray_N,
    Numeric,
    Options,
    Results,
)
from .model import MeteorModel

logger = logging.getLogger(__name__)


@dataclass
class KeroSzaszOptions(Options):
    """Configure the trajectory and its active mass-loss mechanisms.

    ``thermal_ablation=False`` freezes the temperature at its initial value,
    as in the original MATLAB sputtering-only mode. Dynamic drag still uses
    that temperature. The `sputtering` switch controls sputtering independently.
    """

    integral_resolution: int = 100
    minimum_mass: float = 1e-11  # [kg]
    max_step_size: float = 5e-3  # [s]
    first_step: float | None = None  # [s]
    max_time: float = 100.0  # [s]
    method: str = "RK45"
    method_kwargs: Kwargs = field(default_factory=dict)
    sputtering: bool = False
    atmosphere: Atmosphere = field(default_factory=AtmPymsis)
    atmosphere_kwargs: Kwargs = field(default_factory=lambda: {"as_dataset": False})
    effective_atmospheric_temperature: float = 290  # [K]
    start_altitude: float | None = 150e3  # [m]
    material: Material = field(default_factory=lambda: material.get("cometary", as_dict=False))
    shape_factor: float = 1.21  # [1]
    emissivity: float = 0.9  # [1]
    thermal_ablation: bool = True


@dataclass
class KeroSzaszInitialState:
    epoch: np.datetime64
    position_ecef: NDArray_3  # m
    velocity_ecef: NDArray_3  # m/s
    mass: float  # kg
    # drag_coefficient (Gamma) = half the standard aerodynamic drag coefficient (0.5 * C_d)
    drag_coefficient: float | None = None  # [1]
    heat_transfer_coefficient: float | None = None  # [1]


@dataclass
class KeroSzaszResults(Results):
    """Trajectory and signed mass derivatives in kg/s."""

    t: NDArray_N
    distance: NDArray_N
    velocity: NDArray_N
    mass: NDArray_N
    temperature: NDArray_N
    position_ecef: NDArray_3xN
    velocity_ecef: NDArray_3xN
    thermal_massloss: NDArray_N
    sputtering_massloss: NDArray_N  # zero when sputtering is disabled

    @property
    def massloss(self) -> NDArray_N:
        """Total signed mass derivative [kg/s]."""
        return self.thermal_massloss + self.sputtering_massloss


class KeroSzasz2008(MeteorModel[KeroSzaszInitialState, KeroSzaszOptions, KeroSzaszResults]):

    def __init__(self, options: KeroSzaszOptions | None = None) -> None:
        if options is None:
            options = KeroSzaszOptions()
        self.options = options

    def run(self, parameters: KeroSzaszInitialState) -> KeroSzaszResults:
        """Integrate along the line defined by the initial state's ECEF position and velocity.

        The solver starts at the altitude in the options. The initial state
        provides the epoch, speed, mass and drag and heat transfer coefficients.
        Results report signed thermal and sputtering mass derivatives [kg/s] at
        each solver output. Set ``thermal_ablation`` to false in the options to
        emulate the MATLAB sputtering-only mode.

        TODO: Add additional dynamical parameters to data structure e.g.
        lambda and gamma if they are not constant

        """
        t0 = time.perf_counter()
        logger.debug(f"Running {self.__class__} model")

        velocity0 = np.linalg.norm(parameters.velocity_ecef)
        v_dir = parameters.velocity_ecef / velocity0

        def s_to_geo(s: float) -> NDArray_N:
            point_ecef = parameters.position_ecef + v_dir * s
            geo = frames.ecef_to_geodetic_wgs84(point_ecef[0], point_ecef[1], point_ecef[2], degrees=False)
            return geo

        init_displacement = minimize_scalar(lambda s: np.abs(s_to_geo(s)[2] - self.options.start_altitude)).x
        y0 = np.array(
            [
                velocity0,
                parameters.mass,
                init_displacement,
                self.options.effective_atmospheric_temperature,
            ],
            dtype=np.float64,
        )

        def _low_mass(t: float, y: NDArray_N, *args: object) -> float:
            res = y[1] / self.options.minimum_mass - 1
            return res

        _low_mass.terminal = True  # type: ignore[attr-defined]
        _low_mass.direction = -1  # type: ignore[attr-defined]

        events = [_low_mass]

        ivp_result = solve_ivp(
            fun=diff_eq_rhs,
            t_span=(0, self.options.max_time),
            y0=y0,
            args=(
                parameters.drag_coefficient,
                parameters.heat_transfer_coefficient,
                parameters.epoch,
                parameters.position_ecef,
                v_dir,
                self.options,
            ),
            method=self.options.method,
            max_step=self.options.max_step_size,
            first_step=self.options.first_step,
            dense_output=False,
            events=events,
            **self.options.method_kwargs,
        )
        logger.debug(f"{self.__class__} IVP integration complete")

        position_ecef = parameters.position_ecef[:, None] + v_dir[:, None] * ivp_result.y[2, :][None, :]
        velocity_ecef = v_dir[:, None] * ivp_result.y[0, :][None, :]

        thermal_massloss = np.zeros_like(ivp_result.t)
        if self.options.thermal_ablation:
            thermal_massloss = np.asarray(physics.thermal_ablation.thermal_ablation_hill_et_al_2005(
                mass=ivp_result.y[1, :],
                temperature=ivp_result.y[3, :],
                material_data=self.options.material,
                shape_factor=self.options.shape_factor,
            ))
        sputtering_massloss = np.zeros_like(thermal_massloss)
        if self.options.sputtering:
            for i, t in enumerate(ivp_result.t):
                _, sputtering_massloss[i] = _sputtering_at_state(
                    self.options,
                    parameters.epoch + np.timedelta64(int(t * 1e6), "us"),
                    position_ecef[:, i],
                    ivp_result.y[1, i],
                    ivp_result.y[0, i],
                )

        return KeroSzaszResults(
            runtime=time.perf_counter() - t0,
            t=ivp_result.t,
            distance=ivp_result.y[2, :],
            velocity=ivp_result.y[0, :],
            mass=ivp_result.y[1, :],
            temperature=ivp_result.y[3, :],
            position_ecef=position_ecef,
            velocity_ecef=velocity_ecef,
            thermal_massloss=thermal_massloss,
            sputtering_massloss=sputtering_massloss,
        )


def _sputtering_at_state(
    options: KeroSzaszOptions,
    time: np.datetime64,
    position_ecef: NDArray_3,
    mass: float,
    velocity: float,
) -> tuple[float, float]:
    x, y, z = position_ecef
    lat, lon, alt = frames.ecef_to_geodetic_wgs84(x, y, z, degrees=True)
    kwargs = {**options.atmosphere_kwargs, "mass_densities": False}
    atm = options.atmosphere.density(time=time, lat=lat, lon=lon, alt=alt, **kwargs)
    dmdt = physics.sputtering.sputtering_rogers_et_al_2005(
        mass, velocity, options.material, atm, options.shape_factor
    )
    return float(atm["Total"].values.item()), float(dmdt)


def diff_eq_rhs(
    t: float,
    y: NDArray_N,
    drag_coefficient: Numeric | None,
    heat_transfer_coefficient: Numeric | None,
    epoch: np.datetime64,
    reference_ecef: NDArray_3,
    v_dir_ecef: NDArray_3,
    options: KeroSzaszOptions,
) -> NDArray_N:
    """The right hand side of the differential equation to be integrated, i.e:

    The numpy vector is structured as follows (numbers indicating index):

        0. dvdt
        1. dmdt
        2. dsdt
        3. dTdt

    """
    vel, mass, s, temp = y

    # meteoroid height above earth surface
    point_ecef = reference_ecef + v_dir_ecef * s
    r = np.linalg.norm(point_ecef)
    time = epoch + np.timedelta64(int(t * 1e6), "us")

    rho_tot: Numeric
    if options.sputtering:
        rho_tot, dmdt_s = _sputtering_at_state(options, time, point_ecef, mass, vel)
    else:
        x, y_coord, z = point_ecef
        lat, lon, alt = frames.ecef_to_geodetic_wgs84(x, y_coord, z, degrees=True)
        rho_tot = options.atmosphere.total_density(
            time=time,
            lat=lat,
            lon=lon,
            alt=alt,
            **options.atmosphere_kwargs,
        ).squeeze()
        dmdt_s = 0.0
    N_rho_tot = rho_tot / options.atmosphere.mean_mass

    dmdt_a: Numeric = 0.0
    dTdt: Numeric = 0.0
    if options.thermal_ablation:
        dmdt_a = physics.thermal_ablation.thermal_ablation_hill_et_al_2005(
            mass=mass,
            temperature=temp,
            material_data=options.material,
            shape_factor=options.shape_factor,
        )
        if heat_transfer_coefficient is None:
            heat_transfer_coefficient = physics.thermal_ablation.heat_transfer_bronshten_1983(
                mass=mass,
                velocity=vel,
                temperature=temp,
                material_data=options.material,
                atm_total_number_density=N_rho_tot,
                mass_loss_thermal_ablation=-dmdt_a,
                atm_mean_mass=options.atmosphere.mean_mass,
                res=options.integral_resolution,
            )
        dTdt = physics.thermal_ablation.temperature_rate_hill_et_al_2005(
            mass=mass,
            velocity=vel,
            temperature=temp,
            material_data=options.material,
            shape_factor=options.shape_factor,
            atm_total_mass_density=rho_tot,
            mass_loss_thermal_ablation=-dmdt_a,
            Lambda=heat_transfer_coefficient,
            atm_temperature=options.effective_atmospheric_temperature,
            emissivity=options.emissivity,
        )

    if drag_coefficient is None:
        drag_coefficient = physics.thermal_ablation.drag_coefficient_bronshten_1983(
            mass=mass,
            velocity=vel,
            temperature=temp,
            material_data=options.material,
            atm_total_number_density=N_rho_tot,
            atm_mean_mass=options.atmosphere.mean_mass,
            res=options.integral_resolution,
        )

    # -- Differential equation for the velocity to solve
    dvdt_d = (
        -drag_coefficient
        * options.shape_factor
        * rho_tot
        * vel**2
        / (mass ** (1.0 / 3.0) * options.material.bulk_density ** (2.0 / 3.0))
    )  # [m/s2] drag equation (because of conservation of linear momentum):

    # TODO: Evolve the trajectory angle under gravity using the Stulov equations.
    # Project central gravity onto the fixed trajectory to obtain the speed derivative.
    dvdt_g = -WGS84.GM * np.dot(point_ecef, v_dir_ecef) / r**3
    dvdt = dvdt_d + dvdt_g

    # -- Differential equation for the displacement to solve
    dsdt = vel  # range from the common volume along the meteoroid trajectory

    dmdt = dmdt_a + dmdt_s  # total mass loss

    ret = np.array([dvdt, dmdt, dsdt, dTdt], dtype=np.float64)

    return ret
