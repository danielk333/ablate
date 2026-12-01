"""Temperature-resolved ablation with sputtering"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from ..atmosphere import Atmosphere, AtmPymsis
from ..physics.thermal_ablation import temperature_rate_hill_et_al_2005, thermal_ablation_hill_et_al_2005
from ..types import AtmosphereData, Kwargs, Material, NDArray_N, Numeric, Options, Results
from .model import MeteorModel

_SPHERE_SHAPE_FACTOR = (9 * np.pi / 16)**(1 / 3)


@dataclass
class ThermalAndSputteringOptions(Options):
    """Material, atmosphere and rate laws for a spherical meteoroid.

    ``sputtering`` takes mass [kg], speed [m/s], material, atmospheric number
    densities [m^-3] and dimensionless shape factor. It returns signed dm/dt
    [kg/s]. Use ``None`` for thermal ablation alone.
    """

    material: Material
    sputtering: Callable[[Numeric, Numeric, Material, AtmosphereData, float], Numeric] | None
    atmosphere: Atmosphere = field(default_factory=AtmPymsis)
    atmosphere_kwargs: Kwargs = field(default_factory=lambda: {"as_dataset": False})
    emissivity: float = 0.9
    effective_atmospheric_temperature: float = 290.0  # K, radiative background
    minimum_relative_mass: float = 1e-6
    minimum_altitude: float = 0.0  # m
    minimum_velocity: float = 1e3  # m/s
    max_time: float = 100.0  # s
    max_step_size: float = 0.05  # s
    method: str = "BDF"
    method_kwargs: Kwargs = field(default_factory=dict)


@dataclass
class ThermalAndSputteringInitialState:
    """Entry conditions for the trajectory.

    A callable heat transfer coefficient takes mass [kg], speed [m/s],
    temperature [K], material and atmospheric number densities [m^-3].
    """

    epoch: np.datetime64
    latitude: float  # degrees
    longitude: float  # degrees
    height: float  # m
    velocity: float  # m/s
    mass: float  # kg
    zenith_angle: float  # radians, 0 is vertically downward entry
    temperature: float = 290.0  # K
    drag_coefficient: float = 1.0  # Gamma, based on rho * v^2
    heat_transfer_coefficient: float | Callable[[float, float, float, Material, AtmosphereData], float] = 1.0


@dataclass
class ThermalAndSputteringResults(Results):
    t: NDArray_N  # s
    height: NDArray_N  # m
    velocity: NDArray_N  # m/s
    temperature: NDArray_N  # K
    mass: NDArray_N  # kg
    thermal_massloss: NDArray_N  # signed kg/s
    sputtering_massloss: NDArray_N  # signed kg/s

    @property
    def massloss(self) -> NDArray_N:
        """Total signed mass derivative [kg/s]."""
        return self.thermal_massloss + self.sputtering_massloss


class ThermalAndSputtering(
    MeteorModel[ThermalAndSputteringInitialState, ThermalAndSputteringOptions, ThermalAndSputteringResults]
):
    """Integrate free-molecular drag, temperature, evaporation and sputtering.

    The heat balance and evaporation functions are the same as in KeroSzasz2008.
    A fixed atmospheric column and zenith angle follow the plane-parallel
    trajectory in Guttormsen et al. (2020), Eqs. 11-12.[^1]

    [^1]: Guttormsen G, Fletcher AC, Oppenheim MM (2020) Atomic-scale simulations
        of meteor ablation. J Geophys Res Space Physics 125:e2020JA028229.
        https://doi.org/10.1029/2020JA028229
    """

    def run(self, parameters: ThermalAndSputteringInitialState) -> ThermalAndSputteringResults:
        """Propagate the entry state and report each signed mass-loss term."""
        started = perf_counter()
        options = self.options
        material = options.material
        y0 = [1.0, parameters.velocity, parameters.temperature, parameters.height]
        minimums = (options.minimum_relative_mass, options.minimum_velocity, 0.0, options.minimum_altitude)
        if parameters.mass <= 0 or not 0 < options.minimum_relative_mass < 1:
            raise ValueError("Require positive initial mass and a relative mass cutoff between zero and one.")
        if not 0 <= parameters.zenith_angle < np.pi / 2 or any(y <= lo for y, lo in zip(y0, minimums)):
            raise ValueError("Require a descending entry with speed, height and temperature above their limits.")
        if options.minimum_velocity <= 0:
            raise ValueError("Require a positive minimum velocity.")

        atmosphere_kwargs = {**options.atmosphere_kwargs, "mass_densities": False}
        cos_zenith = np.cos(parameters.zenith_angle)

        def rates(state: NDArray_N) -> tuple[NDArray_N, float, float]:
            # Implicit solver trial states can cross the terminal event surfaces.
            mass_fraction, speed, temperature, height = np.maximum(state, minimums)
            temperature = float(max(temperature, 1e-6))
            mass = float(mass_fraction * parameters.mass)
            speed = float(speed)
            atmosphere = options.atmosphere.density(
                time=parameters.epoch, lat=parameters.latitude, lon=parameters.longitude,
                alt=height, **atmosphere_kwargs,
            )
            rho = float(atmosphere["Total"].values.item())
            if not np.isfinite(rho) or rho < 0:
                raise ValueError("The atmosphere must supply a finite, nonnegative total mass density.")
            dmdt_thermal = float(thermal_ablation_hill_et_al_2005(mass, temperature, material, _SPHERE_SHAPE_FACTOR))
            dmdt_sputtering = 0.0 if options.sputtering is None else float(
                options.sputtering(mass, speed, material, atmosphere, _SPHERE_SHAPE_FACTOR)
            )
            coefficient = parameters.heat_transfer_coefficient
            heat_transfer = (
                coefficient(mass, speed, temperature, material, atmosphere) if callable(coefficient) else coefficient
            )
            dtempdt = temperature_rate_hill_et_al_2005(
                mass, speed, temperature, material, _SPHERE_SHAPE_FACTOR, rho,
                -dmdt_thermal, heat_transfer, options.effective_atmospheric_temperature, options.emissivity,
            )
            area_over_mass = _SPHERE_SHAPE_FACTOR / (mass * material.bulk_density**2)**(1 / 3)
            dvdt = -parameters.drag_coefficient * area_over_mass * rho * speed**2
            return np.array([
                (dmdt_thermal + dmdt_sputtering) / parameters.mass, dvdt, dtempdt, -cos_zenith * speed,
            ]), dmdt_thermal, dmdt_sputtering

        def terminal(t: float, state: NDArray_N) -> float:
            return min(state[0] / minimums[0] - 1, state[1] / minimums[1] - 1, (state[3] - minimums[3]) / 1e3)

        terminal.terminal = True  # type: ignore[attr-defined]
        terminal.direction = -1  # type: ignore[attr-defined]
        solver_kwargs = {"rtol": 1e-7, "atol": [1e-11, 1e-4, 1e-4, 1e-4], **options.method_kwargs}
        solution = solve_ivp(
            lambda t, state: rates(state)[0], (0, options.max_time), y0, method=options.method,
            max_step=options.max_step_size, events=terminal, **solver_kwargs,
        )
        if not solution.success:
            raise RuntimeError(solution.message)

        thermal_rate, sputtering_rate = np.asarray([rates(state)[1:] for state in solution.y.T]).T
        return ThermalAndSputteringResults(
            runtime=perf_counter() - started,
            t=solution.t,
            height=solution.y[3],
            velocity=solution.y[1],
            temperature=solution.y[2],
            mass=solution.y[0] * parameters.mass,
            thermal_massloss=thermal_rate,
            sputtering_massloss=sputtering_rate,
        )
