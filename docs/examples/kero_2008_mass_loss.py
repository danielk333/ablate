"""Mass remaining during atmospheric entry in the Kero model.

Use the three cases illustrated by Kero (2008), Figure 5: thermal ablation,
sputtering, and both together.[^1] All three curves are computed from the
same 1 mg asteroidal body entering at 61 km/s. The trajectory has a zenith
distance of 35 degrees at the 96 km EISCAT common volume. Use a fixed drag
coefficient of 1 and a heat transfer coefficient of 0.6. 
For the sputtering case, zero collisional heating keeps
the body at ambient temperature, where vaporization is negligible.

TODO: This dissagrees with the published plot in [^1] but agrees with later published
    results [^2]. Find out why.

[^1]: Kero J (2008) High-resolution meteor exploration with tristatic radar methods.
    IRF Scientific Report 293, Fig. 5 and Sects. 3.4-3.7.
    https://www.diva-portal.org/smash/get/diva2:141525/FULLTEXT01.pdf
[^2]: Guttormsen G, Fletcher AC, Oppenheim MM (2020) Atomic-scale simulations
    of meteor ablation. J Geophys Res Space Physics 125:e2020JA028229.
    https://doi.org/10.1029/2020JA028229
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from spacecoords import frames

from metablate import material
from metablate.atmosphere import AtmPymsis
from metablate.models.kero_szasz_2008 import KeroSzasz2008, KeroSzaszInitialState, KeroSzaszOptions
from metablate.types import Kwargs


def main(output: Path | None = None) -> None:
    atmosphere_kwargs: Kwargs = {
        "f107": 86,
        "f107s": 96,
        "aps": np.full((1, 7), 6),
        "as_dataset": False,
    }
    atmosphere = AtmPymsis()
    atmosphere_kwargs["version"] = 0
    atmosphere_name = "NRLMSISE-00"

    lat, lon = 68.9, 21.9
    position = frames.geodetic_wgs84_to_ecef(lat, lon, 96e3, degrees=True)
    direction = -frames.azel_to_ecef(lat, lon, az=0, el=55, degrees=True)
    initial = KeroSzaszInitialState(
        epoch=np.datetime64("2005-09-22T03:00"),
        position_ecef=position,
        velocity_ecef=direction * 61e3,
        mass=1e-6,
        drag_coefficient=1.0,
        heat_transfer_coefficient=0.6,
    )
    options = KeroSzaszOptions(
        atmosphere=atmosphere,
        atmosphere_kwargs=atmosphere_kwargs,
        material=material.get("asteroidal", as_dict=False),
        start_altitude=500e3,
        max_time=25,
        max_step_size=0.025,
        method_kwargs={"rtol": 1e-7, "atol": [1e-5, 1e-15, 1e-4, 1e-5]},
    )

    fig, ax = plt.subplots(layout="constrained")
    for label, sputtering, state, style in (
        ("Thermal ablation + sputtering", True, initial, "k-"),
        ("Thermal ablation only", False, initial, "g-."),
        ("Sputtering only", True, replace(initial, heat_transfer_coefficient=0.0), "r--"),
    ):
        model = KeroSzasz2008(replace(options, sputtering=sputtering))
        result = model.run(state)
        x, y, z = result.position_ecef
        altitude = frames.ecef_to_geodetic_wgs84(x, y, z, degrees=True)[2]
        ax.plot(altitude / 1e3, result.mass * 1e6, style, label=label)

    ax.set(
        title=f"Kero mass loss with {atmosphere_name}",
        xlabel="Height [km]",
        ylabel="Remaining mass [mg]",
        xlim=(150, 50),
        xticks=np.arange(50, 151, 10),
        ylim=(0, 1.05),
    )
    ax.legend(loc="lower left")
    if output:
        fig.savefig(output, dpi=180)
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot Kero modeled mass loss by mechanism.")
    parser.add_argument("--output", type=Path, help="Path to save the figure")
    args = parser.parse_args(None if "__file__" in globals() else [])
    main(args.output)
