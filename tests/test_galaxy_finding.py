"""
Tests for preparing the FOF6D galaxy-finding inputs.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from octavius.data_management import OctaviusConfig, OctaviusConstants, ParticleStore
from octavius.galaxy_finding.galaxy_finding import prepare_fof6d_data


def test_no_eligible_particles() -> None:
    """
    A rank whose haloes all have too few stars for a galaxy (as on ranks of a zoom that hold only low-mass haloes)
    has particles, but none pass the masks: preparation must return empty arrays rather than fail.

    AI-generated: claude-opus-5-5
    """
    config = OctaviusConfig(
        snapshot_path=Path("null"),
        output_dir=Path("null"),
        simulation_type="SIMBA",
        halo_id_source="SNAPSHOT",
        cores_per_rank=1,
    )
    simulation = SimpleNamespace(boxsize=100.0, mis=1.0)  # the only attributes the preparation uses

    n_stars = config.min_stars_per_galaxy - 1  # one too few for a galaxy
    stars = ParticleStore(ptype="star", n_particles=n_stars, is_baryonic=True)
    stars["HaloID"] = np.zeros(n_stars, dtype=np.int64)
    stars["pos"] = np.full((n_stars, 3), 50.0)
    stars["vel"] = np.zeros((n_stars, 3))

    n_gas = 3
    gas = ParticleStore(ptype="gas", n_particles=n_gas, is_baryonic=True)
    gas["HaloID"] = np.zeros(n_gas, dtype=np.int64)
    gas["pos"] = np.full((n_gas, 3), 50.0)
    gas["vel"] = np.zeros((n_gas, 3))
    gas["rho"] = np.full(n_gas, 1e-22)  # dense and star forming, so only the star count excludes the halo
    gas["sfr"] = np.ones(n_gas)
    gas["temperature"] = np.full(n_gas, 1e4)
    gas["metallicity"] = np.full(n_gas, 0.01)
    gas["helium_fraction"] = np.full(n_gas, 0.25)

    data, _ = prepare_fof6d_data(
        particles={"star": stars, "gas": gas}, simulation=simulation, config=config, constants=OctaviusConstants()
    )

    assert len(data.pos) == 0
    assert len(data.starts) == 0
