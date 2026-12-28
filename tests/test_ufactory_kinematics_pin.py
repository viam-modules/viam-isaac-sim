"""Known assets must not take their kinematics from a branch of another repo.

viam-ufactory-xarm #147 moved arm/lite6_kinematics.json and
arm/xarm850_kinematics.json; a URL on `main` 404s and leaves the arm's frame
unlinked (`Some frames are not linked to the world frame`). The UFACTORY arms
now ship their kinematic models, and any URL a known asset does name must hold
a commit sha."""

import re

import pytest

from isaac_module.kinematic_models import MODELS_DIR
from isaac_module.sim_manager import KNOWN_ASSETS


@pytest.mark.parametrize("name", ("lite6", "uf850_g2"))
def test_ufactory_arms_ship_their_kinematic_model(name):
    assert (MODELS_DIR / KNOWN_ASSETS[name]["kinematic_model"]).is_file()


def test_github_urls_of_known_assets_are_pinned_to_a_commit():
    for name, asset in KNOWN_ASSETS.items():
        for url in re.findall(r"https://raw\.githubusercontent\.com/[^\s'\"]+", str(asset)):
            assert re.match(r"https://raw\.githubusercontent\.com/[^/]+/[^/]+/[0-9a-f]{40}/", url), (name, url)
