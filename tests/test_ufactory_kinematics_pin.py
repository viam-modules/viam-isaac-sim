"""The UFACTORY kinematics URLs must name a commit, not a branch.

viam-ufactory-xarm #147 moved arm/lite6_kinematics.json and
arm/xarm850_kinematics.json; a URL on `main` 404s and leaves the arm's frame
unlinked (`Some frames are not linked to the world frame`)."""

import re

from isaac_module.sim_manager import KNOWN_ASSETS

UFACTORY = [
    name
    for name, asset in KNOWN_ASSETS.items()
    if "viam-ufactory-xarm" in str(asset.get("kinematics", ""))
]


def test_there_are_ufactory_assets():
    assert {"lite6", "uf850_g2"} <= set(UFACTORY)


def test_ufactory_kinematics_urls_are_pinned_to_a_commit():
    for name in UFACTORY:
        url = KNOWN_ASSETS[name]["kinematics"]
        assert re.search(r"/viam-ufactory-xarm/[0-9a-f]{40}/arm/", url), (name, url)
