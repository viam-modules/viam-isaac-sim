"""Checks that a known arm's shipped kinematic model agrees with its Isaac USD.

Run it against a machine whose viam-server runs this module with Isaac Sim
(not the mock), once per arm asset:

    python examples/check_bundled_kinematics.py <address> --arm my-arm

At a few joint configurations it compares the two answers to "where is the end
of the arm, from its base":

- the simulator's: the arm's GetEndPosition, read off the USD stage, and
- viam-server's: forward kinematics of the model the arm serves, through the
  frame system (the arm's frame, seen from `<arm>_origin`).

They agree when the model's base frame, joint axes, zero pose and end frame are
the USD's. A constant offset at every configuration means the base or end
frame differs (an asset's base_yaw_offset_deg or end_effector_link in
KNOWN_ASSETS); an offset that changes with the joints means the joints do.

A lite6's model ends half a turn about z from its USD link on purpose (the real
arm's end frame): check it with --end-yaw-deg 180.

Set VIAM_API_KEY and VIAM_API_KEY_ID for a cloud machine. The arm moves.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os

from viam.components.arm import Arm, JointPositions
from viam.proto.common import Pose, PoseInFrame
from viam.robot.client import RobotClient
from viam.rpc.dial import DialOptions

from isaac_module.spatial import ov_to_quat, quat_conj, quat_mul

# degrees added to the arm's starting joints, small enough to stay clear of the
# floor and of joint limits from any reasonable starting pose
OFFSETS_DEG = (
    (0, 0, 0, 0, 0, 0, 0),
    (20, 0, 0, 0, 0, 0, 0),
    (0, -15, 0, 0, 0, 0, 0),
    (0, 0, 15, 0, 0, 0, 0),
    (0, 0, 0, 20, 0, 0, 0),
    (0, 0, 0, 0, 20, 0, 0),
    (0, 0, 0, 0, 0, 20, 0),
    (10, -10, 10, 10, 10, 10, 10),
)


def _difference(a: Pose, b: Pose) -> tuple[float, float]:
    """Distance (mm) and angle (degrees) between two poses."""
    distance = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
    qa = ov_to_quat(a.o_x, a.o_y, a.o_z, math.radians(a.theta))
    qb = ov_to_quat(b.o_x, b.o_y, b.o_z, math.radians(b.theta))
    w = abs(quat_mul(quat_conj(qa), qb)[0])
    return distance, math.degrees(2 * math.acos(min(1.0, w)))


def _turned(pose: Pose, yaw_deg: float) -> Pose:
    """The pose turned about its own z axis."""
    return Pose(x=pose.x, y=pose.y, z=pose.z, o_x=pose.o_x, o_y=pose.o_y, o_z=pose.o_z, theta=pose.theta + yaw_deg)


async def run(args: argparse.Namespace) -> dict:
    api_key, api_key_id = os.environ.get("VIAM_API_KEY"), os.environ.get("VIAM_API_KEY_ID")
    options = (
        RobotClient.Options.with_api_key(api_key=api_key, api_key_id=api_key_id)
        if api_key and api_key_id
        else RobotClient.Options(dial_options=DialOptions(insecure=not args.secure))
    )
    async with await RobotClient.at_address(args.address, options) as machine:
        arm = Arm.from_robot(machine, args.arm)
        start = list((await arm.get_joint_positions()).values)
        rows, worst_mm, worst_deg = [], 0.0, 0.0
        try:
            for offsets in OFFSETS_DEG:
                joints = [value + offset for value, offset in zip(start, offsets)]
                await arm.move_to_joint_positions(JointPositions(values=joints))
                await asyncio.sleep(args.settle_s)
                stage = _turned(await arm.get_end_position(), args.end_yaw_deg)
                model = (
                    await machine.transform_pose(
                        PoseInFrame(reference_frame=args.arm, pose=Pose(o_z=1)),
                        f"{args.arm}_origin",
                    )
                ).pose
                mm, deg = _difference(stage, model)
                worst_mm, worst_deg = max(worst_mm, mm), max(worst_deg, deg)
                rows.append({"joints_deg": joints, "position_mm": round(mm, 3), "angle_deg": round(deg, 3)})
        finally:
            await arm.move_to_joint_positions(JointPositions(values=start))
    agree = worst_mm <= args.tolerance_mm and worst_deg <= args.tolerance_deg
    return {
        "arm": args.arm,
        "status": "PASS" if agree else "FAIL",
        "worst_position_mm": round(worst_mm, 3),
        "worst_angle_deg": round(worst_deg, 3),
        "configurations": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("address", help="the machine's address, e.g. localhost:8080")
    parser.add_argument("--arm", required=True, help="the arm component's name")
    parser.add_argument("--secure", action="store_true", help="dial with TLS when no API key is set")
    parser.add_argument("--end-yaw-deg", type=float, default=0.0, help="the model's end frame about z from the USD's")
    parser.add_argument("--settle-s", type=float, default=1.0, help="wait after each move, for the joints to stop")
    parser.add_argument("--tolerance-mm", type=float, default=2.0)
    parser.add_argument("--tolerance-deg", type=float, default=0.5)
    result = asyncio.run(run(parser.parse_args()))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
