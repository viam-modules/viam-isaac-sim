# Kinematic models

One folder per known arm and gripper: `<asset>.json`, a Viam kinematic model
file, with its meshes under `meshes/`. Each link has a collision mesh (binary
STL) and a visual mesh (GLB). The arm and gripper components serve the model
through `GetKinematics` and each link's GLB through `Get3DModels`, so a 3D
viewer draws the robot as its real shape.

They are generated, not edited: `make kinematic-models` runs
`tools/build_kinematic_models.py`, which fetches each source below at the
commit given, expands its xacro, and converts it with `viam kinematics convert`.

## Sources

Each folder holds its source's own `LICENSE` (and `NOTICE`, where it has one),
which must accompany every copy.

| Assets | Source | Commit | License |
| --- | --- | --- | --- |
| `lite6`, `uf850_g2`, `lite6_gripper`, `g2` | [xArm-Developer/xarm_ros2](https://github.com/xArm-Developer/xarm_ros2) `xarm_description` | `34f6b76` | BSD-3-Clause, Copyright (c) 2018, UFACTORY Inc. |
| `ur3e`, `ur5e`, `ur10`, `ur10e`, `ur16e` | [UniversalRobots/Universal_Robots_ROS2_Description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description) | `d2d53bb` | BSD-3-Clause, Universal Robots A/S |
| `ur20` | the same repository | `d2d53bb` | description BSD-3-Clause; the meshes are Universal Robots "Graphical Documentation" under the terms in [`ur20/LICENSE-meshes.txt`](ur20/LICENSE-meshes.txt), which must accompany every copy of them |
| `franka` | [frankaemika/franka_description](https://github.com/frankaemika/franka_description) (`fer`) | `7aeeddc` | Apache-2.0, Copyright 2023 Franka Robotics GmbH |
| `robotiq_2f_85` | [PickNikRobotics/ros2_robotiq_gripper](https://github.com/PickNikRobotics/ros2_robotiq_gripper) `robotiq_description` | `5cede13` | BSD-3-Clause, Copyright (c) 2022, PickNik Robotics |

## Changes from the source

- Each model is cut out of its description: an arm from its base link to its
  last link (no tool, sensor or controller frames), a gripper from its base
  link down through its fingers.
- A link's visual meshes are merged into one GLB in the frame of the link's
  collision geometry, in meters, with the description's material color on a
  mesh that has none. A link of over 10,000 triangles is simplified as far as
  its surface moves by about 0.1 mm (0.05 mm for `ur3e`, `ur10` and
  `uf850_g2`). Simplified meshes, and those from an STL, get new vertex normals
  that keep edges sharp.
- Collision meshes are rewritten as binary STL with the description's origin
  and scale applied. One of over 2,000 triangles is simplified as far as its
  surface moves by about 0.5 mm.
- `make compare-kinematic-models` measures every mesh against its original.
- `ur5e` and `ur20` have a base link turned half a turn about z ahead of the
  description's `base_link`, the controller's base frame, as those assets are
  spawned turned (`base_yaw_offset_deg`).
- A gripper has a root link at its tool center point, the hand fixed behind it
  along -z by the asset's `tcp_offset_m`, because a gripper component's frame
  sits at its TCP. The `robotiq_2f_85` hand is turned 90 degrees about z there, so
  that its jaws open along y as the simulated hand's do.
- `lite6` ends in a frame turned half a turn about z from `link6`, the end frame of
  Viam's driver for the real arm. The `lite6_gripper` hand is turned back by as
  much, since it is fixed to `link6`.
- `franka` ends in a frame turned -45 degrees about z from `fer_link8`: `panda_hand`
  of the simulated arm.
- A continuous joint (the `ur3e` wrist) is a revolute joint limited to one turn
  each way, because viam-server cannot serve a frame system with an unbounded
  joint.
- `g2`: `drive_joint`'s limits are the `uf850_g2` USD's (a measured G2), not the
  description's.
