"""Parcel spawner logic: config parsing, random draws, the spawn timer, the
infeed occupancy test and the despawn test, plus the glue that drives a pool
of dynamic cube props in the sim.

Everything up to `SimSpawnerBackend` is pure Python (no Isaac, no numpy), so it
is unit-tested with a fake backend. The core mirrors the MuJoCo module's
spawner (viam-labs:mujoco-sim:spawner): same attributes, draws, readings and
commands. The one difference: there is no conveyor here yet, so the infeed spot
is the `spawn_pose` attribute.

Threading: `Spawner` methods run on the sim thread (the physics callback and
the world-reset hooks already do). `SpawnerHandle` wraps one in `run`, a
callable that hops to the sim thread, for the viam-facing threads.

Isaac invalidates its live physics tensor views whenever physics-relevant USD
(scale, mass, friction, kinematic, collision) is edited while the simulation
plays. So nothing of the kind is authored at run time: every pool slot draws
its class, size, mass, colour and friction when the pool is authored (and
again on a user world reset, inside the reset), and spawning or despawning is
only a teleport through the tensor API. Parked parcels rest, dynamic, on a
static shelf far below the floor.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Sequence

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]

DEFAULT_COLOR = (0.6, 0.45, 0.3)
MAX_SPAWN_YAW_DEG = 10.0
# a parcel whose centre falls below this height (m) returns to the pool
DESPAWN_BELOW_M = -0.5
# parked parcels rest on a static shelf whose top is this far below the floor
# (rays from cameras, photo eyes and range sensors never reach them)
PARK_Z_M = -50.0
# clear gap between neighbouring parked parcels (m), and the shelf thickness
PARK_GAP_M = 0.1
SHELF_THICKNESS_M = 0.2
# gap between a new parcel's underside and the infeed surface (m)
SPAWN_CLEARANCE_M = 0.0005

_PARCEL_SERIALS = itertools.count(1)


# ----------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------


def _numbers(raw: Any, count: int, label: str) -> tuple[float, ...]:
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != count
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw)
        or any(not math.isfinite(v) for v in raw)
    ):
        raise ValueError(f"{label} must be {count} finite numbers, got {raw!r}")
    return tuple(float(v) for v in raw)


def _span(raw: Any, label: str) -> tuple[float, float]:
    low, high = _numbers(raw, 2, label)
    if low <= 0 or high < low:
        raise ValueError(f"{label} must be [low, high] with 0 < low <= high, got {raw!r}")
    return low, high


@dataclass(frozen=True)
class ParcelClass:
    name: str
    weight: float
    size: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    mass: tuple[float, float]
    color: tuple[tuple[float, float, float], tuple[float, float, float]]
    friction: float


def parse_classes(label: str, raw: Any) -> tuple[ParcelClass, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{label}: classes must be a list of at least one parcel class")
    classes = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            raise ValueError(f"{label}: every class needs a name")
        if item["name"] in seen:
            raise ValueError(f"{label}: duplicate class name {item['name']!r}")
        seen.add(item["name"])
        where = f"{label}: class {item['name']}"
        size = item.get("size_m")
        if isinstance(size, list) and len(size) == 3 and all(isinstance(a, list) for a in size):
            spans = tuple(_span(axis, f"{where}: size_m") for axis in size)
        else:
            spans = (_span(size, f"{where}: size_m"),) * 3
        color = item.get("color", list(DEFAULT_COLOR))
        if isinstance(color, dict):
            low, high = (
                _numbers(color.get(key), 3, f"{where}: color {key}") for key in ("min", "max")
            )
            if any(a > b for a, b in zip(low, high)):
                raise ValueError(f"{where}: color min must not exceed max")
        else:
            low = high = _numbers(color, 3, f"{where}: color")
        if any(not 0.0 <= v <= 1.0 for v in (*low, *high)):
            raise ValueError(f"{where}: color channels are 0 to 1")
        (weight,) = _numbers([item.get("weight", 1)], 1, f"{where}: weight")
        (friction,) = _numbers([item.get("friction", 1)], 1, f"{where}: friction")
        if weight <= 0 or friction < 0:
            raise ValueError(f"{where}: weight must be positive and friction >= 0")
        classes.append(
            ParcelClass(
                item["name"], weight, spans, _span(item.get("mass_kg"), f"{where}: mass_kg"),
                (low, high), friction,
            )
        )
    return tuple(classes)


@dataclass(frozen=True)
class DespawnBox:
    center: Vec3
    half: Vec3

    def contains(self, p: Sequence[float]) -> bool:
        return all(abs(p[i] - self.center[i]) <= self.half[i] for i in range(3))


def parse_despawn(label: str, raw: Any) -> tuple[DespawnBox, ...]:
    if not isinstance(raw, list):
        raise ValueError(f"{label}: despawn must be a list of boxes")
    boxes = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f'{label}: a despawn box is {{"center": [x, y, z], "size": [x, y, z]}}')
        center = _numbers(item.get("center"), 3, f"{label}: despawn center")
        size = _numbers(item.get("size"), 3, f"{label}: despawn size")
        if min(size) <= 0:
            raise ValueError(f"{label}: despawn size must be positive")
        boxes.append(DespawnBox(center, tuple(v / 2 for v in size)))  # type: ignore[arg-type]
    return tuple(boxes)


def _whole(raw: Any, label: str, minimum: int | None = None) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw != int(raw):
        raise ValueError(f"{label} must be a whole number")
    if minimum is not None and raw < minimum:
        raise ValueError(f"{label} must be a whole number >= {minimum}")
    return int(raw)


@dataclass(frozen=True)
class SpawnerConfig:
    name: str
    classes: tuple[ParcelClass, ...]
    spawn_position: Vec3
    spawn_yaw_deg: float
    interval_s: float
    pool_size: int
    seed: Optional[int]
    start_paused: bool
    despawn: tuple[DespawnBox, ...]

    @property
    def spot_radius(self) -> float:
        """Half diagonal of the footprint of the largest parcel any class can draw."""
        return max(math.hypot(c.size[0][1], c.size[1][1]) / 2 for c in self.classes)


def parse_config(name: str, attrs: dict[str, Any]) -> SpawnerConfig:
    """Validate a spawner's attributes; ValueError names the problem."""
    if attrs.get("conveyor") is not None:
        raise ValueError(
            f"{name}: conveyor components aren't available in this module yet; "
            'use spawn_pose ({"position": [x, y, z], "yaw_deg": 0}) for the infeed spot'
        )
    pose = attrs.get("spawn_pose")
    if not isinstance(pose, dict):
        raise ValueError(
            f'{name}: set spawn_pose to {{"position": [x, y, z] (m, the belt surface '
            'under the parcel), "yaw_deg": 0}}'
        )
    position = _numbers(pose.get("position"), 3, f"{name}: spawn_pose position")
    (yaw,) = _numbers([pose.get("yaw_deg", 0.0)], 1, f"{name}: spawn_pose yaw_deg")
    (interval,) = _numbers([attrs.get("interval_s", 4.0)], 1, f"{name}: interval_s")
    if interval <= 0:
        raise ValueError(f"{name}: interval_s must be positive")
    seed = attrs.get("seed")
    seed = None if seed is None else _whole(seed, f"{name}: seed")
    if not isinstance(attrs.get("start_paused", False), bool):
        raise ValueError(f"{name}: start_paused must be true or false")
    return SpawnerConfig(
        name=name,
        classes=parse_classes(name, attrs.get("classes")),
        spawn_position=position,  # type: ignore[arg-type]
        spawn_yaw_deg=yaw,
        interval_s=interval,
        pool_size=_whole(attrs.get("pool_size", 12), f"{name}: pool_size", 1),
        seed=seed,
        start_paused=bool(attrs.get("start_paused", False)),
        despawn=parse_despawn(name, attrs.get("despawn", [])),
    )


# ----------------------------------------------------------------------------
# the core
# ----------------------------------------------------------------------------


@dataclass
class Parcel:
    cls: str
    size: Vec3  # full edge lengths, m
    mass: float
    color: Vec3
    friction: float
    serial: int = 0


class Backend(Protocol):
    """What the core needs from the sim for one pool slot. All sim thread."""

    def author_shelf(self, center: Vec3, size: Vec3) -> None: ...

    def author(self, index: int, parcel: Parcel, position: Vec3) -> None: ...

    def activate(
        self, index: int, parcel: Parcel, position: Vec3, quat: Quat
    ) -> None: ...

    def park(self, index: int) -> None: ...

    def pose(self, index: int) -> tuple[Vec3, Quat]: ...

    def restore(self, index: int, position: Vec3, quat: Quat) -> None: ...


def yaw_quat(yaw_rad: float) -> Quat:
    return (math.cos(yaw_rad / 2), 0.0, 0.0, math.sin(yaw_rad / 2))


class Spawner:
    def __init__(
        self,
        config: SpawnerConfig,
        backend: Backend,
        names: Sequence[str],
        shelf_slots: int | None = None,
    ) -> None:
        """Authors the shelf and every pool slot through `backend` (physics
        edits: creation time only). `shelf_slots` is how many slots the shelf
        has to hold (at least the pool, more when a smaller pool reuses the
        prims of a larger one)."""
        if len(names) != config.pool_size:
            raise ValueError("one name per pool slot")
        self.config = config
        self.backend = backend
        self.names = list(names)
        self.layout = ParkLayout(config, max(shelf_slots or 0, config.pool_size))
        backend.author_shelf(*self.layout.shelf())
        self._seed = config.seed if config.seed is not None else random.SystemRandom().randrange(2**32)
        self._live: dict[int, Parcel] = {}
        self._saved: dict[int, tuple[Vec3, Quat]] | None = None
        self.restart()

    # -- state ---------------------------------------------------------------

    def restart(self) -> None:
        """The timer, the random stream and the counters, as at creation. Draws
        every slot's parcel and the order slots are used in, and authors them:
        physics edits, so only at creation and inside a user world reset."""
        self._random = random.Random(self._seed)
        count = self.config.pool_size
        self.slots = [self.draw_parcel() for _ in range(count)]
        self._order = self._random.sample(range(count), count)
        for i, parcel in enumerate(self.slots):
            self.backend.author(i, parcel, self.layout.position(i, parcel.size[2]))
        self.paused = self.config.start_paused
        self._next_s = 0.0  # the first parcel comes at once
        self.spawned = 0
        self.pool_exhausted = False
        self._pending: tuple[int, float] | None = None  # (slot, yaw) chosen, waiting for the infeed

    def _park(self, indices: Sequence[int]) -> None:
        for i in indices:
            self._live.pop(i, None)
            self.backend.park(i)

    # -- random draws ----------------------------------------------------------

    def draw_parcel(self) -> Parcel:
        """A random parcel (class, size, mass, colour, friction)."""
        rng = self._random
        cls = rng.choices(self.config.classes, weights=[c.weight for c in self.config.classes])[0]
        size = tuple(rng.uniform(low, high) for low, high in cls.size)
        mass = rng.uniform(*cls.mass)
        color = tuple(rng.uniform(low, high) for low, high in zip(*cls.color))
        return Parcel(cls.name, size, mass, color, cls.friction)  # type: ignore[arg-type]

    def draw_yaw(self) -> float:
        """A random yaw offset (rad) for one spawn."""
        limit = math.radians(MAX_SPAWN_YAW_DEG)
        return self._random.uniform(-limit, limit)

    # -- geometry --------------------------------------------------------------

    def _on_infeed(self, radius: float) -> int | None:
        """A live parcel at or above the infeed surface whose footprint overlaps a
        footprint of `radius` (a half diagonal) on the infeed spot."""
        sx, sy, sz = self.config.spawn_position
        for i, parcel in sorted(self._live.items()):
            (x, y, z), _ = self.backend.pose(i)
            if z > sz and math.hypot(x - sx, y - sy) < radius + math.hypot(
                parcel.size[0] / 2, parcel.size[1] / 2
            ):
                return i
        return None

    def _despawned(self, position: Sequence[float]) -> bool:
        return position[2] < DESPAWN_BELOW_M or any(b.contains(position) for b in self.config.despawn)

    # -- stepping ----------------------------------------------------------------

    def on_step(self, dt: float) -> None:
        """One physics step of sim time: despawn, then the timer."""
        gone = [i for i in sorted(self._live) if self._despawned(self.backend.pose(i)[0])]
        if gone:
            self._park(gone)
        if self.paused:
            return
        self._next_s -= dt
        if self._next_s <= 0.0 and self._spawn_next(force=False)[1] != "infeed occupied":
            self._next_s = self.config.interval_s  # spawned, or skipped for want of a free parcel

    def _spawn_next(self, force: bool) -> tuple[str | None, str]:
        """Spawn the next parcel on the infeed spot: (its name, "") or (None, why not)."""
        if len(self._live) >= self.config.pool_size:
            self.pool_exhausted = True
            return None, "pool exhausted"
        if self._pending is None:
            free = next(i for i in self._order if i not in self._live)
            self._pending = (free, self.draw_yaw())
        index, yaw = self._pending
        parcel = self.slots[index]
        if not force and self._on_infeed(math.hypot(parcel.size[0], parcel.size[1]) / 2) is not None:
            return None, "infeed occupied"
        sx, sy, sz = self.config.spawn_position
        position = (sx, sy, sz + parcel.size[2] / 2 + SPAWN_CLEARANCE_M)
        quat = yaw_quat(math.radians(self.config.spawn_yaw_deg) + yaw)
        parcel.serial = next(_PARCEL_SERIALS)
        self._live[index] = parcel
        self.backend.activate(index, parcel, position, quat)
        self._pending = None
        self.spawned += 1
        self.pool_exhausted = False
        return self.names[index], ""

    # -- commands ----------------------------------------------------------------

    def spawn_now(self, force: bool = False) -> tuple[str | None, str]:
        return self._spawn_next(force)

    def set_paused(self, paused: bool) -> None:
        self.paused = paused

    def take(self) -> bool:
        """Return the parcel on the infeed spot to the pool, if there is one."""
        i = self._on_infeed(self.config.spot_radius)
        if i is not None:
            self._park([i])
        return i is not None

    def clear(self) -> int:
        count = len(self._live)
        self._park(sorted(self._live))
        return count

    def close(self) -> None:
        """Park everything (the callback is removed by the owner)."""
        self.clear()

    # -- readings ------------------------------------------------------------------

    def readings(self) -> dict[str, Any]:
        present = self._on_infeed(self.config.spot_radius) is not None
        return {
            "spawned": self.spawned,
            "active": len(self._live),
            "paused": self.paused,
            "pool_exhausted": self.pool_exhausted,
            "seconds_until_next": max(0.0, self._next_s),
            # viam:workcell-components box-detect's names
            "enabled": not self.paused,
            "box_present": present,
            "interval_seconds": self.config.interval_s,
        }

    def parcels(self) -> list[dict[str, Any]]:
        out = []
        for i, parcel in sorted(self._live.items()):
            position, quat = self.backend.pose(i)
            out.append(
                {
                    "name": self.names[i],
                    "class": parcel.cls,
                    "pose": {"position": list(position), "orientation_wxyz": list(quat)},
                    "size": list(parcel.size),
                    "mass_kg": parcel.mass,
                }
            )
        return out

    # -- world reset -----------------------------------------------------------------

    def before_world_reset(self, user: bool = False) -> None:
        """A user reset returns every parcel to the pool and redraws the slots
        (new sizes, masses, colours, friction are authored here, so the
        world.reset() that follows rebuilds the physics views). An internal
        reset (a component spawned) puts every body back at its default pose,
        which for a pool prim is parked: remember where live parcels are so
        on_world_reset can put them back."""
        if user:
            self._saved = None
            self._park(sorted(self._live))
            self.restart()
        else:
            self._saved = {i: self.backend.pose(i) for i in self._live}

    def on_world_reset(self, user: bool = False) -> None:
        """An internal reset keeps live parcels where they were (pose only:
        their velocities are zero afterwards) and the timer running."""
        saved, self._saved = self._saved, None
        if not user and saved:
            for i, (position, quat) in saved.items():
                if i in self._live:
                    self.backend.restore(i, position, quat)


class SpawnerHandle:
    """The viam-facing side: thread-safe wrappers over a Spawner, plus the
    world-reset hooks (called by the sim manager on the sim thread)."""

    def __init__(
        self,
        core: Spawner,
        run: Callable[[Callable[[], Any]], Any],
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self.core = core
        self._run = run
        self._on_close = on_close
        self.closed = False

    def on_step(self, dt: float) -> None:
        if not self.closed:
            self.core.on_step(dt)

    def before_world_reset(self, user: bool = False) -> None:
        if not self.closed:
            self.core.before_world_reset(user)

    def on_world_reset(self, user: bool = False) -> None:
        if not self.closed:
            self.core.on_world_reset(user)

    def readings(self) -> dict[str, Any]:
        return self._run(self.core.readings)

    def parcels(self) -> list[dict[str, Any]]:
        return self._run(self.core.parcels)

    def spawn_now(self, force: bool = False) -> tuple[str | None, str]:
        return self._run(lambda: self.core.spawn_now(force))

    def set_paused(self, paused: bool) -> None:
        self._run(lambda: self.core.set_paused(paused))

    def take(self) -> bool:
        return self._run(self.core.take)

    def clear(self) -> int:
        return self._run(self.core.clear)

    def close(self) -> None:
        def shut() -> None:
            if self.closed:
                return
            self.closed = True
            if self._on_close is not None:
                self._on_close()
            self.core.close()

        self._run(shut)


def do_command(handle: SpawnerHandle, command: dict[str, Any]) -> dict[str, Any]:
    """The spawner's DoCommand surface (blocking; call from a worker thread)."""
    if command.get("take") is True:
        return {"taken": handle.take()}
    cmd = "spawn" if command.get("reset") is True else command.get("command")
    if cmd == "spawn":
        name, reason = handle.spawn_now(command.get("force") is True)
        return {"spawned": name, "reason": reason} if name is None else {"spawned": name}
    if cmd in ("pause", "resume"):
        handle.set_paused(cmd == "pause")
        return {"paused": cmd == "pause"}
    if cmd == "clear":
        return {"cleared": handle.clear()}
    if cmd == "get_parcels":
        return {"parcels": handle.parcels()}
    raise ValueError(f"unknown command: {command}")


# ----------------------------------------------------------------------------
# the sim backend
# ----------------------------------------------------------------------------


def pool_names(spawner_name: str, count: int, to_prim_name: Callable[[str], str]) -> list[str]:
    return [to_prim_name(f"{spawner_name}_{i}") for i in range(count)]


def pool_prop(name: str, parcel: Parcel, position: Vec3) -> dict[str, Any]:
    """The world-prop spec of one pool cube: a 1 m edge scaled to its slot's
    parcel, resting parked on the shelf."""
    return {
        "name": name,
        "type": "cube",
        "size": 1.0,
        "scale": list(parcel.size),
        "color": list(parcel.color),
        "mass": parcel.mass,
        "static_friction": parcel.friction,
        "dynamic_friction": parcel.friction,
        "position": list(position),
        # parked parcels stay out of the world state store until they spawn
        "world_state": False,
    }


class ParkLayout:
    """Where parked parcels rest: a grid of slots on a static shelf, spaced by
    the largest edge any class can draw plus a gap, so they never touch."""

    def __init__(self, config: SpawnerConfig, slots: int) -> None:
        self.spacing = max(hi for c in config.classes for _, hi in c.size) + PARK_GAP_M
        self.cols = math.ceil(math.sqrt(slots))
        self.rows = math.ceil(slots / self.cols)

    def position(self, index: int, height: float) -> Vec3:
        """Centre of a parked parcel `height` tall, resting on the shelf top."""
        return (
            (index % self.cols) * self.spacing,
            (index // self.cols) * self.spacing,
            PARK_Z_M + height / 2 + SPAWN_CLEARANCE_M,
        )

    def shelf(self) -> tuple[Vec3, Vec3]:
        """(centre, size) of the shelf: its top surface is at PARK_Z_M."""
        return (
            ((self.cols - 1) * self.spacing / 2, (self.rows - 1) * self.spacing / 2,
             PARK_Z_M - SHELF_THICKNESS_M / 2),
            (self.cols * self.spacing, self.rows * self.spacing, SHELF_THICKNESS_M),
        )


class SimSpawnerBackend:
    """Drives pool props through a SimManager (sim thread only).

    `author_shelf` and `author` are the only methods that edit physics-relevant
    USD (scale, mass, friction, colour); the Spawner calls them at creation and
    inside a user world reset, and the caller then resets the world (`dirty`
    says something changed). `activate`, `park` and `restore` are teleports
    through the tensor API and nothing else: a parked parcel is a dynamic body
    at rest on the shelf."""

    def __init__(self, sim: Any, names: Sequence[str], shelf_name: str) -> None:
        self.sim = sim
        self.names = list(names)
        self.shelf_name = shelf_name
        self.dirty = False
        self._park_positions: dict[int, Vec3] = {}

    def _edit(self, name: str, spec: dict[str, Any], edits: Callable[[Any], None]) -> None:
        """Author a prop's spec: create it, or edit it in place when it differs
        (the caller resets the world afterwards)."""
        old = self.sim._prop_specs.get(name)
        keep = {"world_state": False}
        if old is not None and {k: v for k, v in old.items() if k not in keep} == {
            k: v for k, v in spec.items() if k not in keep
        }:
            return
        self.dirty = True
        self.sim._prop_specs[name] = spec
        self.sim._obstacle_colliders.pop(name, None)  # the store measures a cube prop once
        position = tuple(spec["position"])
        self.sim._mock_prop_poses[name] = {
            "position": position,
            "orientation_wxyz": (1.0, 0.0, 0.0, 0.0),
        }
        if self.sim.mock:
            return
        if old is None:
            self.sim._spawn_prop(spec)
        else:
            obj = self.sim.world.scene.get_object(name)
            edits(obj)
            # the world.reset() that follows returns the body here
            obj.set_default_state(position=list(position), orientation=[1.0, 0.0, 0.0, 0.0])

    def author_shelf(self, center: Vec3, size: Vec3) -> None:
        spec = {
            "name": self.shelf_name, "type": "cube", "size": 1.0, "scale": list(size),
            "fixed": True, "position": list(center), "world_state": False,
        }
        self._edit(self.shelf_name, spec, lambda obj: self._set_scale(obj, size))

    def author(self, index: int, parcel: Parcel, position: Vec3) -> None:
        self._park_positions[index] = position
        spec = pool_prop(self.names[index], parcel, position)

        def edits(obj: Any) -> None:
            import numpy as np

            self._set_scale(obj, parcel.size)
            obj.set_mass(parcel.mass)
            obj.get_applied_visual_material().set_color(np.array(parcel.color))
            material = obj.get_applied_physics_material()
            material.set_static_friction(parcel.friction)
            material.set_dynamic_friction(parcel.friction)

        self._edit(self.names[index], spec, edits)

    @staticmethod
    def _set_scale(obj: Any, size: Sequence[float]) -> None:
        import numpy as np

        obj.set_local_scale(np.array(size))

    def activate(self, index: int, parcel: Parcel, position: Vec3, quat: Quat) -> None:
        name = self.names[index]
        self.sim._prop_specs[name]["world_state"] = True
        self.sim._set_prop_pose(name, position, quat)

    def park(self, index: int) -> None:
        name = self.names[index]
        self.sim._prop_specs[name]["world_state"] = False
        self.sim._set_prop_pose(name, self._park_positions[index], (1.0, 0.0, 0.0, 0.0))

    def pose(self, index: int) -> tuple[Vec3, Quat]:
        name = self.names[index]
        if self.sim.mock:
            pose = self.sim._mock_prop_poses[name]
            return tuple(pose["position"]), tuple(pose["orientation_wxyz"])  # type: ignore[return-value]
        position, orientation = self.sim.world.scene.get_object(name).get_world_pose()
        return (
            tuple(float(v) for v in position),  # type: ignore[return-value]
            tuple(float(v) for v in orientation),  # type: ignore[return-value]
        )

    def restore(self, index: int, position: Vec3, quat: Quat) -> None:
        self.sim._set_prop_pose(self.names[index], position, quat)
