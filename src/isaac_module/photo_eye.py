"""Through-beam photo-eye: one PhysX ray sampled every physics step, with a
count of the times the beam became blocked.

The beam is a one-ray, zero-minimum RangeSensor (same mount pose, own-link
exclusion and raycast), so only the sampling and the edge counter live here.
"""

import itertools
import logging
import threading
from dataclasses import dataclass
from typing import Any, Optional

from .range_sensor import IsaacRangeSensorHandle, RangeSpec, _finite

LOGGER = logging.getLogger(__name__)

MAX_CONSECUTIVE_FAILURES = 30
_callback_ids = itertools.count(1)


@dataclass(frozen=True)
class PhotoEyeSpec:
    beam: RangeSpec
    # False for a world-framed eye: nothing is left out of the beam (the mount
    # prim is only the pose reference). True: the mount prim's subtree and its
    # own robot are invisible to the eye.
    exclude_mount: bool = True
    mock_blocked: bool = False

    @property
    def range_m(self) -> float:
        return self.beam.range_max_m

    @classmethod
    def from_attrs(cls, attrs: dict[str, Any]) -> "PhotoEyeSpec":
        range_m = _finite("range_m", attrs.get("range_m", 2.0))
        if range_m <= 0:
            raise ValueError("range_m must be a finite, positive number")
        mock_blocked = attrs.get("mock_blocked", False)
        if not isinstance(mock_blocked, bool):
            raise ValueError("mock_blocked must be true or false")
        beam_attrs = {
            k: attrs[k]
            for k in ("parent_prim", "local_position", "local_orientation_wxyz", "local_orientation_rpy_deg")
            if attrs.get(k) is not None
        }
        beam = RangeSpec.from_attrs(
            {**beam_attrs, "cone_deg": 0, "range_min_m": 0, "range_max_m": range_m}
        )
        return cls(beam=beam, exclude_mount=bool(attrs.get("exclude_mount", True)), mock_blocked=mock_blocked)


class BeamState:
    """blocked / distance / count with rising-edge counting. Thread-safe: the
    sim thread updates it every step, gRPC threads read it."""

    def __init__(self, range_m: float) -> None:
        self.range_m = range_m
        self._lock = threading.Lock()
        self._blocked = False
        self._distance = range_m
        self._count = 0

    def update(self, hit_m: Optional[float]) -> None:
        """One sample: the distance to the nearest hit within range, or None."""
        with self._lock:
            blocked = hit_m is not None
            if blocked and not self._blocked:
                self._count += 1
            self._blocked = blocked
            self._distance = min(float(hit_m), self.range_m) if blocked else self.range_m

    def reset_count(self) -> None:
        with self._lock:
            self._count = 0

    def clear_beam(self, zero_count: bool) -> None:
        """A world reset. Only a user reset (`zero_count`) forgets the beam's
        state and zeroes the count (a parcel still in the beam then counts
        again). An internal reset, e.g. another component spawning, leaves both
        alone: clearing `_blocked` there would make anything still in the beam
        a new rising edge and inflate the count."""
        if not zero_count:
            return
        with self._lock:
            self._blocked = False
            self._distance = self.range_m
            self._count = 0

    def force(self, blocked: bool) -> None:
        """Set the state without counting (mock configuration)."""
        with self._lock:
            self._blocked = blocked
            self._distance = self.range_m / 2 if blocked else self.range_m

    def readings(self) -> dict[str, Any]:
        with self._lock:
            return {"blocked": self._blocked, "distance_m": self._distance, "count": self._count}


class PhotoEyeHandle:
    state: BeamState

    def readings(self) -> dict[str, Any]:
        return self.state.readings()

    def reset_count(self) -> None:
        self.state.reset_count()

    def on_world_reset(self, user: bool = False) -> None:
        """A user reset forgets the beam's state and zeroes the count; an
        internal reset (e.g. another component spawning) touches neither."""
        self.state.clear_beam(zero_count=user)

    def close(self) -> None:
        pass


class MockPhotoEyeHandle(PhotoEyeHandle):
    """Deterministic: starts at `mock_blocked` without counting it, and stays
    there until a test calls set_blocked (which counts rising edges)."""

    def __init__(self, spec: PhotoEyeSpec) -> None:
        self.spec = spec
        self.state = BeamState(spec.range_m)
        if spec.mock_blocked:
            self.state.force(True)

    def set_blocked(self, blocked: bool) -> None:
        self.state.update(self.spec.range_m / 2 if blocked else None)


class IsaacPhotoEyeHandle(PhotoEyeHandle, IsaacRangeSensorHandle):
    def __init__(self, sim: Any, spec: PhotoEyeSpec, name: str = "photo eye") -> None:
        IsaacRangeSensorHandle.__init__(self, sim, spec.beam, name)
        self.eye = spec  # self.spec is the beam's RangeSpec
        self.state = BeamState(spec.range_m)
        # unique per handle, so a reconfigure can add the new callback before
        # removing the old one
        self.callback_name = f"photo_eye_{name}_{next(_callback_ids)}"
        self._closed = False
        self._resetting = False  # between before_world_reset and on_world_reset
        self._failures = 0
        self._last_error = ""
        self._stepped = False  # a sample has been taken
        # A world-framed eye has a fixed origin and direction: no prim is read.
        self._world_framed = spec.beam.parent_prim.rstrip("/") == "/World" and not spec.exclude_mount

    def _compute_links(self) -> frozenset[str]:
        if not self.eye.exclude_mount:
            return frozenset()
        return super()._compute_links()

    def _mount_pose(self) -> tuple[Any, Any]:
        if self._world_framed:
            return (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)  # /World is the identity; no prim access
        # A fresh wrapper each step with reset_xform_properties=False: no xform
        # op is rewritten on the (possibly physics-driven) mount.
        return self._sim._isaac.SingleXFormPrim(
            self.spec.parent_prim, reset_xform_properties=False
        ).get_world_pose()

    def readings(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError(f"photo eye {self.name} was closed (reconfigured or removed)")
        if not self._sim.run(lambda: bool(self._sim.world.is_playing())):
            raise RuntimeError(
                f"photo eye {self.name}: the simulation is not playing, so the "
                "beam is not being sampled; play the simulation first"
            )
        if self._failures >= MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError(
                f"photo eye {self.name}: the beam cast failed on the last "
                f"{self._failures} physics steps ({self._last_error}); readings are stale"
            )
        if not self._stepped:
            raise RuntimeError(
                f"photo eye {self.name}: no physics step has sampled the beam yet"
            )
        return self.state.readings()

    def before_world_reset(self, user: bool = False) -> None:
        self._resetting = True

    def on_world_reset(self, user: bool = False) -> None:
        self._resetting = False
        self._links = None  # the cached own-link set is stale after a reset
        super().on_world_reset(user)

    def on_physics_step(self, _dt: float = 0.0) -> None:
        """Every physics step, on the sim thread: one ray, one edge check."""
        if self._closed:  # a stale subscription Isaac re-added on play
            return
        if self._resetting:
            if getattr(self._sim, "_in_reset", False):
                # world.reset() steps physics with bodies at their default poses; a
                # sample there would read as a blocked/clear edge
                return
            # the reset is over but on_world_reset never ran (world.reset() raised
            # and the after hooks are skipped): do not stay silenced forever
            self._resetting = False
        try:
            hit = self._make_cast()((1.0, 0.0, 0.0))
        except Exception as e:
            self._failures += 1
            self._last_error = f"{type(e).__name__}: {e}"
            if self._failures == 1:
                LOGGER.exception("photo eye %s: beam cast failed", self.name)
            return
        self._failures = 0
        self._stepped = True
        self.state.update(hit)

    def close(self) -> None:
        self._closed = True  # Isaac keeps _physics_functions across a stop; a re-subscribed step does nothing

        def remove() -> None:
            try:
                self._sim.world.remove_physics_callback(self.callback_name)
            except Exception:
                LOGGER.debug("photo eye %s: callback already removed", self.name)

        self._sim.run(remove)
