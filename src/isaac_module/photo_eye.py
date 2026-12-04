"""Through-beam photo-eye: one PhysX ray sampled every physics step, with a
count of the times the beam became blocked.

The beam is a one-ray, zero-minimum RangeSensor (same mount pose, own-link
exclusion and raycast), so only the sampling and the edge counter live here.
"""

import logging
import threading
from dataclasses import dataclass
from typing import Any, Optional

from .range_sensor import IsaacRangeSensorHandle, RangeSpec, _finite

LOGGER = logging.getLogger(__name__)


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

    def reset_all(self) -> None:
        """A world reset: the scene went back to its start, so forget the
        beam's state too (a parcel still in the beam counts again)."""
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

    def on_world_reset(self) -> None:
        self.state.reset_all()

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
        self.callback_name = f"photo_eye_{name}"
        self._warned = False

    def _compute_links(self) -> frozenset[str]:
        if not self.eye.exclude_mount:
            return frozenset()
        return super()._compute_links()

    def on_physics_step(self, _dt: float = 0.0) -> None:
        """Every physics step, on the sim thread: one ray, one edge check."""
        try:
            hit = self._make_cast()((1.0, 0.0, 0.0))
        except Exception:
            if not self._warned:
                LOGGER.exception("photo eye %s: beam cast failed", self.name)
                self._warned = True
            return
        self.state.update(hit)

    def close(self) -> None:
        def remove() -> None:
            try:
                self._sim.world.remove_physics_callback(self.callback_name)
            except Exception:
                LOGGER.debug("photo eye %s: callback already removed", self.name)

        self._sim.run(remove)
