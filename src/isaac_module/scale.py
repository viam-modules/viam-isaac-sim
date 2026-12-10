"""Platform scale: the filtering and bookkeeping behind
viam-labs:isaac-sim:scale. Nothing here imports Isaac; SimManager builds the
platform prim and contact view and hands in a `load` callable.

The scale weighs the normal contact force on its platform, low-pass filtered
with a 0.1 s time constant (the same numbers as the MuJoCo module). `stable`
means the filtered weight moved less than 5 g over the last 0.3 s.
"""

import logging
import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

LOGGER = logging.getLogger(__name__)

GRAVITY = 9.81
SCALE_TAU_S = 0.1
SCALE_STABLE_S = 0.3
SCALE_STABLE_KG = 0.005
DEFAULT_COLOR = (0.6, 0.6, 0.62)
# consecutive physics steps without a contact reading before readings() raises
MAX_MISSED_STEPS = 30


def _numbers(value: Any, size: int) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == size
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in value
        )
    )


@dataclass(frozen=True)
class ScaleSpec:
    """A scale's configuration; position (m) is the centre of the platform's
    top face, in the world frame."""

    size_m: tuple[float, float, float]
    color: tuple[float, float, float] = DEFAULT_COLOR
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    mock_weight_kg: float = 0.0

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any], label: str = "scale") -> "ScaleSpec":
        size = attrs.get("size_m")
        if not (_numbers(size, 3) and all(v > 0 for v in size)):
            raise ValueError(f"{label}: size_m must be a list of 3 positive numbers")
        color = attrs.get("color", DEFAULT_COLOR)
        if not (_numbers(color, 3) and all(0.0 <= c <= 1.0 for c in color)):
            raise ValueError(f"{label}: color must be a list of 3 numbers from 0 to 1")
        mock_kg = attrs.get("mock_weight_kg", 0.0)
        if (
            isinstance(mock_kg, bool)
            or not isinstance(mock_kg, (int, float))
            or not math.isfinite(mock_kg)
            or mock_kg < 0
        ):
            raise ValueError(f"{label}: mock_weight_kg must be a number >= 0")
        position = attrs.get("position", (0.0, 0.0, 0.0))
        orientation = attrs.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0))
        if not _numbers(position, 3) or not _numbers(orientation, 4):
            raise ValueError(f"{label}: position / orientation_wxyz are malformed")
        return cls(
            size_m=tuple(float(v) for v in size),  # type: ignore[arg-type]
            color=tuple(float(c) for c in color),  # type: ignore[arg-type]
            position=tuple(float(v) for v in position),  # type: ignore[arg-type]
            orientation_wxyz=tuple(float(v) for v in orientation),  # type: ignore[arg-type]
            mock_weight_kg=float(mock_kg),
        )

    def geometry_mm(self) -> dict[str, Any]:
        """The frame geometry to paste into the component's frame: the
        platform box, centred half its height below the frame."""
        x, y, z = (v * 1000.0 for v in self.size_m)
        return {
            "type": "box",
            "x": x,
            "y": y,
            "z": z,
            "translation": {"x": 0, "y": 0, "z": -z / 2},
        }


class ScaleFilter:
    """First-order filter of the platform load, plus the stable window. Time
    is the sum of the steps fed in, so a world reset (reset()) restarts it."""

    def __init__(
        self,
        tau_s: float = SCALE_TAU_S,
        stable_s: float = SCALE_STABLE_S,
        stable_kg: float = SCALE_STABLE_KG,
    ) -> None:
        self.tau_s = tau_s
        self.stable_s = stable_s
        self.stable_kg = stable_kg
        self.weight_kg = 0.0
        self.stable = False
        self._now = 0.0
        self._history: deque[tuple[float, float]] = deque()

    def reset(self) -> None:
        self.weight_kg = 0.0
        self.stable = False
        self._now = 0.0
        self._history.clear()

    def step(self, load_kg: float, dt: float) -> None:
        if not dt > 0.0:
            return
        self._now += dt
        # exact for any dt: 1 - exp(-dt/tau)
        self.weight_kg += (1.0 - math.exp(-dt / self.tau_s)) * (load_kg - self.weight_kg)
        self._history.append((self._now, self.weight_kg))
        # keep one sample at or before the window's start, so a full window is
        # seen with any physics step size (dropping everything older than the
        # window left it a hair short of stable_s with Isaac's float32 1/60 s step)
        while len(self._history) > 1 and self._history[1][0] <= self._now - self.stable_s:
            self._history.popleft()
        values = [v for _, v in self._history]
        self.stable = bool(
            self._now - self._history[0][0] >= self.stable_s - 1e-6
            and max(values) - min(values) < self.stable_kg
        )


class ScaleHandle:
    """What the scale component holds. `load` returns the kilograms pressing
    on the platform right now (None: no reading this step; it may also raise,
    e.g. on a stale physics view). `reinitialize()` rebuilds the physics
    view after a world reset; `invalidate()` marks it stale so that the next
    read rebuilds it (a collider edit); `detach` removes the physics
    callback."""

    def __init__(
        self,
        name: str,
        spec: ScaleSpec,
        load: Callable[[], Optional[float]],
        reinitialize: Optional[Callable[[], None]] = None,
        detach: Optional[Callable[[], None]] = None,
        invalidate: Optional[Callable[[], None]] = None,
    ) -> None:
        self.name = name
        self.spec = spec
        self._load = load
        self._reinitialize = reinitialize
        self._detach = detach
        self._invalidate = invalidate
        self._filter = ScaleFilter()
        self._lock = threading.Lock()
        self.tare_kg = 0.0
        self.missed_steps = 0

    @property
    def size(self) -> Sequence[float]:
        return self.spec.size_m

    @property
    def color(self) -> Sequence[float]:
        return self.spec.color

    def on_step(self, dt: float) -> None:
        """Physics callback (sim thread)."""
        try:
            load = self._load()
        except Exception as e:  # a stale view must not break the physics step
            load = None
            self._last_error = e
        with self._lock:
            if load is None:
                self.missed_steps += 1
                self._filter.stable = False
                return
            self.missed_steps = 0
            self._filter.step(load, dt)

    _last_error: Optional[BaseException] = None

    def before_world_reset(self, user: bool = False) -> None:
        """Mark the view stale before the reset: on_world_reset re-initializes
        it, but that hook is skipped when world.reset() raises, and the next
        read must then rebuild the view itself."""
        self.invalidate()

    def on_world_reset(self, user: bool = False) -> None:
        """Any world.reset() (the user's or an internal one) restarts the
        filter, keeps the tare, and leaves the contact view stale."""
        with self._lock:
            self._filter.reset()
            self.missed_steps = 0
        if self._reinitialize is not None:
            self._reinitialize()

    def invalidate(self) -> None:
        """The physics view may be stale (a collider was added or removed):
        the next read re-initializes it. Never raises."""
        if self._invalidate is not None:
            try:
                self._invalidate()
            except Exception:
                LOGGER.exception("scale %s: could not mark its view stale", self.name)

    def readings(self) -> dict[str, Any]:
        with self._lock:
            if self.missed_steps >= MAX_MISSED_STEPS:
                raise RuntimeError(
                    f"scale {self.name}: no contact reading for {self.missed_steps} "
                    f"physics steps (stale physics view?): {self._last_error or 'view returned None'}"
                )
            weight, stable = self._filter.weight_kg, self._filter.stable
        # to 0.1 g: the filter decays to denormals on an empty platform; + 0.0 drops -0.0
        return {"weight_kg": round(float(weight - self.tare_kg), 4) + 0.0, "stable": stable}

    def tare(self) -> float:
        with self._lock:
            self.tare_kg = self._filter.weight_kg
        return self.tare_kg

    def close(self) -> None:
        if self._detach is not None:
            self._detach()
            self._detach = None


class MockScaleHandle(ScaleHandle):
    """Mock mode has no physics: the weight is `mock_weight_kg`, settled."""

    def __init__(self, name: str, spec: ScaleSpec) -> None:
        super().__init__(name, spec, load=lambda: spec.mock_weight_kg)
        self._filter.weight_kg = spec.mock_weight_kg
        self._filter.stable = True

    def on_step(self, dt: float) -> None:
        pass

    def on_world_reset(self, user: bool = False) -> None:
        pass

    def invalidate(self) -> None:
        pass
