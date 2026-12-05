"""High-frequency mouse interpolation, handoff grace, and inertia decay helpers."""

import math
import os


DEFAULT_MOUSE_INTERP_HZ = 100.0
MIN_HANDOFF_GRACE_SECONDS = 0.100
MAX_HANDOFF_GRACE_SECONDS = 0.800
HANDOFF_GRACE_BATCH_RATIO = 0.85
INERTIA_HALF_LIFE_SECONDS = 0.070
INERTIA_MAX_DURATION_SECONDS = 0.150
INERTIA_INITIAL_GAIN = 0.65


def parse_bool_env(value, default=True):
    """Parse an environment boolean string; returns ``default`` when unset or empty."""
    if value is None:
        return bool(default)
    text = str(value).strip().lower()
    if not text:
        return bool(default)
    if text in {"0", "false", "off", "no"}:
        return False
    if text in {"1", "true", "on", "yes"}:
        return True
    return bool(default)


def resolve_mouse_interp_hz(value=None):
    """Resolve target mouse interpolation frequency in Hz."""
    raw = (
        os.environ.get("LUMINE_MOUSE_INTERP_HZ")
        or os.environ.get("LUMINE2_MOUSE_INTERP_HZ")
        if value is None
        else value
    )
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return DEFAULT_MOUSE_INTERP_HZ
    if isinstance(raw, bool):
        raise ValueError("mouse_interp_hz must be a finite number > 0")
    try:
        parsed = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("mouse_interp_hz must be a finite number > 0") from exc
    if not (math.isfinite(parsed) and parsed > 0):
        raise ValueError("mouse_interp_hz must be a finite number > 0")
    return parsed


def resolve_mouse_inertia_enabled(cli_disable=False, value=None):
    """Resolve whether inference-wait exponential mouse inertia decay is active."""
    if cli_disable:
        return False
    if value is not None:
        return bool(value)
    raw = os.environ.get("LUMINE_MOUSE_INERTIA")
    if raw is None or not str(raw).strip():
        raw = os.environ.get("LUMINE2_MOUSE_INERTIA")
    return parse_bool_env(raw, default=True)


def resolve_smooth_handoff_enabled(value=None):
    """Resolve whether batch-proportional smooth key handoff is enabled."""
    if value is not None:
        return bool(value)
    raw = os.environ.get("LUMINE_SMOOTH_HANDOFF")
    if raw is None or not str(raw).strip():
        raw = os.environ.get("LUMINE2_SMOOTH_HANDOFF")
    return parse_bool_env(raw, default=True)


def compute_substep_count(action_duration, target_hz=DEFAULT_MOUSE_INTERP_HZ):
    """Choose substep count per slice to target ``target_hz`` updates (approx 80-120 Hz)."""
    if not (math.isfinite(action_duration) and action_duration > 0):
        raise ValueError("action_duration must be finite and > 0")
    if not (math.isfinite(target_hz) and target_hz > 0):
        raise ValueError("target_hz must be finite and > 0")
    return max(1, int(round(action_duration * target_hz)))


def split_mouse_substeps(total, substeps):
    """Spread signed integer ``total`` uniformly across ``substeps`` using midpoint rounding.

    Guarantees ``sum(parts) == total`` exactly with no sign flips and even temporal spacing.
    """
    substeps = int(substeps)
    total = int(total)
    if substeps <= 1:
        return [total]
    if total == 0:
        return [0] * substeps
    sign = 1 if total > 0 else -1
    mag = abs(total)
    out = []
    prev = 0
    for i in range(1, substeps + 1):
        curr = (2 * i * mag + substeps) // (2 * substeps)
        out.append(sign * (curr - prev))
        prev = curr
    return out


def compute_handoff_grace_seconds(batch_duration):
    """Compute batch-proportional key/inertia handoff grace window in seconds."""
    if not (math.isfinite(batch_duration) and batch_duration >= 0):
        return MIN_HANDOFF_GRACE_SECONDS
    return min(
        MAX_HANDOFF_GRACE_SECONDS,
        max(MIN_HANDOFF_GRACE_SECONDS, batch_duration * HANDOFF_GRACE_BATCH_RATIO),
    )


class MouseInertiaDecay:
    """Conservative exponential decay of recent mouse velocity during inference waits."""

    def __init__(
        self,
        vx,
        vy,
        *,
        half_life=INERTIA_HALF_LIFE_SECONDS,
        max_duration=INERTIA_MAX_DURATION_SECONDS,
        gain=INERTIA_INITIAL_GAIN,
    ):
        self.vx = float(vx)
        self.vy = float(vy)
        self.half_life = float(half_life)
        self.max_duration = float(max_duration)
        self.gain = float(gain)
        self._lam = math.log(2.0) / self.half_life
        self.rem_x = 0.0
        self.rem_y = 0.0

    def is_active(self, elapsed):
        """Return True while residual velocity can still emit non-zero inertia steps."""
        return (self.vx != 0.0 or self.vy != 0.0) and elapsed < self.max_duration

    def step(self, t0, t1):
        """Integrate decayed velocity over ``[t0, t1]`` and emit rounded integer pixel deltas."""
        start = max(0.0, float(t0))
        end = min(self.max_duration, float(t1))
        if end <= start or (self.vx == 0.0 and self.vy == 0.0):
            return (0, 0)
        integral = (math.exp(-self._lam * start) - math.exp(-self._lam * end)) / self._lam
        dx_f = self.vx * self.gain * integral + self.rem_x
        ix = int(round(dx_f))
        self.rem_x = dx_f - ix

        dy_f = self.vy * self.gain * integral + self.rem_y
        iy = int(round(dy_f))
        self.rem_y = dy_f - iy
        return (ix, iy)
