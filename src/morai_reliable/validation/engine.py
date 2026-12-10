"""Deterministic verdict rules shared by replay and live validation.

The time coordinate is a monotonic, receiver-side clock in seconds. The engine
does not send control commands or infer the root cause of a failed drive.
"""

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, Optional, Tuple


@dataclass(frozen=True)
class TelemetrySample:
    time_s: float
    x: float
    y: float
    speed_mps: float
    collision_ids: Tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value):
        required = ("time_s", "x", "y", "speed_mps")
        for key in required:
            if key not in value:
                raise ValueError("telemetry sample requires {}".format(key))
            if isinstance(value[key], bool):
                raise ValueError("telemetry {} must be numeric, not boolean".format(key))
        numbers = [float(value[key]) for key in required]
        if not all(math.isfinite(number) for number in numbers):
            raise ValueError("telemetry numbers must be finite")
        if numbers[0] < 0:
            raise ValueError("telemetry time_s must be nonnegative")
        ids = value.get("collision_ids", [])
        if not isinstance(ids, (list, tuple)):
            raise ValueError("collision_ids must be a list")
        return cls(*numbers, tuple(str(item) for item in ids))


@dataclass(frozen=True)
class Criteria:
    goal_x: float
    goal_y: float
    goal_radius_m: float = 2.0
    goal_speed_max_mps: Optional[float] = 0.5
    goal_hold_s: float = 1.0
    departure_speed_mps: float = 1.0 / 3.6
    stop_speed_mps: float = 1.0 / 3.6
    continuous_stop_s: float = 20.0
    drive_timeout_s: float = 60.0
    departure_timeout_s: float = 30.0
    max_sample_gap_s: float = 2.0

    def __post_init__(self):
        for key, value in asdict(self).items():
            if value is None and key == "goal_speed_max_mps":
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError("criteria.{} must be finite".format(key))
            if key not in ("goal_x", "goal_y") and value < 0:
                raise ValueError("criteria.{} must be nonnegative".format(key))
        for key in ("goal_radius_m", "drive_timeout_s", "departure_timeout_s", "max_sample_gap_s"):
            if getattr(self, key) <= 0:
                raise ValueError("criteria.{} must be positive".format(key))

    @classmethod
    def from_dict(cls, value):
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError("unknown criteria keys: {}".format(sorted(unknown)))
        return cls(**value)


@dataclass(frozen=True)
class Evaluation:
    verdict: str
    category: str
    reason: str
    elapsed_s: float
    observed_s: float
    sample_count: int
    departed: bool
    max_speed_mps: float
    min_goal_distance_m: Optional[float]
    traveled_distance_m: float
    collision_ids: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class Evaluator:
    """One scenario; terminal result is sticky and cannot become a later PASS."""

    def __init__(self, criteria):
        self.criteria = criteria
        self.first_time = None
        self.previous = None
        self.departure_time = None
        self.stopped_since = None
        self.goal_since = None
        self.samples = 0
        self.max_speed = 0.0
        self.min_goal = None
        self.traveled = 0.0
        self.collisions = set()
        self.result = None

    @property
    def state(self):
        if self.result is not None:
            return self.result.verdict
        return "DRIVING" if self.departure_time is not None else "WAITING_FOR_DEPARTURE"

    def _finish(self, verdict, category, reason, now):
        first = self.first_time if self.first_time is not None else now
        elapsed = 0.0 if self.departure_time is None else max(0.0, now - self.departure_time)
        self.result = Evaluation(
            verdict, category, reason, elapsed, max(0.0, now - first), self.samples,
            self.departure_time is not None, self.max_speed, self.min_goal,
            self.traveled, tuple(sorted(self.collisions)),
        )
        return self.result

    def feed(self, sample):
        if self.result is not None:
            return self.result
        if not isinstance(sample, TelemetrySample):
            sample = TelemetrySample.from_dict(sample)
        # Also validate directly constructed dataclass samples.
        sample = TelemetrySample.from_dict(asdict(sample))
        now = sample.time_s
        if self.first_time is None:
            self.first_time = now
        previous = self.previous
        if previous is not None and now <= previous.time_s:
            raise ValueError("telemetry time_s must strictly increase")
        self.samples += 1
        self.collisions.update(sample.collision_ids)
        speed = abs(sample.speed_mps)
        self.max_speed = max(self.max_speed, speed)
        distance = math.hypot(sample.x - self.criteria.goal_x, sample.y - self.criteria.goal_y)
        self.min_goal = distance if self.min_goal is None else min(self.min_goal, distance)
        self.previous = sample
        if self.collisions:
            return self._finish("COLLISION", "DRIVING_FAILURE", "collision observed", now)
        if previous is not None:
            gap = now - previous.time_s
            if gap > self.criteria.max_sample_gap_s:
                return self._finish("TELEMETRY_LOSS", "SYSTEM_ERROR", "sample gap exceeds configured limit", now)
            self.traveled += math.hypot(sample.x - previous.x, sample.y - previous.y)
        if self.departure_time is None:
            if speed > self.criteria.departure_speed_mps:
                self.departure_time = now
            elif now - self.first_time >= self.criteria.departure_timeout_s:
                return self._finish("NO_DEPARTURE", "DRIVING_FAILURE", "departure was not observed", now)
            else:
                return None
        elapsed = now - self.departure_time
        if elapsed > self.criteria.drive_timeout_s:
            return self._finish("TIMEOUT", "DRIVING_FAILURE", "goal not reached within driving deadline", now)
        acceptable_speed = (self.criteria.goal_speed_max_mps is None or
                            speed <= self.criteria.goal_speed_max_mps)
        if distance <= self.criteria.goal_radius_m and acceptable_speed:
            self.goal_since = now if self.goal_since is None else self.goal_since
            if now - self.goal_since >= self.criteria.goal_hold_s:
                return self._finish("SUCCESS", "SUCCESS", "goal conditions satisfied", now)
        else:
            self.goal_since = None
        if speed <= self.criteria.stop_speed_mps:
            self.stopped_since = now if self.stopped_since is None else self.stopped_since
            if (self.criteria.continuous_stop_s > 0 and
                    now - self.stopped_since >= self.criteria.continuous_stop_s):
                return self._finish("STANDSTILL", "DRIVING_FAILURE", "continuous low-speed interval exceeded", now)
        else:
            self.stopped_since = None
        if elapsed >= self.criteria.drive_timeout_s:
            return self._finish("TIMEOUT", "DRIVING_FAILURE", "goal not reached within driving deadline", now)
        return None

    def incomplete(self, reason="telemetry stream ended before a terminal verdict"):
        if self.result is not None:
            return self.result
        now = self.previous.time_s if self.previous is not None else 0.0
        return self._finish("INCOMPLETE_REPLAY", "INCOMPLETE", reason, now)

    def telemetry_lost(self, now, reason="no fresh telemetry before receive deadline"):
        if self.result is not None:
            return self.result
        return self._finish("TELEMETRY_LOSS", "SYSTEM_ERROR", reason, now)


def evaluate_stream(samples: Iterable[TelemetrySample], criteria: Criteria):
    evaluator = Evaluator(criteria)
    for sample in samples:
        result = evaluator.feed(sample)
        if result is not None:
            return result
    return evaluator.incomplete()
