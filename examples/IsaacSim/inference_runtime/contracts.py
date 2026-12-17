"""Explicit contracts shared by model, scheduler and transport adapters."""
from dataclasses import dataclass
from copy import deepcopy
import math
from typing import Any, Mapping


class ContractError(ValueError):
    pass


def finite(value, label):
    if not math.isfinite(value):
        raise ContractError(f'{label} must be finite')
    return value


@dataclass(frozen=True)
class Observation:
    sequence: int
    sim_time: float
    payload: Mapping[str, Any]
    stamps: Mapping[str, float]

    def snapshot(self, required, now, max_age, max_skew):
        finite(now, 'now')
        finite(self.sim_time, 'observation time')
        if not required or finite(max_age, 'max age') < 0 or finite(max_skew, 'max skew') < 0:
            raise ContractError('invalid observation contract')
        if not 0 <= now - self.sim_time <= max_age:
            raise ContractError('stale or future observation')
        times = []
        for key in required:
            if key not in self.payload or key not in self.stamps:
                raise ContractError(f'missing observation/stamp: {key}')
            stamp = finite(self.stamps[key], key)
            if not 0 <= now - stamp <= max_age:
                raise ContractError(f'stale or future sensor: {key}')
            times.append(stamp)
        if max(times) - min(times) > max_skew:
            raise ContractError('unsynchronized observations')
        return Observation(self.sequence, self.sim_time,
                           deepcopy({k: self.payload[k] for k in required}),
                           {k: self.stamps[k] for k in required})


@dataclass(frozen=True)
class Chunk:
    sequence: int
    observation_sequence: int
    observed_at: float
    period: float
    actions: tuple[tuple[float, ...], ...]
    model_kind: str

    def __post_init__(self):
        finite(self.observed_at, 'chunk origin')
        if finite(self.period, 'action period') <= 0 or not self.actions:
            raise ContractError('empty chunk or non-positive action period')
        width = len(self.actions[0])
        if not width or any(len(a) != width for a in self.actions):
            raise ContractError('ragged action chunk')
        for row in self.actions:
            for v in row:
                finite(v, 'action')

    def prefix(self, steps):
        if not isinstance(steps, int) or not 1 <= steps <= len(self.actions):
            raise ContractError('execution horizon outside predicted chunk')
        return Chunk(self.sequence, self.observation_sequence, self.observed_at,
                     self.period, self.actions[:steps], self.model_kind)


@dataclass(frozen=True)
class Command:
    chunk: int
    index: int
    values: tuple[float, ...]
    sim_time: float


def future_prefix(chunk, now):
    """Explicit realtime alignment, not used by lossless DwellExecutor.

    Returns (expired_count, remaining future actions). No implicit replay of
    expired actions and no overwrite of already committed controller commands.
    This alone is NOT RTC, blending, or a complete realtime executor.
    """
    finite(now, 'now')
    expired = min(len(chunk.actions), max(0, math.ceil((now-chunk.observed_at)/chunk.period - 1e-9)))
    return expired, chunk.actions[expired:]
