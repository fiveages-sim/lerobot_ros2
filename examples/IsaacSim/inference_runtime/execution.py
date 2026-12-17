"""Scheduling is independent of model inference and ROS message creation."""
from dataclasses import dataclass
from .contracts import Command, ContractError, finite


class DwellExecutor:
    """Ordered simulator-time pacing, one publish per tick, no burst catch-up.

    A command is kept for at least one period of observed simulation time.
    This proves pacing at the publisher, NOT controller acceptance/reachability.
    Empty queues hold the last target; callers decide whether to pause physics.
    Each tick's guard must reject stale feedback or changed control modes.
    """
    def __init__(self, publish, guard, *, stall_timeout=5.0):
        if finite(stall_timeout, 'stall timeout') <= 0:
            raise ContractError('stall timeout must be positive')
        self.publish, self.guard = publish, guard
        self.stall_timeout = stall_timeout
        self.chunk = None
        self.index = 0
        self.last_sent = None
        self.last_clock = None
        self.last_wall = None
        self.progress_wall = None
        self.last_sequence = -1
        self.events = []
        self.failed = False
        self.last_dwelled_at = None

    @property
    def idle(self):
        return self.chunk is None

    def offer(self, chunk):
        if self.failed or not self.idle:
            raise ContractError('executor failed or pending chunk would be overwritten')
        if chunk.sequence <= self.last_sequence:
            raise ContractError('duplicate/out-of-order chunk')
        self.chunk, self.index, self.last_sent = chunk, 0, None
        self.last_sequence = chunk.sequence

    def tick(self, sim_time, wall_time):
        if self.failed:
            raise ContractError('executor requires a new session after failure')
        try:
            return self._tick(sim_time, wall_time)
        except Exception:
            self.failed = True
            raise

    def _tick(self, sim, wall):
        finite(sim, 'simulation clock'); finite(wall, 'wall clock')
        if self.last_wall is not None and wall < self.last_wall:
            raise ContractError('wall clock reversed')
        if self.last_clock is not None and sim < self.last_clock - 1e-9:
            raise ContractError('simulation clock reset: flush and prepare a new session')
        if self.last_clock is None or sim > self.last_clock:
            self.progress_wall = wall
        self.last_clock, self.last_wall = sim, wall
        if self.idle:
            return None  # No zero action and no repeated camera read.
        if wall-self.progress_wall > self.stall_timeout:
            raise ContractError('simulation clock stalled')
        self.guard(sim)  # read-only; must raise on stale/mismatched state
        if self.last_sent is not None and sim-self.last_sent < self.chunk.period-1e-9:
            return None
        if self.index == len(self.chunk.actions):
            self.last_dwelled_at = sim
            self.events.append({'event': 'chunk_dwelled', 'chunk': self.chunk.sequence, 'sim': sim})
            self.chunk = None
            return None
        command = Command(self.chunk.sequence, self.index, self.chunk.actions[self.index], sim)
        self.publish(command)  # If publication fails, do not advance/retry blindly.
        self.events.append({'event': 'published', 'chunk': command.chunk, 'index': command.index,
                            'sim': sim, 'wall': wall,
                            'interval': None if self.last_sent is None else sim-self.last_sent})
        self.index += 1
        self.last_sent = sim  # Actual publication time, never an overdue nominal deadline.
        return command


@dataclass(frozen=True)
class StepReceipt:
    chunk: int
    index: int
    accepted: bool
    sim_time: float


def run_lockstep(chunk, backend, initial_time):
    """Integration contract for a future acknowledged step-capable simulator.

    backend.apply_and_step must acknowledge this command AND advance physics by
    period. Bare ROS Pose has no command ID/ack; it cannot implement this contract
    truthfully. No ROS/Isaac backend is supplied until that bridge is verified.
    """
    if not getattr(backend, 'supports_acknowledged_step', False):
        raise ContractError('backend lacks acknowledged simulation stepping')
    now = finite(initial_time, 'initial time')
    receipts = []
    for i, action in enumerate(chunk.actions):
        cmd = Command(chunk.sequence, i, action, now)
        receipt = backend.apply_and_step(cmd, chunk.period)
        if not receipt.accepted or (receipt.chunk, receipt.index) != (cmd.chunk, cmd.index):
            raise ContractError('missing/mismatched controller acknowledgement')
        if not abs(finite(receipt.sim_time, 'step receipt time')-now-chunk.period) < 1e-6:
            raise ContractError('simulator advanced an unexpected interval')
        receipts.append(receipt); now = receipt.sim_time
    return receipts
