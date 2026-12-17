"""One outstanding policy request; execution must run on a separate caller loop."""
from concurrent.futures import ThreadPoolExecutor
from .contracts import ContractError, finite


class PolicyWorker:
    def __init__(self, adapter, *, timeout=10.0):
        if finite(timeout, 'inference timeout') <= 0:
            raise ContractError('non-positive inference timeout')
        self.adapter, self.timeout = adapter, timeout
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='policy-chunk')
        self.future = None
        self.failed = False
        self.started = None
        self.last_poll = None

    def submit(self, observation, sequence, period, wall_time):
        finite(wall_time, 'wall time')
        if self.failed or self.future is not None:
            raise ContractError('worker failed or request already pending')
        # Caller supplies an owned, validated Observation.snapshot.
        self.started = self.last_poll = wall_time
        self.future = self.pool.submit(self.adapter.predict, observation, sequence, period)

    def poll(self, wall_time):
        finite(wall_time, 'wall time')
        if self.failed:
            raise ContractError('worker failed')
        if self.future is None:
            return None
        if wall_time < self.last_poll:
            self.failed = True
            raise ContractError('wall clock reversed')
        self.last_poll = wall_time
        if wall_time-self.started > self.timeout:
            self.failed = True
            raise TimeoutError('policy deadline exceeded; do not reuse late chunk')
        if not self.future.done():
            return None
        try:
            result = self.future.result()
        except Exception:
            self.failed = True
            raise
        self.future = None
        return result

    def warmup(self, observation, period, wall_time):
        """Warm the SAME model thread; caller polls and discards this result.

        No executor offer, chunk counter, archive, or actuator publication occurs.
        Wrappers can provide warmup_predict to avoid archiving a fake live chunk.
        """
        if self.failed or self.future is not None:
            raise ContractError('worker failed or request already pending')
        self.started = self.last_poll = finite(wall_time, 'wall time')
        predict = getattr(self.adapter, 'warmup_predict', self.adapter.predict)
        self.future = self.pool.submit(predict, observation, -1, period)

    def close(self):
        self.failed = True
        # Python cannot kill a hung model thread. Production isolation must use
        # a supervised process; this template neither kills CUDA nor claims to.
        self.pool.shutdown(wait=False, cancel_futures=True)
