"""Small opt-in integration point for sensor producers and external clock pumps."""
from collections import deque
from .contracts import ContractError, finite
from .execution import DwellExecutor
from .worker import PolicyWorker


class RuntimeSession:
    """Run bounded model requests without blocking the execution/guard callback.

    One coordinator thread calls observe and tick; sensor threads hand off
    snapshots through their own bounded queue. The caller calls tick on simulation
    updates. This first template replans at chunk boundaries and holds the last
    target during inference; it does not claim RTC/prefetch overlap or pause
    Isaac. Sensor acquisition must be timestamped and nonblocking upstream.
    """
    def __init__(self, adapter, publish, guard, *, required_observations,
                 period, execute_steps, observation_steps=1, max_age=.15,
                 max_skew=.05, max_result_age=.5, inference_timeout=10., max_chunks=None,
                 continuity=None, fresh_after_dwell=False, observation_wait_timeout=2., executor=None):
        if not required_observations or execute_steps < 1 or observation_steps < 1:
            raise ContractError('invalid session horizons/observations')
        if finite(period, 'period') <= 0 or finite(max_result_age, 'max result age') < 0:
            raise ContractError('invalid session timing')
        self.worker = PolicyWorker(adapter, timeout=inference_timeout)
        self.executor = executor if executor is not None else DwellExecutor(publish, guard)
        self.guard = guard
        self.required = required_observations
        self.period, self.execute_steps = period, execute_steps
        self.max_age, self.max_skew, self.max_result_age = max_age, max_skew, max_result_age
        self.history = deque(maxlen=observation_steps)
        self.sequence = 0
        self.failed = False
        self.events = []
        self.last_observation = -1
        self.last_prediction_observation = -1
        self.model_kind = adapter.policy.config.type
        if max_chunks is not None and (not isinstance(max_chunks, int) or max_chunks < 1):
            raise ContractError('max_chunks must be a positive integer')
        self.max_chunks = max_chunks
        self.continuity = continuity
        self.fresh_after_dwell = fresh_after_dwell
        self.observation_floor = None
        self.wait_started = None
        self.observation_wait_timeout = finite(observation_wait_timeout, 'observation wait timeout')
        if self.observation_wait_timeout <= 0:
            raise ContractError('observation wait timeout must be positive')

    def require_observations_after(self, sim_time):
        """Discard pre-preparation/pre-warmup inputs without changing action indices."""
        self.observation_floor = finite(sim_time, 'observation floor')
        self.history.clear()

    def observe(self, observation, now):
        if self.failed or observation.sequence <= self.last_observation:
            raise ContractError('failed session or out-of-order observation')
        snapshot = observation.snapshot(self.required, now, self.max_age, self.max_skew)
        self.history.append(snapshot)
        self.last_observation = observation.sequence

    def tick(self, sim_time, wall_time):
        if self.failed:
            raise ContractError('session requires reset after failure')
        try:
            self.guard(sim_time)
            result = self.worker.poll(wall_time)
            if result is not None:
                self.events.append({'event':'prediction_received','chunk':result.sequence,'sim':sim_time,
                                    'observed_at':result.observed_at,'source_age_sec':sim_time-result.observed_at})
                if not 0 <= sim_time-result.observed_at <= self.max_result_age:
                    raise ContractError('prediction stale/future at delivery; not executing it')
                if self.continuity is not None:
                    self.continuity.check(result, self.execute_steps, sim_time)
                self.executor.offer(result.prefix(self.execute_steps))
                self.events.append({'event':'chunk_ready','chunk':result.sequence,'sim':sim_time,
                                    'observed_at':result.observed_at,
                                    'source_age_sec':sim_time-result.observed_at})
            sent = self.executor.tick(sim_time,wall_time)
            if sent is not None and self.continuity is not None:
                self.continuity.published(sent)
            if self.fresh_after_dwell and self.executor.last_dwelled_at is not None:
                self.observation_floor = max(self.observation_floor or float('-inf'), self.executor.last_dwelled_at)
            waiting = (self.executor.idle and self.worker.future is None
                       and (self.max_chunks is None or self.sequence < self.max_chunks))
            if waiting:
                if self.wait_started is None:self.wait_started = wall_time
                if (self.fresh_after_dwell or self.observation_floor is not None) and wall_time-self.wait_started > self.observation_wait_timeout:
                    raise ContractError('fresh complete observation deadline exceeded')
            else:
                self.wait_started = None
            if (self.executor.idle and self.worker.future is None and len(self.history)==self.history.maxlen
                    and (self.max_chunks is None or self.sequence < self.max_chunks)):
                latest = self.history[-1]
                if self.observation_floor is not None and min(latest.stamps[k] for k in self.required) < self.observation_floor-1e-8:
                    return sent
                # Never ask repeatedly from an unchanged observation while cameras are stalled.
                if latest.sequence > self.last_prediction_observation:
                    latest.snapshot(self.required,sim_time,self.max_age,self.max_skew)
                    input_obs = tuple(self.history) if self.model_kind=='diffusion' else latest
                    self.worker.submit(input_obs,self.sequence,self.period,wall_time)
                    self.events.append({'event':'policy_submitted','chunk':self.sequence,'observation':latest.sequence,'sim':sim_time,
                                        'observed_at':latest.sim_time,'sensor_stamps':dict(latest.stamps),
                                        'oldest_sensor_age_sec':sim_time-min(latest.stamps.values()),
                                        'observation_floor':self.observation_floor,
                                        'fresh_wait_wall_sec':wall_time-self.wait_started if self.wait_started is not None else 0.})
                    self.wait_started = None
                    self.last_prediction_observation=latest.sequence
                    self.sequence += 1
            return sent
        except Exception:
            self.failed=True
            self.worker.close()
            raise

    def close(self):
        self.failed=True
        self.worker.close()
