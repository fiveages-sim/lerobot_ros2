"""Bounded diagnostic storage; compression never runs on the policy thread."""
import queue
import threading
import time
from pathlib import Path
import numpy as np
from .contracts import ContractError


class AsyncArchive:
    """Own CPU array snapshots, fail closed on backpressure/error, drain after pause.

    At most capacity queued snapshots plus one being written. No silent drops,
    no unbounded executor work queue. A stuck storage thread is daemonized and
    close has a deadline; incomplete storage makes the run unsuccessful.
    """
    def __init__(self, directory, capacity=2, writer=None):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise ContractError('archive capacity must be a positive integer')
        self.directory = Path(directory)
        self.queue = queue.Queue(capacity)
        self.lock = threading.Lock()
        self.closed = False
        self.error = None
        self.records = []
        self.accepted = 0
        self.writer = writer or self._write
        self.thread = threading.Thread(target=self._run, name='inference-archive', daemon=True)
        self.thread.start()

    def _write(self, name, payload):
        destination = self.directory / (name + '.npz')
        temporary = destination.with_suffix('.npz.partial')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **payload)
        temporary.replace(destination)

    def check(self):
        with self.lock:
            if self.error:
                raise ContractError('archive failed: ' + self.error)

    def submit(self, name, payload):
        if not name or Path(name).name != name:
            raise ContractError('invalid archive name')
        # Detached copies prevent producer/consumer races; no GPU tensors here.
        started = time.monotonic()
        owned = {k: np.array(v, copy=True) for k, v in payload.items()}
        with self.lock:
            if self.closed or self.error:
                raise ContractError('archive closed/failed: ' + str(self.error))
            try:
                self.queue.put_nowait((name, owned, time.monotonic()))
            except queue.Full as exc:
                raise ContractError('archive queue full; refusing unrecorded execution') from exc
            self.accepted += 1
        return time.monotonic() - started

    def _run(self):
        while True:
            try:
                name, payload, enqueued = self.queue.get(timeout=.05)
            except queue.Empty:
                with self.lock:
                    if self.closed and self.queue.empty():
                        return
                continue
            started = time.monotonic()
            try:
                self.writer(name, payload)
                self.records.append({'name': name, 'queue_wall_sec': started-enqueued,
                                     'write_wall_sec': time.monotonic()-started})
            except Exception as exc:
                with self.lock:
                    self.error = repr(exc)
                return
            finally:
                self.queue.task_done()

    def close(self, timeout=10.):
        with self.lock:
            self.closed = True
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise ContractError('archive drain timed out; files may be incomplete')
        self.check()
        if len(self.records) != self.accepted:
            raise ContractError('archive incomplete')
        return list(self.records)


class ArchivedAdapter:
    def __init__(self, adapter, archive):
        self.adapter, self.archive = adapter, archive
        self.policy = adapter.policy
        self.timings = []

    def warmup_predict(self, observation, sequence, period):
        return self.adapter.predict(observation, sequence, period)

    def predict(self, observation, sequence, period):
        started = time.monotonic()
        result = self.adapter.predict(observation, sequence, period)
        predicted = time.monotonic()
        payload = {k: v.detach().cpu().numpy() for k, v in observation.payload.items()}
        queued = self.archive.submit(f'chunk_{sequence:03d}', {
            **payload, 'raw_action': np.asarray(result.actions),
            'sensor_names': np.asarray(list(observation.stamps)),
            'sensor_stamps': np.asarray(list(observation.stamps.values())),
            'observed_at': result.observed_at, 'prediction_wall_sec': predicted-started})
        self.timings.append({'chunk': sequence, 'prediction_wall_sec': predicted-started,
                             'archive_enqueue_wall_sec': queued,
                             'result_worker_wall_sec': time.monotonic()-started})
        return result
