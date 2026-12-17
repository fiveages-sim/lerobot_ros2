"""Explicit recorded/synthetic command source for execution-chain acceptance.

This is neither a learned policy nor SDG's replay feature. Live observations
still exercise the same acquisition/archive/session/transport pipeline.
"""
from types import SimpleNamespace
import numpy as np
from .contracts import Chunk, ContractError
from .transport import decode_action


class ReferenceAdapter:
    def __init__(self, path, profile, execute_steps, horizon=100):
        with np.load(path, allow_pickle=False) as data:
            if data['action_names'].tolist() != profile['action_names']:
                raise ContractError('reference action names differ')
            if abs(float(data['period'])-profile['period']) > 1e-9:
                raise ContractError('reference period differs; no implicit resampling')
            self.actions = np.array(data['actions'], dtype=float)
            self.source = str(data['source'])
        if self.actions.ndim != 2 or not len(self.actions):
            raise ContractError('reference must be a nonempty action matrix')
        for row in self.actions:
            decode_action(profile, row)
        self.steps = execute_steps
        self.policy = SimpleNamespace(config=SimpleNamespace(type='reference', chunk_size=horizon))

    def predict(self, observation, sequence, period):
        start = sequence*self.steps
        if start >= len(self.actions):
            raise ContractError('reference exhausted')
        rows = self.actions[start:start+self.policy.config.chunk_size]
        # Explicit terminal hold to fill the final prefix; reported by the CLI.
        if len(rows) < self.policy.config.chunk_size:
            rows = np.concatenate([rows, np.repeat(rows[-1:], self.policy.config.chunk_size-len(rows), axis=0)])
        return Chunk(sequence, observation.sequence, observation.sim_time, period,
                     tuple(tuple(row) for row in rows), 'reference')
