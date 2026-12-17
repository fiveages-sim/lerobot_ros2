"""LeRobot 0.5.1 adapters. Tensor imports are optional outside model execution.

ACT returns its full predicted chunk; execution horizon belongs to the scheduler.
Diffusion owns a regularly sampled observation history and uses the checkpoint's
current-aligned generate_actions output, not ACT's single-observation contract.
"""
from .contracts import Chunk, ContractError


def _normalized(pre, observation):
    batch = pre(dict(observation.payload))
    if batch.pop('action', None) is not None:
        raise ContractError('future action labels are forbidden at inference')
    return batch


def _chunk(output, post, observation, sequence, period, kind):
    import torch
    output = post(output)
    if output.ndim != 3 or output.shape[0] != 1 or not torch.isfinite(output).all():
        raise ContractError('expected finite (1, horizon, action_dim) prediction')
    return Chunk(sequence, observation.sequence, observation.sim_time, period,
                 tuple(tuple(row) for row in output.detach().cpu()[0].tolist()), kind)


class ACTAdapter:
    def __init__(self, policy, pre, post):
        if policy.config.type != 'act':
            raise ContractError('ACT adapter requires ACT checkpoint')
        if getattr(policy.config, 'temporal_ensemble_coeff', None) is not None:
            raise ContractError('temporal ensemble requires a separate rotation-aware contract')
        self.policy, self.pre, self.post = policy.eval(), pre, post

    def reset(self):
        self.policy.reset()

    def predict(self, observation, sequence, period):
        import torch
        with torch.inference_mode():
            batch = _normalized(self.pre, observation)
            return _chunk(self.policy.predict_action_chunk(batch), self.post,
                          observation, sequence, period, 'act')


class DiffusionAdapter:
    """Caller supplies chronological observations, including during execution.

    Pass a tuple of n_obs_steps snapshots to predict. History is explicit: no
    hidden action deque, no repetition of the first image, no sampling once per
    chunk and pretending those are adjacent frames. Current LeRobot's generator
    already slices [n_obs_steps-1:n_obs_steps-1+n_action_steps]; never slice twice.
    RTC/flow matching and inpainting are not implemented by this adapter.
    """
    def __init__(self, policy, pre, post):
        if policy.config.type != 'diffusion':
            raise ContractError('diffusion adapter requires diffusion checkpoint')
        self.policy, self.pre, self.post = policy.eval(), pre, post

    def reset(self):
        self.policy.reset()

    def predict(self, observations, sequence, period):
        import torch
        cfg = self.policy.config
        if len(observations) != cfg.n_obs_steps:
            raise ContractError('diffusion requires complete observation history')
        for a, b in zip(observations, observations[1:]):
            if b.sequence <= a.sequence or abs((b.sim_time-a.sim_time)-period) > period*.25:
                raise ContractError('diffusion history cadence/order mismatch')
        if cfg.n_action_steps > cfg.horizon-cfg.n_obs_steps+1:
            raise ContractError('diffusion action horizon exceeds current-aligned future')
        with torch.inference_mode():
            normalized = [_normalized(self.pre, o) for o in observations]
            keys = ['observation.state']
            if cfg.env_state_feature:
                keys.append('observation.environment_state')
            batch = {k: torch.stack([b[k] for b in normalized], dim=1) for k in keys}
            if cfg.image_features:
                batch['observation.images'] = torch.stack([
                    torch.stack([b[k] for k in cfg.image_features], dim=1) for b in normalized
                ], dim=1)  # B, observation_steps, cameras, C, H, W
            actions = self.policy.diffusion.generate_actions(batch)
            return _chunk(actions, self.post, observations[-1], sequence, period, 'diffusion')


def load_adapter(checkpoint, device='cpu'):
    """Strict loading: processor failures propagate; no fallback normalization."""
    import json
    from pathlib import Path
    from lerobot.policies.factory import make_pre_post_processors
    path = Path(checkpoint)
    kind = json.loads((path/'config.json').read_text())['type']
    if kind == 'act':
        from lerobot.policies.act.modeling_act import ACTPolicy as Policy
        Adapter = ACTAdapter
    elif kind == 'diffusion':
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy as Policy
        Adapter = DiffusionAdapter
    else:
        raise ContractError(f'no adapter registered for {kind}')
    policy = Policy.from_pretrained(path, local_files_only=True).to(device)
    policy.config.device = device
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(path),
                                       preprocessor_overrides={'device_processor': {'device': device}},
                                       postprocessor_overrides={'device_processor': {'device': 'cpu'}})
    return Adapter(policy, pre, post)
