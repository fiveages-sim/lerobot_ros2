"""Opt-in candidate validation before ANY command of a new prefix is sent."""
import math
from .contracts import ContractError, finite
from .transport import decode_action


def distance(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a[:3], b[:3])))


def angle(a, b):
    # decode_action normalizes quaternions. q and -q have identical rotation.
    return math.degrees(2*math.acos(min(1., abs(sum(x*y for x, y in zip(a[3:], b[3:]))))))


def interpolate_pose(a, b, u):
    q, r = list(a[3:]), list(b[3:])
    dot = sum(x*y for x, y in zip(q, r))
    if dot < 0:
        r, dot = [-x for x in r], -dot
    theta = math.acos(min(1., dot))
    if theta < 1e-6:
        v = [(1-u)*x+u*y for x, y in zip(q, r)]
    else:
        v = [(math.sin((1-u)*theta)*x+math.sin(u*theta)*y)/math.sin(theta) for x, y in zip(q, r)]
    norm = math.sqrt(sum(x*x for x in v))
    return [(1-u)*x+u*y for x, y in zip(a[:3], b[:3])] + [x/norm for x in v]


class ContinuityGuard:
    """Validate steps/speeds; report time-aligned old-plan disagreement.

    Dwell execution holds the last command during inference. Check the boundary
    using the nominal period, so a long pause cannot excuse a large jump.
    Previous UNEXECUTED future is only a diagnostic counterfactual, extrapolated
    from the actual last publication time; never silently replay or blend it.
    """
    def __init__(self, profile):
        self.profile = profile
        self.config = profile['continuity']
        fields = {'max_position_step_m', 'max_rotation_step_deg',
                  'max_linear_speed_m_s', 'max_angular_speed_deg_s', 'overlap_samples'}
        if set(self.config) != fields:
            raise ContractError('continuity requires explicit step/speed limits and overlap_samples')
        for key in fields-{'overlap_samples'}:
            if finite(self.config[key], key) <= 0:
                raise ContractError('non-positive continuity limit ' + key)
        if not isinstance(self.config['overlap_samples'], int) or not 0 <= self.config['overlap_samples'] <= 100:
            raise ContractError('invalid overlap_samples')
        self.previous = None
        self.last = None
        self.events = []

    def published(self, command):
        self.last = command

    def check(self, chunk, steps, now):
        prefix = chunk.prefix(steps)
        event = {'chunk': chunk.sequence, 'sim': now, 'observed_at': chunk.observed_at,
                 'accepted': False, 'boundary': [], 'inside_max': {}, 'overlap': [], 'violations': []}
        self.events.append(event)
        try:
            decoded = [decode_action(self.profile, a) for a in prefix.actions]
        except ContractError as exc:
            event['validation_error'] = str(exc)
            raise
        pairs = []
        if self.last:
            pairs.append(('boundary', 0, decode_action(self.profile, self.last.values), decoded[0]))
            event['boundary_elapsed_sim'] = now-self.last.sim_time
        pairs += [('inside', i, decoded[i-1], decoded[i]) for i in range(1, steps)]
        for kind, index, before, after in pairs:
            for (arm, a, ga), (_, b, gb) in zip(before, after):
                metrics = {'position_m': distance(a, b), 'rotation_deg': angle(a, b)}
                metrics['linear_speed_m_s'] = metrics['position_m']/chunk.period
                metrics['angular_speed_deg_s'] = metrics['rotation_deg']/chunk.period
                if kind == 'boundary':
                    event['boundary'].append({'arm': arm['name'], **metrics, 'gripper_changed': ga != gb})
                else:
                    maxima = event['inside_max'].setdefault(arm['name'], {})
                    for k, v in metrics.items():
                        maxima[k] = max(maxima.get(k, 0.), v)
                for metric, limit in [('position_m', 'max_position_step_m'), ('rotation_deg', 'max_rotation_step_deg'),
                                      ('linear_speed_m_s', 'max_linear_speed_m_s'), ('angular_speed_deg_s', 'max_angular_speed_deg_s')]:
                    if metrics[metric] > self.config[limit]+1e-9:
                        event['violations'].append({'kind': kind, 'index': index, 'arm': arm['name'],
                                                    'metric': metric, 'value': metrics[metric], 'limit': self.config[limit]})
        if self.previous and self.last:
            for i in range(min(steps, self.config['overlap_samples'])):
                target_time = now+i*chunk.period
                old_index = self.last.index+(target_time-self.last.sim_time)/self.previous.period
                lo = math.floor(old_index)
                if lo < 0 or old_index > len(self.previous.actions)-1:
                    continue
                hi = min(lo+1, len(self.previous.actions)-1)
                try:
                    old_a = decode_action(self.profile, self.previous.actions[lo])
                    old_b = decode_action(self.profile, self.previous.actions[hi])
                except ContractError as exc:
                    event['overlap'].append({'new_index': i, 'sim': target_time,
                                             'old_index': old_index, 'unavailable': str(exc)})
                    continue  # An unused old prediction is diagnostic, not a command.
                for (arm, a, _), (_, b, _), (_, candidate, _) in zip(old_a, old_b, decoded[i]):
                    old = interpolate_pose(a, b, old_index-lo)
                    event['overlap'].append({'arm': arm['name'], 'new_index': i, 'sim': target_time,
                                             'old_index': old_index, 'position_m': distance(old, candidate),
                                             'rotation_deg': angle(old, candidate)})
        if event['violations']:
            v = event['violations'][0]
            raise ContractError(f'continuity rejected chunk {chunk.sequence}: {v}')
        event['accepted'] = True
        self.previous = chunk
