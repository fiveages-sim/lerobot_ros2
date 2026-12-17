"""Configuration-driven EE serialization. No FSM or mode publishers."""
import math
from .contracts import ContractError, finite


def validate_profile(profile):
    if profile.get('version') != 1 or profile.get('action_semantics') != 'absolute_ee_xyzw_gripper':
        raise ContractError('unsupported action contract')
    if not profile.get('frame') or profile['frame'] != profile.get('controller_frame'):
        raise ContractError('transform must be explicit upstream; no guessed/repeated transform')
    if finite(profile['period'], 'profile period') <= 0:
        raise ContractError('non-positive profile period')
    if not profile.get('state_names') or len(set(profile['state_names'])) != len(profile['state_names']):
        raise ContractError('missing/duplicate state names')
    names = profile.get('action_names', [])
    if not names or len(set(names)) != len(names):
        raise ContractError('missing/duplicate action names')
    used, topics = [], []
    for arm in profile.get('arms', []):
        indices = arm['pose_indices']
        if len(indices) != 7:
            raise ContractError('each EE requires xyz + xyzw')
        used += indices + [arm['gripper_index']]
        topics += [arm['pose_topic'], arm['gripper_topic']]
    if sorted(used) != list(range(len(names))) or len(set(topics)) != len(topics):
        raise ContractError('every action dimension must map exactly once; topics must be distinct')
    if not profile.get('required_observations') or not profile.get('required_modes'):
        raise ContractError('explicit observation and mode requirements required')
    lo, hi = profile.get('quaternion_norm_range', [.8, 1.2])
    if not 0 < finite(lo, 'quaternion lower bound') <= finite(hi, 'quaternion upper bound'):
        raise ContractError('invalid quaternion norm bounds')
    for arm in profile['arms']:
        bounds = arm.get('position_bounds')
        if bounds is not None:
            if len(bounds) != 3 or any(len(b) != 2 for b in bounds):
                raise ContractError('workspace bounds require three [min, max] pairs')
            if any(finite(b[0], 'lower bound') > finite(b[1], 'upper bound') for b in bounds):
                raise ContractError('reversed workspace bounds')
    return profile


def ordered_state(state_by_name, names):
    """Reject absent joints rather than silently inserting zero."""
    try:
        return tuple(finite(float(state_by_name[n]), n) for n in names)
    except KeyError as exc:
        raise ContractError(f'missing joint {exc.args[0]}') from exc


def validate_dataset_contract(profile, info):
    """Check recorded feature identity, not just equal tensor dimensions.

    Dataset metadata does not prove frame provenance or live camera geometry;
    those still require export-contract and online inspection.
    """
    validate_profile(profile)
    features = info['features']
    for feature, field in [('action', 'action_names'), ('observation.state', 'state_names')]:
        if features[feature].get('names') != profile[field]:
            raise ContractError(f'dataset feature order differs: {feature}')
    fps = finite(info['fps'], 'dataset fps')
    if fps <= 0 or abs(1/fps-profile['period']) > 1e-9:
        raise ContractError('dataset and execution periods differ')
    for key in profile['required_observations']:
        if key not in features:
            raise ContractError(f'dataset lacks {key}')
    for key, camera in profile['cameras'].items():
        # LeRobot load_info converts JSON lists to tuples without changing HWC.
        if tuple(features.get(key, {}).get('shape', ())) != tuple(camera['training_hwc']):
            raise ContractError(f'dataset camera geometry differs: {key}')


def decode_action(profile, values):
    if len(values) != len(profile['action_names']):
        raise ContractError('action dimension mismatch')
    for v in values:
        finite(v, 'action')
    commands = []
    for arm in profile['arms']:
        pose = [values[i] for i in arm['pose_indices']]
        norm = math.sqrt(sum(v*v for v in pose[3:]))
        # Fail on implausible norm before normalization. This is not a repair for
        # sign-cancelling labels or a guarantee of correct orientation.
        lo, hi = profile.get('quaternion_norm_range', [.8, 1.2])
        if not lo <= norm <= hi or norm <= 0:
            raise ContractError('predicted quaternion norm outside configured range')
        pose[3:] = [v/norm for v in pose[3:]]
        grip = values[arm['gripper_index']]
        mapping = arm.get('gripper_policy', {'mode': 'continuous'})
        if mapping['mode'] == 'binary_threshold':
            grip = float(grip >= finite(mapping['threshold'], 'gripper threshold'))
        elif mapping['mode'] != 'continuous':
            raise ContractError('unknown configured gripper policy mapping')
        if not 0 <= grip <= 1:
            raise ContractError('gripper outside [0,1]; no implicit threshold/clamp')
        bounds = arm.get('position_bounds')
        if bounds and any(not low <= v <= high for v, (low, high) in zip(pose[:3], bounds)):
            raise ContractError('EE target outside configured workspace')
        commands.append((arm, pose, grip))
    return commands


class RosEETransport:
    """Opt-in primitive used by the bounded online CLI. Caller owns subscriptions and guard.

    guard(sim_time) must check freshness, fixed modes, frame and controller state.
    Pose transport publishes arms sequentially; this is NOT atomic acceptance.
    A successful publish call is not an acknowledgement. There is intentionally
    no supports_acknowledged_step attribute and no FSM/mode mutation API.
    """
    def __init__(self, node, profile, guard):
        self.profile = validate_profile(profile)
        if not profile.get('online_ready', False):
            raise ContractError('profile remains a template; live preflight has not been verified')
        from geometry_msgs.msg import Pose
        from std_msgs.msg import Float64
        self.guard, self.Pose, self.Float64 = guard, Pose, Float64
        self.pose_pubs = {a['pose_topic']: node.create_publisher(Pose, a['pose_topic'], 10) for a in profile['arms']}
        self.grip_pubs = {a['gripper_topic']: node.create_publisher(Float64, a['gripper_topic'], 10) for a in profile['arms']}
        self.last_grips = {}

    def publish(self, command):
        self.guard(command.sim_time)
        decoded = decode_action(self.profile, command.values)  # validate ALL before sending ANY
        if any(p.get_subscription_count() == 0 for p in [*self.pose_pubs.values(), *self.grip_pubs.values()]):
            raise ContractError('missing EE/gripper subscriber')
        for arm, pose, grip in decoded:
            msg = self.Pose()
            msg.position.x, msg.position.y, msg.position.z = pose[:3]
            msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = pose[3:]
            self.pose_pubs[arm['pose_topic']].publish(msg)
            topic = arm['gripper_topic']
            if self.last_grips.get(topic) != grip:
                self.grip_pubs[topic].publish(self.Float64(data=grip))
                self.last_grips[topic] = grip
