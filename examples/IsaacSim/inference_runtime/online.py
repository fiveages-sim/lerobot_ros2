"""Bounded ACT online smoke test with live SDG RGB/state and ROS EE transport.

Preparation is a separate process. This executor never publishes FSM/mode.
Stops by pausing the simulation on completion or failure, not by changing FSM.
"""
import argparse,json,time,math
from pathlib import Path
from collections import OrderedDict,Counter
import numpy as np
from .contracts import Observation,ContractError
from .models import load_adapter
from .session import RuntimeSession
from .transport import RosEETransport,ordered_state,validate_dataset_contract,decode_action
from .archive import AsyncArchive,ArchivedAdapter
from .continuity import ContinuityGuard


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint',type=Path)
    source.add_argument('--reference-actions',type=Path,help='Explicit execution benchmark NPZ; not policy or SDG replay')
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--chunks',type=int,default=3)
    p.add_argument('--execute-steps',type=int,default=20)
    p.add_argument('--device',default='cuda')
    p.add_argument('--wall-timeout',type=float,default=90.)
    p.add_argument('--stop-file',type=Path,help='Optional external observer stop request; never a success label')
    args=p.parse_args()
    if args.chunks<1 or args.execute_steps<1:p.error('positive chunk/step limits required')
    if args.stop_file and args.stop_file.exists():p.error('stop file already exists; use a fresh run path')
    args.out.mkdir(parents=True,exist_ok=False)
    profile=json.loads(args.profile.read_text());info=json.loads((args.dataset/'meta/info.json').read_text())
    if profile.get('timed_reference', {}).get('enabled', False):
        raise ContractError('This entry supports only the standard Pose transport')
    handoff=profile.get('observation_handoff',{})
    validate_dataset_contract(profile,info)
    (args.out/'profile.json').write_text(json.dumps(profile,indent=2))
    import torch
    torch.set_num_threads(4)
    if args.reference_actions:
        from .reference import ReferenceAdapter
        adapter=ReferenceAdapter(args.reference_actions,profile,args.execute_steps)
        if args.chunks!=math.ceil(len(adapter.actions)/args.execute_steps):p.error('reference chunks must cover the sequence exactly (terminal hold allowed)')
    else:
        adapter=load_adapter(args.checkpoint,args.device)
        if adapter.policy.config.type!='act':raise ContractError('This bounded live runner currently supports ACT only')
    if args.execute_steps>adapter.policy.config.chunk_size:raise ContractError('execution exceeds model horizon')
    continuity=ContinuityGuard(profile) if 'continuity' in profile else None
    archive_config=profile.get('diagnostic_archive',{})
    archive=AsyncArchive(args.out,capacity=archive_config.get('queue_capacity',2))
    logged_adapter=ArchivedAdapter(adapter,archive)
    import rclpy
    from rclpy.qos import qos_profile_sensor_data,QoSProfile,DurabilityPolicy
    from sensor_msgs.msg import JointState,Image
    from geometry_msgs.msg import PoseStamped,Pose
    from std_msgs.msg import Int32,String,Float64
    from rosgraph_msgs.msg import Clock
    from arms_ros2_control_msgs.msg import WbcCurrentState
    from rosidl_runtime_py.convert import message_to_ordereddict
    from simulation_interfaces.srv import SetSimulationState
    from simulation_interfaces.msg import SimulationState
    rclpy.init();node=rclpy.create_node('bounded_policy_online');subscriptions=[];latest={};received={};counts=Counter();frames=OrderedDict();command_log=[];last_applied={};runtime_active=False;fault=None;session=None
    started=time.monotonic();clock=0.;clock_wall=0.;bad_since=None;observation_sequence=0;last_snapshot=-1
    frame_timings={};frame_arrivals={};observation_records=[]
    events=(args.out/'ros_events.jsonl').open('w');commands=(args.out/'commands.jsonl').open('w')
    def stamp(m):return m.header.stamp.sec*1_000_000_000+m.header.stamp.nanosec
    def remember(topic,m):
        nonlocal fault,clock,clock_wall
        wall=time.monotonic();received[topic]=wall;counts[topic]+=1
        if topic=='/clock':clock=m.clock.sec+m.clock.nanosec*1e-9;clock_wall=wall;return
        value=message_to_ordereddict(m);latest[topic]=value
        events.write(json.dumps({'wall':wall-started,'sim':clock,'topic':topic,'value':value})+'\n')
        if runtime_active and topic in ['/fsm_command','/mode_command']:fault='FSM/mode command observed during policy execution'
    def sensor(key,m):
        nonlocal fault
        try:
            t=stamp(m)
            if key=='observation.state':value=ordered_state(dict(zip(m.name,m.position)),profile['state_names'])
            else:
                expected=profile['cameras'][key]['training_hwc']
                if m.encoding!='rgb8' or [m.height,m.width,3]!=expected or m.step!=m.width*3:
                    raise ContractError('live camera shape/encoding mismatch '+key)
                value=np.frombuffer(m.data,dtype=np.uint8).reshape(m.height,m.width,3).copy()
            frames.setdefault(t,{})[key]=value
            frame_arrivals.setdefault(t,{})[key]=time.monotonic()-started
            # Arrival across topics may be out of order; retain newest timestamps.
            while len(frames)>8:
                old=min(frames);del frames[old];frame_arrivals.pop(old,None);frame_timings.pop(old,None)
            counts[key]+=1
        except Exception as exc:fault=str(exc)
    def timing(m):
        nonlocal fault
        try:
            value=json.loads(m.data)
            if value.get('schema_version')!=1 or value.get('timestamp_basis')!='render_product_simulation_time':
                raise ContractError('unsupported observation timing metadata')
            t=value['sample_ns']
            sources=value['source_stamps']
            if not set(profile['required_observations']).issubset(sources) or not all(math.isfinite(v) for v in sources.values()):
                raise ContractError('invalid observation source timestamps')
            if abs(value['sampled_at']-t*1e-9)>1e-6 or any(v>value['sampled_at']+1e-6 for v in sources.values()):
                raise ContractError('inconsistent observation timing metadata')
            frame_timings[t]=value
            while len(frame_timings)>8:del frame_timings[min(frame_timings)]
            counts['observation.timing']+=1
        except Exception as exc:fault=str(exc)
    if handoff.get('timing_topic'):
        subscriptions.append(node.create_subscription(String,handoff['timing_topic'],timing,qos_profile_sensor_data))
    subscriptions.append(node.create_subscription(JointState,profile['joint_state_topic'],lambda m:sensor('observation.state',m),qos_profile_sensor_data))
    for key,camera in profile['cameras'].items():subscriptions.append(node.create_subscription(Image,camera['topic'],lambda m,k=key:sensor(k,m),qos_profile_sensor_data))
    topics=[('/clock',Clock),('/fsm_state',Int32),('/ocs2_wbc_controller/current_state',WbcCurrentState),('/fsm_command',Int32),('/mode_command',String)]
    for arm in profile['arms']:
        side=arm['name'];topics.extend([(f'/{side}_current_pose',PoseStamped),(f'/{side}_current_target',PoseStamped),(arm['pose_topic'],Pose),(arm['gripper_topic'],Float64)])
    for topic,T in topics:
        qos=QoSProfile(depth=10,durability=DurabilityPolicy.TRANSIENT_LOCAL) if topic in ['/fsm_state','/ocs2_wbc_controller/current_state'] else 50
        subscriptions.append(node.create_subscription(T,topic,lambda m,k=topic:remember(k,m),qos))
    def spin(dt):
        until=time.monotonic()+dt
        while time.monotonic()<until:rclpy.spin_once(node,timeout_sec=.002)
    def guard(sim):
        nonlocal bad_since
        archive.check()
        if fault:raise ContractError(fault)
        now=time.monotonic()
        if now-clock_wall>1:raise ContractError('simulation clock heartbeat stale')
        state=latest.get('/ocs2_wbc_controller/current_state',{})
        for key,expected in profile['required_modes'].items():
            value=latest.get('/fsm_state',{}).get('data') if key=='fsm' else state.get(key)
            if value!=expected:raise ContractError(f'mode mismatch {key}: {value} != {expected}')
        errors=[]
        for arm in profile['arms']:
            topic='/'+arm['name']+'_current_pose'
            if now-received.get(topic,0)>.5:raise ContractError('stale EE feedback '+topic)
            msg=latest[topic]
            if msg['header']['frame_id']!=profile['frame']:raise ContractError('EE frame mismatch')
            if arm['name'] in last_applied:
                errors.append(np.linalg.norm(np.array([msg['pose']['position'][k] for k in 'xyz'])-last_applied[arm['name']][:3]))
        if errors and max(errors)>profile['max_tracking_error']:
            bad_since=now if bad_since is None else bad_since
            if now-bad_since>1:raise ContractError('sustained EE tracking error')
        else:bad_since=None
    def current_observation():
        nonlocal observation_sequence,last_snapshot
        candidates=[t for t,f in frames.items() if set(profile['required_observations']).issubset(f) and t*1e-9<=clock+1e-6]
        if handoff.get('timing_topic'):candidates=[t for t in candidates if t in frame_timings]
        if session is not None and session.observation_floor is not None:
            candidates=[t for t in candidates if min(frame_timings[t]['source_stamps'].values()) >= session.observation_floor-1e-8] if handoff.get('timing_topic') else [t for t in candidates if t*1e-9>=session.observation_floor-1e-8]
        if not candidates:return None
        t=max(candidates)
        if t<=last_snapshot:return None
        data=frames[t];payload={}
        for key,value in data.items():
            if key=='observation.state':payload[key]=torch.tensor(value,dtype=torch.float32).unsqueeze(0)
            else:payload[key]=torch.from_numpy(value).permute(2,0,1).float().div(255).unsqueeze(0)
        observation_sequence+=1;last_snapshot=t
        stamps=frame_timings[t]['source_stamps'] if handoff.get('timing_topic') else {k:t*1e-9 for k in payload}
        observation_records.append({'sequence':observation_sequence,'sample_ns':t,'selected_sim':clock,
                                    'selected_wall':time.monotonic()-started,'source_stamps':stamps,
                                    'arrivals_wall':dict(frame_arrivals[t]),
                                    'observation_floor':session.observation_floor if session else None})
        return Observation(observation_sequence,t*1e-9,payload,stamps)
    def validate_initial(values):
        decoded=decode_action(profile,values)
        if not command_log:
            for arm,pose,grip in decoded:
                actual=latest['/'+arm['name']+'_current_pose']['pose'];xyz=np.array([actual['position'][k] for k in 'xyz']);q=np.array([actual['orientation'][k] for k in 'xyzw']);target=np.asarray(pose[3:]);angle=math.degrees(2*math.acos(float(np.clip(abs(q@target)/np.linalg.norm(q),0,1))))
                if np.linalg.norm(xyz-pose[:3])>profile['max_initial_distance'] or angle>profile['max_initial_angle_deg']:
                    raise ContractError(f'first policy target too far from current {arm["name"]}: xyz={np.linalg.norm(xyz-pose[:3]):.3f} angle={angle:.1f}')
    def publish(command):
        validate_initial(command.values)
        decoded=decode_action(profile,command.values)
        transport.publish(command)
        for arm,pose,grip in decoded:last_applied[arm['name']]=np.array(pose)
        row={'chunk':command.chunk,'index':command.index,'sim':command.sim_time,'wall':time.monotonic()-started,'raw_action':list(command.values),'applied_grippers':[x[2] for x in decoded],'actual':{a['name']:latest['/'+a['name']+'_current_pose'] for a in profile['arms']}}
        command_log.append(row);commands.write(json.dumps(row)+'\n');commands.flush()
    result={'ok':False,'task_success_evaluated':False,'profile':str(args.profile),'checkpoint':str(args.checkpoint) if args.checkpoint else None,'execution_source':'reference' if args.reference_actions else 'policy','max_chunks':args.chunks,'execute_steps':args.execute_steps,
            'time_contract':'complete_prefix_dwell_then_observe; hold_last_target_during_inference; no_skip_no_step_ack'}
    if args.reference_actions:
        result.update(reference_path=str(args.reference_actions),reference_source=adapter.source,reference_steps=len(adapter.actions),terminal_hold_steps=args.chunks*args.execute_steps-len(adapter.actions))
    try:
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            spin(.05)
            try:
                guard(clock);obs=current_observation()
                if obs is not None:
                    obs.snapshot(profile['required_observations'],clock,profile['observation_max_age'],profile['observation_max_skew']);break
            except ContractError:continue
        else:raise ContractError('live observation/mode preflight timed out: '+str(fault))
        # No dataset frame is used for online input; everything below comes from ROS.
        archive.submit('preflight_observation',{k:v.numpy() for k,v in obs.payload.items()})
        transport=RosEETransport(node,profile,guard)
        deadline=time.monotonic()+5
        while time.monotonic()<deadline and any(x.get_subscription_count()==0 for x in [*transport.pose_pubs.values(),*transport.grip_pubs.values()]):spin(.05)
        session=RuntimeSession(logged_adapter,publish,guard,required_observations=profile['required_observations'],period=profile['period'],execute_steps=args.execute_steps,max_age=profile['observation_max_age'],max_skew=profile['observation_max_skew'],max_result_age=profile['max_result_age'],inference_timeout=profile['inference_timeout'],max_chunks=args.chunks,continuity=continuity,
                               fresh_after_dwell=handoff.get('fresh_after_dwell',False),observation_wait_timeout=handoff.get('wait_timeout_sec',2.))
        # Warm the same worker thread without publishing or consuming a live prefix.
        # Guard and ROS pumping remain active; discard all pre-warmup observations.
        runtime_active=True
        if not args.reference_actions and handoff.get('warmup',False):
            warm_started=time.monotonic()
            session.worker.warmup(obs.snapshot(profile['required_observations'],clock,profile['observation_max_age'],profile['observation_max_skew']),profile['period'],warm_started)
            while True:
                spin(.005);guard(clock)
                if session.worker.poll(time.monotonic()) is not None:break
            result['warmup_wall_sec']=time.monotonic()-warm_started
            session.require_observations_after(clock)
        while time.monotonic()-started<args.wall_timeout:
            spin(.005)
            if args.stop_file and args.stop_file.exists():
                result['stop_reason']='external_observer_request'
                result['stop_request']=args.stop_file.read_text()
                break
            if session.executor.idle and session.worker.future is None:
                obs=current_observation()
                if obs is not None:session.observe(obs,clock)
            session.tick(clock,time.monotonic())
            if session.sequence>=args.chunks and session.executor.idle and session.worker.future is None:
                result['stop_reason']='chunk_limit'
                break
        else:raise TimeoutError('bounded online wall deadline')
        spin(.25);guard(clock)
        result['ok']=True
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
        result['stop_reason']='error'
    finally:
        if session:
            result['scheduling_events']=session.executor.events;result['policy_events']=session.events;session.close()
        runtime_active=False
        result.update(command_count=len(command_log),received_counts=dict(counts),runtime_mode_commands=counts['/fsm_command']+counts['/mode_command'],elapsed_wall=time.monotonic()-started)
        client=node.create_client(SetSimulationState,'/set_simulation_state')
        if client.wait_for_service(timeout_sec=3):
            req=SetSimulationState.Request();req.state.state=SimulationState.STATE_PAUSED;future=client.call_async(req);rclpy.spin_until_future_complete(node,future,timeout_sec=5)
            result['simulation_paused']=future.done() and future.result().result.result==1
        if not result.get('simulation_paused'):
            result['ok']=False;result['pause_error']='simulation pause was not confirmed'
        # Drain only AFTER pausing physics. Never compress/wait in policy delivery.
        try:
            result['archive_records']=archive.close(timeout=archive_config.get('drain_timeout_sec',10.))
        except Exception as exc:
            if result['ok']:result['stop_reason']='archive_error'
            result['archive_error']=str(exc);result['ok']=False
        result['prediction_timings']=logged_adapter.timings
        result['observation_records']=observation_records
        result['continuity_events']=continuity.events if continuity else []
        (args.out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));events.close();commands.close();node.destroy_node();rclpy.shutdown()
    return 0 if result['ok'] else 1


if __name__=='__main__':raise SystemExit(main())
