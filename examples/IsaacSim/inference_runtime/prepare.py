"""Independent, task-configured preparation; process exits before policy control."""
import argparse,json,time
from pathlib import Path


def prepare(profile, report):
    import rclpy
    from rclpy.qos import QoSProfile,DurabilityPolicy
    from std_msgs.msg import Int32,String,Float64MultiArray
    from sensor_msgs.msg import JointState
    from geometry_msgs.msg import PoseStamped,Pose
    from arms_ros2_control_msgs.msg import WbcCurrentState
    from rcl_interfaces.srv import GetParameters,SetParameters
    from rcl_interfaces.msg import Parameter,ParameterValue,ParameterType
    from rosidl_runtime_py.convert import message_to_ordereddict
    from simulation_interfaces.srv import SetSimulationState
    from simulation_interfaces.msg import SimulationState
    p=profile['preparation'];rclpy.init();node=rclpy.create_node('policy_independent_prepare');latest={};subs=[];events=[]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({'ok':False,'phase':'preparing'}))
    def spin(dt):
        end=time.monotonic()+dt
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.02)
    def wait(pred,label,timeout=15):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            spin(.05)
            if pred():return
        raise RuntimeError('Preparation timed out: '+label)
    def call(T,topic,req):
        c=node.create_client(T,topic)
        if not c.wait_for_service(timeout_sec=5):raise RuntimeError('Service missing '+topic)
        f=c.call_async(req);rclpy.spin_until_future_complete(node,f,timeout_sec=10)
        if not f.done():raise TimeoutError(topic)
        result=f.result();node.destroy_client(c);return result
    for topic,T in [('/joint_states',JointState),('/fsm_state',Int32),(p['controller']+'/current_state',WbcCurrentState)]+[(f'/{a["name"]}_current_pose',PoseStamped) for a in profile['arms']]:
        qos=QoSProfile(depth=10,durability=DurabilityPolicy.TRANSIENT_LOCAL) if topic.endswith('state') else 10
        subs.append(node.create_subscription(T,topic,lambda m,k=topic:latest.update({k:m}),qos))
    fp=node.create_publisher(Int32,p['fsm_topic'],10);mp=node.create_publisher(String,p['mode_topic'],10);jp=node.create_publisher(Float64MultiArray,p['joint_topic'],10)
    ee={a['name']:node.create_publisher(Pose,a['pose_topic'],10) for a in profile['arms']}
    def fsm(value):
        fp.publish(Int32(data=value));wait(lambda:latest.get('/fsm_state') and latest['/fsm_state'].data==value,'FSM');spin(.2);events.append({'fsm':value})
    def modes():
        for mode in p['modes']:mp.publish(String(data=mode));spin(.12);events.append({'mode':mode})
    try:
        wait(lambda:jp.get_subscription_count()>0 and '/joint_states' in latest and '/fsm_state' in latest,'controllers',30)
        fsm(2);modes()
        req=GetParameters.Request();req.names=['joints'];order=list(call(GetParameters,p['controller']+'/get_parameters',req).values[0].string_array_value)
        if not order:raise RuntimeError('Missing controller joint order')
        req=SetParameters.Request();req.parameters=[Parameter(name='movej_duration',value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE,double_value=float(p['movej_duration'])))];res=call(SetParameters,p['controller']+'/set_parameters',req)
        if not all(x.successful for x in res.results):raise RuntimeError(str(res))
        fsm(4)
        for step in p['joint_steps']:
            msg=latest['/joint_states'];q=dict(zip(msg.name,msg.position));q.update(step['joints'])
            jp.publish(Float64MultiArray(data=[float(q[k]) for k in order]))
            spin(.2)
            def reached():
                msg=latest['/joint_states'];values=dict(zip(msg.name,msg.position))
                return max(abs(values[k]-v) for k,v in step['joints'].items())<step['tolerance']
            wait(reached,step['id'],step['timeout']);events.append({'reached':step['id']});print(step['id'],flush=True)
        fsm(2);modes()
        for side,pub in ee.items():pub.publish(latest['/'+side+'_current_pose'].pose)
        spin(.2);fsm(3);modes();spin(.3)
        state=message_to_ordereddict(latest[p['controller']+'/current_state'])
        for k,v in profile['required_modes'].items():
            actual=latest['/fsm_state'].data if k=='fsm' else state[k]
            if actual!=v:raise RuntimeError(f'Preparation mismatch {k}: {actual} != {v}')
        report.write_text(json.dumps({'ok':True,'events':events,'state':state,'fsm':latest['/fsm_state'].data,'next':'this process exits; policy executor cannot publish FSM/mode'},indent=2))
    except Exception as exc:
        failure={'ok':False,'error':str(exc),'events':events}
        try:
            req=SetSimulationState.Request();req.state.state=SimulationState.STATE_PAUSED
            failure['simulation_paused']=call(SetSimulationState,'/set_simulation_state',req).result.result==1
        except Exception as pause_error:
            failure['pause_error']=str(pause_error)
        report.write_text(json.dumps(failure,indent=2))
        raise
    finally:node.destroy_node();rclpy.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',required=True,type=Path);p.add_argument('--report',required=True,type=Path);a=p.parse_args();prepare(json.loads(a.profile.read_text()),a.report)


if __name__=='__main__':main()
