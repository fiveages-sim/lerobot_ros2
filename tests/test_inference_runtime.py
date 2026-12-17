"""Failure-oriented tests; no running simulator/ROS required."""
import json,sys,unittest,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/IsaacSim'))
from inference_runtime.contracts import Chunk,Observation,ContractError,future_prefix
from inference_runtime.execution import DwellExecutor,StepReceipt,run_lockstep
from inference_runtime.transport import validate_profile,decode_action,ordered_state
from inference_runtime.worker import PolicyWorker


def chunk(n=3,seq=0):return Chunk(seq,0,0,.05,tuple((float(i),) for i in range(n)),'test')


class SchedulingTests(unittest.TestCase):
    def test_late_tick_never_bursts_or_skips(self):
        sent=[];e=DwellExecutor(sent.append,lambda _:None);e.offer(chunk())
        for s in [0,.01,.5,.5,.51,.55,.60]:e.tick(s,s)
        self.assertEqual([x.index for x in sent],[0,1,2]);self.assertEqual([x.sim_time for x in sent],[0,.5,.55]);self.assertTrue(e.idle)

    def test_final_action_must_dwell(self):
        e=DwellExecutor(lambda _:None,lambda _:None);e.offer(chunk(1));e.tick(0,0);self.assertFalse(e.idle);e.tick(.05,.05);self.assertTrue(e.idle)

    def test_clock_reset_fails_closed(self):
        e=DwellExecutor(lambda _:None,lambda _:None);e.offer(chunk());e.tick(2,2)
        with self.assertRaises(ContractError):e.tick(1,3)
        with self.assertRaises(ContractError):e.tick(3,4)

    def test_paused_clock_no_extra_commands_and_watchdog(self):
        sent=[];e=DwellExecutor(sent.append,lambda _:None,stall_timeout=1);e.offer(chunk());e.tick(0,0);e.tick(0,.9)
        self.assertEqual(len(sent),1)
        with self.assertRaises(ContractError):e.tick(0,1.1)

    def test_pending_chunk_not_overwritten(self):
        e=DwellExecutor(lambda _:None,lambda _:None);e.offer(chunk())
        with self.assertRaises(ContractError):e.offer(chunk(seq=1))

    def test_failed_publish_never_advances(self):
        def fail(_):raise RuntimeError('transport disconnected')
        e=DwellExecutor(fail,lambda _:None);e.offer(chunk())
        with self.assertRaises(RuntimeError):e.tick(0,0)
        self.assertEqual(e.index,0)

    def test_stale_guard_prevents_publish(self):
        sent=[]
        def stale(_):raise ContractError('stale state')
        e=DwellExecutor(sent.append,stale);e.offer(chunk())
        with self.assertRaises(ContractError):e.tick(0,0)
        self.assertFalse(sent)

    def test_underflow_has_no_zero_or_repeated_action(self):
        sent=[];e=DwellExecutor(sent.append,lambda _:None);e.tick(0,0);self.assertFalse(sent)

    def test_expired_prefix_is_explicit(self):
        count,remaining=future_prefix(chunk(4),.11);self.assertEqual(count,3);self.assertEqual(remaining,((3.,),))
        self.assertEqual(future_prefix(chunk(4),.05)[0],1)

    def test_plain_publisher_cannot_claim_lockstep(self):
        with self.assertRaises(ContractError):run_lockstep(chunk(),object(),0)

    def test_lockstep_requires_matching_ack_and_time(self):
        class Backend:
            supports_acknowledged_step=True
            def apply_and_step(self,cmd,dt):return StepReceipt(cmd.chunk,cmd.index,True,cmd.sim_time+dt)
        self.assertEqual(len(run_lockstep(chunk(),Backend(),0)),3)
        class Bad(Backend):
            def apply_and_step(self,cmd,dt):return StepReceipt(cmd.chunk,cmd.index+1,True,cmd.sim_time+dt)
        with self.assertRaises(ContractError):run_lockstep(chunk(),Bad(),0)
        class WrongTime(Backend):
            def apply_and_step(self,cmd,dt):return StepReceipt(cmd.chunk,cmd.index,True,cmd.sim_time)
        with self.assertRaises(ContractError):run_lockstep(chunk(),WrongTime(),0)


class ContractTests(unittest.TestCase):
    def test_nan_action_rejected(self):
        with self.assertRaises(ContractError):Chunk(0,0,0,.05,((float('nan'),),),'test')

    def test_observation_snapshot_and_staleness(self):
        obs=Observation(1,1,{'state':[2],'camera':[3]},{'state':1,'camera':.98})
        snap=obs.snapshot(['state','camera'],1.05,.1,.03);obs.payload['state'][0]=9
        self.assertEqual(snap.payload['state'],[2])
        for required,now,skew in [(['missing'],1.05,.03),(['state','camera'],1.2,.03),(['state','camera'],1.05,.01)]:
            with self.assertRaises(ContractError):obs.snapshot(required,now,.1,skew)

    def test_missing_joint_is_not_zero(self):
        with self.assertRaises(ContractError):ordered_state({'a':1},['a','b'])
        self.assertEqual(ordered_state({'b':2,'a':1},['a','b']),(1,2))

    def test_profiles_and_quaternion_gripper_contract(self):
        for path in (Path(__file__).resolve().parents[1]/'examples/IsaacSim/inference_runtime/profiles').glob('*.json'):
            p=validate_profile(json.loads(path.read_text()));a=[0.]*16;a[6]=a[13]=1;a[14]=a[15]=1
            self.assertEqual(len(decode_action(p,a)),2)
            a[6]=0
            with self.assertRaises(ContractError):decode_action(p,a)
            a[6]=1;a[14]=1.1
            with self.assertRaises(ContractError):decode_action(p,a)
            with self.assertRaises(ContractError):validate_profile({**p,'controller_frame':'other'})


class WorkerTests(unittest.TestCase):
    def test_single_flight_and_expired_result_rejected(self):
        gate=threading.Event()
        class Adapter:
            def predict(self,*args):gate.wait(2);return chunk()
        w=PolicyWorker(Adapter(),timeout=.1)
        try:
            w.submit(None,0,.05,0)
            with self.assertRaises(ContractError):w.submit(None,1,.05,0)
            self.assertIsNone(w.poll(.05))
            with self.assertRaises(TimeoutError):w.poll(.2)
            gate.set()
            with self.assertRaises(ContractError):w.poll(.3)
        finally:gate.set();w.close()



class SessionTests(unittest.TestCase):
    def test_post_dwell_gate_uses_oldest_sensor_not_bundle_header(self):
        from types import SimpleNamespace
        from inference_runtime.session import RuntimeSession
        class Adapter:
            policy=SimpleNamespace(config=SimpleNamespace(type='act'))
            def predict(self,o,s,p):return Chunk(s,o.sequence,o.sim_time,p,((1.,),),'act')
        sent=[]
        s=RuntimeSession(Adapter(),sent.append,lambda _:None,required_observations=['state','camera'],period=.05,execute_steps=1,fresh_after_dwell=True,max_chunks=2)
        def observe(seq,header,image):
            s.observe(Observation(seq,header,{'state':[0],'camera':[1]}, {'state':header,'camera':image}),header)
        try:
            observe(0,0,0);s.tick(0,0);s.worker.future.result(timeout=2)
            s.tick(.01,.01);s.tick(.06,.06)  # final action has now dwelled
            observe(1,.08,.04);s.tick(.08,.08)
            self.assertIsNone(s.worker.future);self.assertEqual(s.sequence,1)
            observe(2,.10,.06);s.tick(.10,.10);s.worker.future.result(timeout=2)
            s.tick(.11,.11);s.tick(.16,.16)
            self.assertEqual([x.chunk for x in sent],[0,1])
            submitted=[x for x in s.events if x['event']=='policy_submitted']
            self.assertAlmostEqual(submitted[1]['observation_floor'],.06)
            self.assertAlmostEqual(submitted[1]['sensor_stamps']['camera'],.06)
        finally:s.close()

    def test_fresh_observation_wait_is_bounded_and_sends_nothing(self):
        from types import SimpleNamespace
        from inference_runtime.session import RuntimeSession
        a=SimpleNamespace(policy=SimpleNamespace(config=SimpleNamespace(type='act')))
        sent=[];s=RuntimeSession(a,sent.append,lambda _:None,required_observations=['state'],period=.05,execute_steps=20,fresh_after_dwell=True,observation_wait_timeout=.1)
        try:
            s.require_observations_after(1.);s.tick(1.,0.)
            with self.assertRaisesRegex(ContractError,'observation deadline'):s.tick(1.2,.2)
            self.assertFalse(sent)
        finally:s.close()

    def test_warmup_uses_model_worker_thread_without_execution(self):
        from types import SimpleNamespace
        from inference_runtime.session import RuntimeSession
        thread_ids=[]
        class Adapter:
            policy=SimpleNamespace(config=SimpleNamespace(type='act'))
            def predict(self,o,s,p):
                thread_ids.append(threading.get_ident())
                return Chunk(s,o.sequence,o.sim_time,p,((1.,),),'act')
        sent=[];s=RuntimeSession(Adapter(),sent.append,lambda _:None,required_observations=['state'],period=.05,execute_steps=1)
        obs=Observation(0,0,{'state':[0]},{'state':0})
        try:
            s.worker.warmup(obs,.05,0);s.worker.future.result(timeout=2)
            self.assertEqual(s.worker.poll(.01).sequence,-1)
            self.assertFalse(sent);self.assertEqual(s.sequence,0)
            s.require_observations_after(.01)
            s.observe(Observation(1,.02,{'state':[0]},{'state':.02}),.02)
            s.tick(.02,.02);s.worker.future.result(timeout=2);s.tick(.03,.03)
            self.assertEqual(thread_ids[0],thread_ids[1]);self.assertEqual(sent[0].chunk,0)
        finally:s.close()

    def test_async_policy_does_not_publish_until_ready(self):
        from types import SimpleNamespace
        from inference_runtime.session import RuntimeSession
        gate=threading.Event();done=threading.Event();sent=[]
        class Adapter:
            policy=SimpleNamespace(config=SimpleNamespace(type='act'))
            def predict(self,observation,sequence,period):
                gate.wait(2)
                c=Chunk(sequence,observation.sequence,observation.sim_time,period,((1.,),(2.,)),'act')
                done.set();return c
        s=RuntimeSession(Adapter(),sent.append,lambda _:None,required_observations=['state'],period=.05,execute_steps=2)
        try:
            s.observe(Observation(0,0,{'state':[0]},{'state':0}),0)
            s.tick(0,0);s.tick(.01,.01);self.assertFalse(sent)
            gate.set();self.assertTrue(done.wait(2))
            s.worker.future.result(timeout=2)  # Deterministically await worker completion for this test.
            s.tick(.02,.02);s.tick(.07,.07);s.tick(.12,.12)
            self.assertEqual([x.values for x in sent],[(1.,),(2.,)])
            self.assertTrue(s.executor.idle)
            self.assertIsNone(s.worker.future)  # No new frame => no duplicate inference.
        finally:gate.set();s.close()


class DatasetContractTests(unittest.TestCase):
    def test_equal_dimensions_do_not_allow_swapped_joint_or_camera_names(self):
        from inference_runtime.transport import validate_dataset_contract
        p=json.loads((Path(__file__).resolve().parents[1]/'examples/IsaacSim/inference_runtime/profiles/w2_parcel_relay.json').read_text())
        info={'fps':20,'features':{'action':{'names':p['action_names']},'observation.state':{'names':p['state_names']}}}
        info['features'].update({k:{'shape':c['training_hwc']} for k,c in p['cameras'].items()})
        validate_dataset_contract(p,info)
        for key in p['cameras']:
            info['features'][key]['shape']=tuple(info['features'][key]['shape'])
        validate_dataset_contract(p,info)
        info['features']['observation.state']['names']=list(reversed(p['state_names']))
        with self.assertRaises(ContractError):validate_dataset_contract(p,info)
        info['features']['observation.state']['names']=p['state_names']
        info['features']['observation.images.body_upper']={'shape':[720,1280,3]}
        with self.assertRaises(ContractError):validate_dataset_contract(p,info)

    def test_unverified_profile_rejected_before_ros_import(self):
        from inference_runtime.transport import RosEETransport
        p=json.loads((Path(__file__).resolve().parents[1]/'examples/IsaacSim/inference_runtime/profiles/w2_parcel_relay.json').read_text())
        with self.assertRaises(ContractError):RosEETransport(None,p,lambda _:None)


class OnlineBoundaryTests(unittest.TestCase):
    def test_binary_gripper_mapping_is_opt_in(self):
        from copy import deepcopy
        p=json.loads((Path(__file__).resolve().parents[1]/'examples/IsaacSim/inference_runtime/profiles/w2_parcel_relay.json').read_text())
        values=[0.]*16;values[6]=values[13]=1.;values[14]=-.01;values[15]=1.002
        with self.assertRaises(ContractError):decode_action(p,values)
        binary=deepcopy(p)
        for arm in binary['arms']:arm['gripper_policy']={'mode':'binary_threshold','threshold':.5}
        self.assertEqual([x[2] for x in decode_action(binary,values)],[0.,1.])

    def test_max_chunks_does_not_submit_extra_inference(self):
        from types import SimpleNamespace
        from inference_runtime.session import RuntimeSession
        class Adapter:
            policy=SimpleNamespace(config=SimpleNamespace(type='act'))
            def predict(self,obs,seq,period):return Chunk(seq,obs.sequence,obs.sim_time,period,((1.,),),'act')
        sent=[];s=RuntimeSession(Adapter(),sent.append,lambda _:None,required_observations=['state'],period=.05,execute_steps=1,max_chunks=1)
        try:
            s.observe(Observation(0,0,{'state':[0]},{'state':0}),0);s.tick(0,0);s.worker.future.result(timeout=2)
            s.tick(.01,.01)
            s.observe(Observation(1,.02,{'state':[1]},{'state':.02}),.02)
            s.tick(.06,.06)
            self.assertEqual(s.sequence,1);self.assertIsNone(s.worker.future);self.assertTrue(s.executor.idle);self.assertEqual(len(sent),1)
        finally:s.close()

if __name__=='__main__':unittest.main()
