"""Failure-path regression without ROS or a GPU."""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/IsaacSim'))
from inference_runtime.archive import AsyncArchive
from inference_runtime.continuity import ContinuityGuard
from inference_runtime.contracts import Chunk, Command, ContractError


def profile():
    p=json.loads((Path(__file__).resolve().parents[1]/'examples/IsaacSim/inference_runtime/profiles/w2_parcel_relay.json').read_text())
    p['continuity']={'max_position_step_m':.03,'max_rotation_step_deg':12.,'max_linear_speed_m_s':.6,'max_angular_speed_deg_s':240.,'overlap_samples':3}
    return p


def action(x=0.,sign=1.):
    a=[0.]*16;a[0]=x;a[6]=sign;a[13]=1.;return tuple(a)


def chunk(rows,seq=0,t=0):return Chunk(seq,seq,t,.05,tuple(rows),'test')


class ContinuityTests(unittest.TestCase):
    def test_session_rejects_candidate_before_transport(self):
        from types import SimpleNamespace
        from inference_runtime.session import RuntimeSession
        from inference_runtime.contracts import Observation
        class Adapter:
            policy=SimpleNamespace(config=SimpleNamespace(type='act'))
            def predict(self,obs,seq,period):return chunk([action(.1 if seq else 0.)]*100,seq,obs.sim_time)
        sent=[];g=ContinuityGuard(profile())
        s=RuntimeSession(Adapter(),sent.append,lambda _:None,required_observations=['state'],period=.05,execute_steps=1,max_chunks=2,continuity=g)
        try:
            s.observe(Observation(0,0,{'state':[]},{'state':0}),0);s.tick(0,0);s.worker.future.result(timeout=1);s.tick(0,.001)
            s.observe(Observation(1,.05,{'state':[]},{'state':.05}),.05);s.tick(.05,.05);s.worker.future.result(timeout=1)
            with self.assertRaises(ContractError):s.tick(.06,.06)
            self.assertEqual([x.chunk for x in sent],[0])
        finally:s.close()

    def test_bad_boundary_rejected_even_after_long_hold(self):
        g=ContinuityGuard(profile());g.check(chunk([action()]*100),20,0);g.published(Command(0,19,action(),.95))
        with self.assertRaises(ContractError):g.check(chunk([action(.1)]*100,1,2),20,2)
        self.assertFalse(g.events[-1]['accepted']);self.assertEqual(g.previous.sequence,0)

    def test_bad_inside_prefix_rejected_before_any_action(self):
        g=ContinuityGuard(profile())
        with self.assertRaises(ContractError):g.check(chunk([action(),action(.2)]),2,0)
        self.assertIsNone(g.last);self.assertIsNone(g.previous)

    def test_sign_equivalent_quaternions_are_not_rotation_jump(self):
        g=ContinuityGuard(profile());g.check(chunk([action(sign=1),action(sign=-1)]),2,0)
        self.assertTrue(g.events[-1]['accepted'])

    def test_real_rotation_jump_rejected(self):
        g=ContinuityGuard(profile());a=list(action());a[3]=1.;a[6]=0
        with self.assertRaises(ContractError):g.check(chunk([action(),tuple(a)]),2,0)

    def test_gripper_transition_not_averaged_or_blocked(self):
        g=ContinuityGuard(profile());a=list(action());a[14]=1
        c=chunk([action(),tuple(a)]);g.check(c,2,0);self.assertEqual(c.actions[1][14],1)

    def test_overlap_uses_actual_publication_anchor(self):
        g=ContinuityGuard(profile());g.check(chunk([action(i*.001) for i in range(100)]),20,10)
        g.published(Command(0,19,action(.019),11.))
        g.check(chunk([action(.021+i*.001) for i in range(100)],1,11.1),20,11.1)
        row=g.events[-1]['overlap'][0];self.assertAlmostEqual(row['old_index'],21);self.assertAlmostEqual(row['position_m'],0)

    def test_invalid_unused_old_future_does_not_reject_valid_new_prefix(self):
        g=ContinuityGuard(profile());bad=list(action());bad[6]=0
        g.check(chunk([action()]*20+[tuple(bad)]*80),20,0);g.published(Command(0,19,action(),.95))
        g.check(chunk([action()]*100,1,1),20,1)
        self.assertTrue(g.events[-1]['accepted']);self.assertIn('unavailable',g.events[-1]['overlap'][0])


class ArchiveTests(unittest.TestCase):
    def test_slow_writer_does_not_block_submit_and_snapshot_is_owned(self):
        gate=threading.Event();entered=threading.Event();seen=[]
        def writer(name,payload):entered.set();gate.wait(3);seen.append(payload['x'].copy())
        with tempfile.TemporaryDirectory() as d:
            a=AsyncArchive(d,writer=writer);x=np.array([1.]);a.submit('test',{'x':x});self.assertTrue(entered.wait(1));x[0]=2
            # Worker is still blocked, but the producer can submit another item.
            a.submit('test2',{'x':x});gate.set();a.close();self.assertEqual(seen[0][0],1.)

    def test_full_queue_fails_without_silent_drop(self):
        gate=threading.Event();entered=threading.Event()
        def writer(*args):entered.set();gate.wait(3)
        with tempfile.TemporaryDirectory() as d:
            a=AsyncArchive(d,capacity=1,writer=writer)
            try:
                a.submit('one',{});self.assertTrue(entered.wait(1));a.submit('two',{})
                with self.assertRaises(ContractError):a.submit('three',{})
            finally:gate.set();a.close()
            self.assertEqual(len(a.records),2)

    def test_write_failure_propagates(self):
        def writer(*args):raise OSError('disk full')
        with tempfile.TemporaryDirectory() as d:
            a=AsyncArchive(d,writer=writer);a.submit('bad',{})
            with self.assertRaisesRegex(ContractError,'disk full'):a.close()
            with self.assertRaises(ContractError):a.submit('late',{})

    def test_drain_deadline_does_not_wait_forever(self):
        gate=threading.Event();entered=threading.Event()
        def writer(*args):entered.set();gate.wait(3)
        with tempfile.TemporaryDirectory() as d:
            a=AsyncArchive(d,writer=writer);a.submit('one',{});self.assertTrue(entered.wait(1))
            try:
                with self.assertRaisesRegex(ContractError,'timed out'):a.close(.01)
            finally:gate.set();a.thread.join(2)

    def test_npz_is_complete_after_close(self):
        with tempfile.TemporaryDirectory() as d:
            a=AsyncArchive(d);a.submit('one',{'x':np.arange(10)});a.close()
            with np.load(Path(d)/'one.npz') as z:np.testing.assert_equal(z['x'],np.arange(10))
            self.assertFalse(list(Path(d).glob('*.partial')))


if __name__=='__main__':unittest.main()
