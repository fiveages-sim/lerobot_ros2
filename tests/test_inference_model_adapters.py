"""Exercise actual tensor layout and model history contracts with small spies."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/IsaacSim'))
try:
    import torch
except ImportError:
    torch=None
from inference_runtime.contracts import Observation,ContractError
from inference_runtime.models import ACTAdapter,DiffusionAdapter


@unittest.skipUnless(torch is not None,'requires training environment torch')
class ModelAdapterTests(unittest.TestCase):
    def observation(self,i):
        payload={'observation.state':torch.ones(1,2)*i,'observation.images.a':torch.ones(1,3,4,5)*i,'observation.images.b':torch.ones(1,3,4,5)*(i+10)}
        return Observation(i,i*.05,payload,{k:i*.05 for k in payload})

    def test_act_chunk_horizon_independent_from_execution(self):
        class Policy:
            config=SimpleNamespace(type='act',n_action_steps=1,temporal_ensemble_coeff=None)
            def eval(self):return self
            def predict_action_chunk(self,batch):
                assert 'action' not in batch
                return torch.ones(1,100,16)
        adapter=ACTAdapter(Policy(),lambda b:{**b,'action':None},lambda x:x*2)
        c=adapter.predict(self.observation(1),7,.05)
        self.assertEqual((len(c.actions),c.sequence,c.actions[0][0]),(100,7,2.))
        self.assertEqual(len(c.prefix(8).actions),8)

    def test_future_labels_rejected(self):
        class Policy:
            config=SimpleNamespace(type='act',temporal_ensemble_coeff=None)
            def eval(self):return self
        adapter=ACTAdapter(Policy(),lambda b:{**b,'action':torch.ones(1)},lambda x:x)
        with self.assertRaises(ContractError):adapter.predict(self.observation(1),0,.05)

    def test_diffusion_history_shape_and_current_alignment(self):
        class Policy:
            config=SimpleNamespace(type='diffusion',n_obs_steps=2,n_action_steps=3,horizon=5,env_state_feature=None,image_features={'observation.images.a':None,'observation.images.b':None})
            def eval(self):return self
        class Generator:
            def generate_actions(self,b):
                self.batch=b
                return torch.arange(3.).reshape(1,3,1).repeat(1,1,16)
        policy=Policy();policy.diffusion=Generator();a=DiffusionAdapter(policy,lambda x:x,lambda x:x)
        c=a.predict((self.observation(1),self.observation(2)),0,.05)
        self.assertEqual(c.actions[0][0],0.)  # Must not apply n_obs_steps-1 twice.
        self.assertEqual(len(c.actions),3)
        self.assertEqual(tuple(policy.diffusion.batch['observation.images'].shape),(1,2,2,3,4,5))
        self.assertEqual(policy.diffusion.batch['observation.images'][0,1,1,0,0,0],12)
        with self.assertRaises(ContractError):a.predict((self.observation(1),self.observation(4)),1,.05)
        with self.assertRaises(ContractError):a.predict((self.observation(1),),1,.05)


if __name__=='__main__':unittest.main()
