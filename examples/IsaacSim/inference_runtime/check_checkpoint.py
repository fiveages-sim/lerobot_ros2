"""Offline model adapter smoke check; never imports ROS or publishes actions."""
import argparse,json
from pathlib import Path
from .models import load_adapter
from .contracts import Observation


def main():
    import torch
    from torch.utils.data import default_collate
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_dataset
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--index',type=int,default=40000)
    p.add_argument('--profile',type=Path)
    args=p.parse_args();torch.set_num_threads(4)
    adapter=load_adapter(args.checkpoint,device='cpu')
    # Import/register the selected policy type before decoding TrainPipelineConfig.
    cfg=TrainPipelineConfig.from_pretrained(args.checkpoint)
    ds=make_dataset(cfg)
    if args.profile:
        from .transport import validate_dataset_contract
        validate_dataset_contract(json.loads(args.profile.read_text()), ds.meta.info)
    n=1 if cfg.policy.type=='act' else cfg.policy.n_obs_steps
    observations=[]
    if args.index < n-1 or args.index >= ds.num_frames:
        p.error('index outside complete observation window')
    episode=None
    for index in range(args.index-n+1,args.index+1):
        sample=ds[index]
        current=int(sample['episode_index'])
        if episode is not None and episode!=current:p.error('history crosses an episode boundary')
        episode=current
        batch=default_collate([sample]);required=['observation.state',*cfg.policy.image_features]
        t=float(sample['timestamp']);payload={k:batch[k] for k in required}
        if cfg.policy.env_state_feature:payload['observation.environment_state']=batch['observation.environment_state']
        observations.append(Observation(index,t,payload,{k:t for k in payload}))
    chunk=adapter.predict(observations[-1] if n==1 and cfg.policy.type=='act' else tuple(observations),0,1/ds.fps)
    print(json.dumps({'kind':chunk.model_kind,'predicted_steps':len(chunk.actions),'action_dim':len(chunk.actions[0]),'observation_index':args.index,'offline_only':True,'finite':True},indent=2))


if __name__ == '__main__':main()
