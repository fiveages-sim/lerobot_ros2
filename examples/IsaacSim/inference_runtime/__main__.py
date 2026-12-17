"""Deterministic offline scheduling demonstration; never connects to ROS."""
import argparse,json
from .contracts import Chunk
from .execution import DwellExecutor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=8)
    args=p.parse_args()
    if args.steps < 1: p.error('--steps must be positive')
    sent=[]; e=DwellExecutor(sent.append, lambda sim: None)
    e.offer(Chunk(0,0,0,.05,tuple((float(i),) for i in range(args.steps)),'recorded'))
    sim=wall=0.
    while not e.idle:
        e.tick(sim,wall)
        sim += .4 if len(sent)==2 else .05  # deliberately slow simulator callback
        wall += .6
    assert [x.index for x in sent]==list(range(args.steps))
    assert all(b.sim_time-a.sim_time>=.05-1e-9 for a,b in zip(sent,sent[1:]))
    print(json.dumps({'mode':'offline_mock_only','frames':len(sent),'events':e.events},indent=2))


if __name__ == '__main__':main()
