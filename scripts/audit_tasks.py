"""Search a reachable final-state grid. Missing witnesses do not prove infeasibility."""
import argparse
import itertools
import json
from pathlib import Path
from aircraft_rl.data import read_tasks
from aircraft_rl.env import Design,evaluate,BOUNDS

def audit(task,turns,points):
    axes=[]
    for key,(low,high) in BOUNDS.items():
        lo=max(low,task['initial'][key]*.85**turns)
        hi=min(high,task['initial'][key]*1.15**turns)
        axes.append([lo+(hi-lo)*i/(points-1) for i in range(points)])
    best=None;witness=None
    for coordinates in itertools.product(*axes):
        design=Design(*coordinates);metrics=evaluate(design,task)
        if best is None or metrics['score']>best['score']:best=metrics
        if metrics['feasible'] and witness is None:
            # Constant per-turn multipliers construct a path to this point.
            witness={key:(value/task['initial'][key])**(1/turns)
                     for key,value in zip(BOUNDS,coordinates)}
    return dict(task_id=task['id'],grid_best=best,feasible_witness_multipliers=witness)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/train.jsonl')
    p.add_argument('--turns',type=int,default=3);p.add_argument('--points',type=int,default=13)
    p.add_argument('--output',required=True);args=p.parse_args()
    if args.turns<1 or args.points<2:raise ValueError('invalid grid')
    rows=[audit(t,args.turns,args.points) for t in read_tasks(args.data)]
    result=dict(settings=vars(args),tasks=len(rows),
        no_feasible_witness=sum(r['feasible_witness_multipliers'] is None for r in rows),rows=rows)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='rows'})

if __name__=='__main__':main()
