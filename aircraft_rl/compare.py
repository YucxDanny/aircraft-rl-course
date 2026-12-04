"""Paired task bootstrap. Does not claim multiple training-seed significance."""
import argparse
import json
from pathlib import Path
import random
import math
import re
from .data import read_tasks
from .evaluate import baseline_action, summarize
from .env import AircraftEnv, parse_action

def check_method(report):
    settings=report['settings']
    method=settings['method']
    base=report.get('model_identity')
    adapter=report.get('adapter_identity')
    if method in ('random','initial'):
        if base is not None or adapter is not None or settings.get('adapter'):
            raise ValueError('Baseline has conflicting model evidence')
        return
    if method!='model':
        raise ValueError('Unknown evaluation method')
    if not isinstance(base,dict) or not base.get('weights'):
        raise ValueError('Missing verified base model identity')
    if settings.get('adapter'):
        if (not isinstance(adapter,dict) or type(adapter.get('step')) is not int or adapter['step']<1
            or any(not re.fullmatch('[0-9a-f]{64}',str(adapter.get(key,'')))
                   for key in ('weights_sha256','config_sha256'))):
            raise ValueError('Missing verified adapter identity; rerun adapter evaluation')
    elif adapter is not None:
        raise ValueError('Base-only evaluation contains adapter evidence')

def load_paired(roots):
    reports=[json.loads((r/'summary.json').read_text()) for r in roots]
    settings=[report['settings'] for report in reports]
    for report in reports:
        check_method(report)
    if all(s['method']=='model' for s in settings):
        if reports[0].get('model_identity')!=reports[1].get('model_identity'):
            raise ValueError('Base model/tokenizer identity differs')
    for key in ['turns','seed','greedy','max_new_tokens','context_tokens','temperature']:
        if settings[0].get(key)!=settings[1].get(key):raise ValueError(f'Mismatched evaluation {key}')
    if all(s['method']=='model' for s in settings) and settings[0]['model']!=settings[1]['model']:
        raise ValueError('Base models differ')
    for name in ('tasks.jsonl','evaluator.json'):
        if (roots[0]/name).read_bytes()!=(roots[1]/name).read_bytes():
            raise ValueError(f'Evaluation {name} differs')
    tasks=read_tasks(roots[0]/'tasks.jsonl')
    expected={t['id'] for t in tasks};rows=[]
    for r,s in zip(roots,settings):
        complete=json.loads((r/'complete.json').read_text())
        if complete['tasks']!=len(expected):raise ValueError('Evaluation completion count differs')
        originals=[json.loads(line) for line in (r/'episodes.jsonl').read_text().splitlines()]
        mapped={x['task_id']:x for x in originals}
        if len(mapped)!=len(originals) or mapped.keys()!=expected:
            raise ValueError('Duplicate or missing evaluation tasks')
        if any(x['turns']!=s['turns'] for x in originals):raise ValueError('Episode budget differs')
        for row in originals:
            reward=row.get('reward')
            if isinstance(reward,bool) or not isinstance(reward,(int,float)) or not math.isfinite(reward) or not 0<=reward<=1:
                raise ValueError('Invalid original reward')
            if type(row.get('final',{}).get('metrics',{}).get('feasible')) is not bool:
                raise ValueError('Invalid feasibility evidence')
        # Replay saved actions with the FROZEN evaluator to detect edited or
        # inconsistent metrics, not merely well-formed numbers.
        source=json.loads((r/'evaluator.json').read_text())['env.py']
        if source!=Path(__file__).with_name('env.py').read_text():
            raise ValueError('Use matching evaluator source to replay this evaluation')
        for i,task in enumerate(tasks):
            row=mapped[task['id']];env=AircraftEnv(task,s['turns'])
            rng=random.Random(s['seed']+i)
            if len(row.get('trace',[]))!=s['turns']:raise ValueError('Incomplete action trace')
            for turn in row['trace']:
                if s['method']!='model' and parse_action(turn['action'])!=baseline_action(s['method'],rng):
                    raise ValueError('Action differs from the declared baseline and seed')
                observed=env.step(turn['action'])
                if json.loads(json.dumps(observed))!=turn['observation']:raise ValueError('Saved observation differs from replay')
            if (env.reward()!=row['reward'] or json.loads(json.dumps(env.observation()))!=row['final']
                or env.invalid!=row['invalid'] or env.initial_score!=row['initial_score']):
                raise ValueError('Original score differs from action replay')
        if reports[len(rows)].get('metrics')!=summarize(originals):
            raise ValueError('Saved summary differs from original episodes')
        rows.append(mapped)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('before');p.add_argument('after');args=p.parse_args()
    roots=[Path(args.before),Path(args.after)]
    rows=load_paired(roots)
    rng=random.Random(42);out={}
    for metric in ['reward','feasible']:
        def value(row):return row['reward'] if metric=='reward' else float(row['final']['metrics']['feasible'])
        differences=[value(rows[1][k])-value(rows[0][k]) for k in rows[0]]
        bootstrap=sorted(sum(rng.choices(differences,k=len(differences)))/len(differences) for _ in range(2000))
        out[metric]=dict(delta=sum(differences)/len(differences),ci95=[bootstrap[50],bootstrap[1949]])
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
