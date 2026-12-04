"""Generate disjoint seeded task splits with exact duplicate rejection."""
import argparse
import json
import random
from pathlib import Path
from .env import BOUNDS, AircraftEnv

def make_tasks(n, seed, prefix):
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        tasks.append(dict(id=f"{prefix}-{i:04d}",mass_kg=round(rng.uniform(8,15),3),
            speed_mps=round(rng.uniform(18,27),3),
            max_wing_loading=round(rng.uniform(90,150),3),
            min_static_margin=round(rng.uniform(.06,.10),4),
            initial={k:round(rng.uniform(a+.15*(b-a),b-.15*(b-a)),4)
                     for k,(a,b) in BOUNDS.items()}))
    return tasks

def parse_tasks(text):
    def unique_fields(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f'duplicate field {key!r}')
            fields[key] = value
        return fields

    rows = []
    seen_ids = set()
    for number, line in enumerate(text.split('\n'), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=unique_fields)
            if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id'].strip():
                raise ValueError('Each task requires a nonempty string ID')
            if row['id'] in seen_ids:
                raise ValueError(f"duplicate task ID {row['id']!r}")
            AircraftEnv(row)
        except (ValueError, RecursionError) as error:
            raise ValueError(f'Task data line {number}: {error}') from error
        seen_ids.add(row['id'])
        rows.append(row)
    if not rows:
        raise ValueError('dataset must be nonempty')
    return rows

def read_tasks(path):
    return parse_tasks(Path(path).read_text())

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='data');p.add_argument('--seed',type=int,default=42)
    args=p.parse_args();root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    seen=set()
    for i,(split,n) in enumerate([('train',256),('val',64),('test',128)]):
        rows=make_tasks(n,args.seed+i*10000,split)
        for row in rows:
            key=json.dumps({k:v for k,v in row.items() if k!='id'},sort_keys=True)
            if key in seen: raise ValueError('duplicate task across splits')
            seen.add(key)
        (root/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (root/'manifest.json').write_text(json.dumps(dict(seed=args.seed,train=256,val=64,test=128,
        scope='IID continuous task split; not topology or out-of-distribution generalization'),indent=2))
    print(f'Datasets written to {root}')

if __name__=='__main__': main()
