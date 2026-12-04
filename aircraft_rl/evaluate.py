"""Equal-budget final-state evaluation; CPU baselines do not load a model."""
import argparse
import json
from pathlib import Path
import random
import math
from .data import read_tasks
from .env import AircraftEnv
from .runtime import output_lease

def evaluation_sources():
    root=Path(__file__).parent
    return {name:(root/name).read_text() for name in ('env.py','policy.py','evaluate.py','loading.py')}

def baseline_action(method, rng):
    if method not in ('initial', 'random'):
        raise ValueError(f'Unknown baseline {method!r}')
    return {key: rng.uniform(.85, 1.15) if method == 'random' else 1.0
            for key in ('span_scale', 'wing_area_scale', 'tail_area_scale')}

def verified_adapter(path):
    from .provenance import validate_checkpoint, file_digest
    adapter = Path(path).resolve(strict=True)
    if adapter.name != 'adapter' or not adapter.is_dir():
        raise ValueError('Expected the adapter directory listed in the checkpoint manifest')
    checkpoint = adapter.parent
    world_size = json.loads((checkpoint/'trainer.json').read_text())['world_size']
    metadata = validate_checkpoint(checkpoint, world_size)
    evidence = dict(step=metadata['step'], config_sha256=file_digest(adapter/'adapter_config.json'),
                    weights_sha256=file_digest(adapter/'adapter_model.safetensors'))
    return adapter, metadata['identity'], evidence

def summarize(rows):
    n=len(rows)
    return dict(tasks=n,reward=sum(r['reward'] for r in rows)/n,
        feasible_rate=sum(r['final']['metrics']['feasible'] for r in rows)/n,
        mean_score_gain=sum(r['final']['metrics']['score']-r['initial_score'] for r in rows)/n,
        invalid_action_rate=sum(r['invalid'] for r in rows)/sum(r['turns'] for r in rows),
        mean_lift_to_drag=sum(r['final']['metrics']['lift_to_drag'] for r in rows)/n)

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['initial','random','model'],required=True)
    p.add_argument('--data',default='data/test.jsonl');p.add_argument('--output',required=True)
    p.add_argument('--model',default='Qwen/Qwen3-4B-Instruct-2507');p.add_argument('--adapter')
    p.add_argument('--revision',help='Hub revision or commit; resolved once for all assets')
    p.add_argument('--turns',type=int,default=3);p.add_argument('--seed',type=int,default=123)
    p.add_argument('--limit',type=int);p.add_argument('--device',default='cuda:0')
    p.add_argument('--greedy',action='store_true',help='Use on BOTH base and trained if selected')
    p.add_argument('--max-new-tokens',type=int,default=128)
    p.add_argument('--context-tokens',type=int,default=4096)
    p.add_argument('--temperature',type=float,default=1.0)
    args=p.parse_args()
    if args.adapter and args.method!='model':raise ValueError('--adapter requires --method model')
    if (args.turns<1 or (args.limit is not None and args.limit<1) or args.max_new_tokens<1
        or not math.isfinite(args.temperature) or args.temperature<=0
        or args.context_tokens<=args.max_new_tokens):
        raise ValueError('Invalid evaluation budget')
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    with output_lease(root):evaluate_run(args,root)

def evaluate_run(args,root):
    if any(p.name!='.run.lock' for p in root.iterdir()):raise FileExistsError('Use an empty evaluation output')
    tasks=read_tasks(args.data)
    if args.limit:tasks=tasks[:args.limit]
    model=tok=None
    model_identity=None
    adapter_identity=None
    if args.method=='model':
        import torch
        from transformers import set_seed
        from peft import PeftModel
        from .policy import rollout
        from .loading import load_base_model
        from .provenance import training_identity,check_adapter_base
        if args.adapter:
            adapter,training_base,adapter_identity=verified_adapter(args.adapter)
        model,tok=load_base_model(args.model,torch.float32 if args.device=='cpu' else torch.bfloat16,
                                  args.context_tokens,args.revision)
        model=model.to(args.device)
        model_identity=training_identity(model,tok,include_weights=True)
        if args.adapter:
            check_adapter_base(training_base,model_identity)
            model=PeftModel.from_pretrained(model,adapter)
    rows=[]
    for i,task in enumerate(tasks):
        if model is not None:
            set_seed(args.seed+i)
            episode=rollout(model,tok,task,args.turns,args.max_new_tokens,args.context_tokens,args.device,
                            temperature=args.temperature,collect_logprobs=False,greedy=args.greedy)
            episode.pop('records')
        else:
            env=AircraftEnv(task,args.turns);trace=[];rng=random.Random(args.seed+i)
            for _ in range(args.turns):
                action=json.dumps(baseline_action(args.method,rng))
                trace.append(dict(action=action,observation=env.step(action)))
            episode=dict(reward=env.reward(),invalid=env.invalid,initial_score=env.initial_score,
                         final=env.observation(),trace=trace)
        row=dict(task_id=task['id'],turns=args.turns,**episode);rows.append(row)
        with (root/'episodes.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    result=dict(settings=vars(args),metrics=summarize(rows),model_identity=model_identity,
                adapter_identity=adapter_identity)
    (root/'summary.json').write_text(json.dumps(result,indent=2))
    (root/'tasks.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in tasks))
    (root/'evaluator.json').write_text(json.dumps(evaluation_sources(),indent=2))
    (root/'complete.json').write_text(json.dumps(dict(tasks=len(rows))))
    print(json.dumps(dict(settings=vars(args),metrics=result['metrics']),indent=2))

if __name__=='__main__':main()
