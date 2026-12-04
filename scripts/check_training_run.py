"""Audit saved consumed episodes, token records, finite metrics and checkpoint."""
import argparse
import json
import math
import random
from pathlib import Path
from aircraft_rl.env import AircraftEnv
from aircraft_rl.data import parse_tasks
from aircraft_rl.provenance import validate_checkpoint,tokenizer_identity
from aircraft_rl.objective import training_rewards, turn_advantages

def audit(root,world_size,require_signal=False):
    root=Path(root)
    metrics=[json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines()]
    if not metrics or any(a['step']>=b['step'] for a,b in zip(metrics,metrics[1:])):
        raise ValueError('Empty/nonmonotonic training metrics')
    last=metrics[-1]['step']
    saved=root/f'checkpoint-{last}'
    checkpoint=validate_checkpoint(saved,world_size)
    cfg=json.loads((root/'config.json').read_text())
    if cfg != checkpoint['config']:
        raise ValueError('Run configuration differs from final checkpoint')
    mode = cfg.get('reward_mode', 'score')
    norm = cfg.get('advantage_norm', 'std')
    verl=cfg.get('objective','grpo')=='verl'
    P=cfg['prompts_per_rank'] if verl else 1
    G=cfg['group_size']
    dataset=(saved/'train.jsonl').read_bytes()
    if (root/'train.jsonl').read_bytes()!=dataset:
        raise ValueError('Run dataset differs from final checkpoint')
    if json.loads((root/'run.json').read_text())['first_step']!=checkpoint['run_first_step']:
        raise ValueError('Run history differs from final checkpoint')
    for row in metrics:
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in row.values()):
            raise ValueError('Invalid training metric')
        if row['episodes_per_step']!=world_size*G*P:raise ValueError('World/batch mismatch')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(saved/'adapter',local_files_only=True)
    identity=checkpoint['identity']
    if any(identity[key]!=value for key,value in tokenizer_identity(tokenizer).items()):
        raise ValueError('Saved tokenizer differs from training identity')
    stops=set(identity['termination_ids'])
    vocab_size=identity['model_config']['vocab_size']
    steps={row['step'] for row in metrics};tasks={t['id']:t for t in parse_tasks(dataset.decode())}
    task_ids=list(tasks)
    aggregates={step:[] for step in steps}
    for rank in range(world_size):
        counts={step:0 for step in steps}
        groups={step:{} for step in steps}
        with (root/f'rollouts-rank{rank}.jsonl').open() as stream:
            for line in stream:
                row=json.loads(line);step=row['step']
                if step not in steps:raise ValueError('Rollout has no matching optimizer step')
                counts[step]+=1;env=AircraftEnv(tasks[row['task_id']],cfg['turns'])
                messages=env.messages()
                index=row.get('sample_index')
                prompt=row.get('prompt_index',0) if verl else 0
                if (type(index) is not int or not 0<=index<G or type(prompt) is not int or not 0<=prompt<P
                        or (prompt,index) in groups[step]):
                    raise ValueError('Duplicate or invalid group sample index')
                expected=random.Random(cfg['seed']+((step-1)*world_size+rank)*P+prompt).choice(task_ids)
                if row['task_id']!=expected:raise ValueError('Group task differs from deterministic selection')
                if len(row['trace'])!=cfg['turns'] or len(row['policy_records'])!=cfg['turns']:
                    raise ValueError('Missing turns or policy evidence')
                for turn,record in zip(row['trace'],row['policy_records']):
                    ids=record['ids'];boundary=record['prompt_length']
                    if (len(ids)!=1 or type(boundary) is not int or not 0<boundary<len(ids[0])
                        or any(type(t) is not int or not 0<=t<vocab_size for t in ids[0])):
                        raise ValueError('Invalid policy token sequence')
                    expected_prompt=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
                    if ids[0][:boundary]!=expected_prompt:raise ValueError('Policy prompt differs from task/history')
                    tokens=ids[0][boundary:]
                    n=len(tokens)
                    limit=cfg['max_new_tokens']
                    if boundary+limit>cfg['context_tokens'] or n>limit or n!=turn['generated_tokens']:
                        raise ValueError('Generated tokens differ from recorded length or configured budget')
                    ended=tokens[-1] in stops
                    if any(token in stops for token in tokens[:-1]) or (n<limit and not ended):
                        raise ValueError('Generated tokens violate EOS stopping rule')
                    if turn.get('token_cap_reached') is not (n==limit and not ended):
                        raise ValueError('Recorded token cap differs from generated tokens')
                    decoded=tokenizer.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    if decoded!=turn['action']:raise ValueError('Saved action differs from generated tokens')
                    observed=env.step(turn['action'])
                    if json.loads(json.dumps(observed))!=turn['observation']:raise ValueError('Rollout replay differs')
                    messages.extend([dict(role='assistant',content=decoded),dict(role='user',content=json.dumps(observed))])
                    for key in ('old','ref'):
                        if len(record[key])!=1 or len(record[key][0])!=n:
                            raise ValueError('Logprob shape differs from action tokens')
                        if any(type(v) not in (int,float) or not math.isfinite(v) or v>1e-5 for v in record[key][0]):
                            raise ValueError('Invalid logprob evidence')
                if row['initial_score']!=env.initial_score or row['reward']!=env.reward() or row['invalid']!=env.invalid:
                    raise ValueError('Training reward differs from deterministic replay')
                if json.loads(json.dumps(env.observation()))!=row['final']:
                    raise ValueError('Training final state differs from replay')
                returns, = training_rewards([row], mode, cfg.get('constraint_lambda', 0.5), cfg['turns'])
                if mode != 'score' and row.get('train_reward') != returns[0]:
                    raise ValueError('Saved train_reward differs from replay')
                # Discard token evidence after replay to bound audit memory.
                groups[step][(prompt,index)]=dict(reward=row['reward'],returns=returns,advantage=row['advantage'],
                    invalid=env.invalid,feasible=row['final']['metrics']['feasible'],
                    capped=sum(turn['token_cap_reached'] for turn in row['trace']))
        if any(count!=G*P for count in counts.values()):raise ValueError('Incomplete per-rank groups')
        for step,group in groups.items():
            for prompt in range(P):
                ordered=[group[(prompt,i)] for i in range(G)]
                advantages = turn_advantages([row['returns'] for row in ordered], norm).tolist()
                for row, expected in zip(ordered, advantages):
                    actual = row['advantage']
                    if mode == 'score':
                        actual, expected = [actual], expected[:1]
                    if (not isinstance(actual, list) or len(actual) != len(expected)
                            or any(type(a) not in (int, float) or not math.isclose(a, e, abs_tol=1e-6)
                                   for a, e in zip(actual, expected))):
                        raise ValueError('Saved group advantage differs from reward evidence')
                aggregates[step].extend(ordered)
    for metric in metrics:
        rows=aggregates[metric['step']];n=len(rows)
        groups=[rows[i:i+cfg['group_size']] for i in range(0,n,cfg['group_size'])]
        expected=dict(reward=sum(row['reward'] for row in rows)/n,
            invalid_action_rate=sum(row['invalid'] for row in rows)/n/cfg['turns'],
            feasible_rate=sum(row['feasible'] for row in rows)/n,
            token_cap_rate=sum(row['capped'] for row in rows)/n/cfg['turns'],
            constant_reward_group_rate=sum(len({r['returns'][0] for r in group})==1 for group in groups)/len(groups))
        # Historical default runs predate train_reward.
        if verl and ('train_reward' in metric or mode != 'score'
                     or any(k in cfg for k in ('advantage_norm', 'reward_mode', 'loss_agg',
                                               'clip_epsilon_high', 'constraint_lambda', 'dynamic_sampling'))):
            expected['train_reward'] = sum(row['returns'][0] for row in rows) / n
        if cfg.get('dynamic_sampling', False):
            expected['kept_group_rate'] = 1.0 - expected['constant_reward_group_rate']
        if any(key not in metric or not math.isclose(metric[key],value,abs_tol=1e-6,rel_tol=1e-6) for key,value in expected.items()):
            raise ValueError('Training metrics disagree with consumed originals')
    if [row['step'] for row in metrics]!=list(range(checkpoint['run_first_step'],last+1)):
        raise ValueError('Missing optimizer steps in output history')
    if last!=cfg['steps']:raise ValueError('Training target has not been reached')
    signal=any(row['grad_norm']>0 and row['constant_reward_group_rate']<1 for row in metrics)
    if mode == 'turn':
        # Equal G1 can coexist with different later returns. Ignore mini-batches
        # whose filtered denominator was zero (all their gradients were zero).
        size = P * G // cfg['mini_batches']
        def has_turn_signal(rows):
            group_kept = [len({r['returns'][0] for r in rows[i:i+G]}) > 1 for i in range(0, len(rows), G)]
            for start in range(0, len(rows), size):
                batch = range(start, start + size)
                if (cfg.get('dynamic_sampling') and cfg.get('loss_agg', 'token-mean') == 'token-mean'
                        and not any(group_kept[i // G] for i in batch)):
                    continue
                if any(any(rows[i]['advantage']) for i in batch):
                    return True
            return False
        signal = any(row['grad_norm'] > 0 and has_turn_signal(aggregates[row['step']]) for row in metrics)
    if require_signal and not signal:raise ValueError('No observed nonzero task learning signal')
    return dict(steps=len(metrics),last_step=last,world_size=world_size,
                episodes=len(metrics)*world_size*G*P,
                learning_signal_seen=signal,max_grad_norm=max(row['grad_norm'] for row in metrics))

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--world-size',type=int,default=4)
    p.add_argument('--require-signal',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a.run,a.world_size,a.require_signal),indent=2))

if __name__=='__main__':main()
