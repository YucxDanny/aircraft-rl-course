"""GPU equivalence check (run manually on a GPU host, not part of CPU pytest):
greedy rollout_groups([t]) must equal policy.rollout_group(t) exactly; with two tasks, report agreement."""
import json, sys, torch
from aircraft_rl.loading import load_base_model
from aircraft_rl.data import read_tasks
from aircraft_rl.policy import rollout_group
from aircraft_rl.rollout_batched import rollout_groups
R='cdbee75f17c01a7cc42f958dc650907174af0554'
model,tok=load_base_model('Qwen/Qwen3-4B-Instruct-2507',torch.bfloat16,4096,R); model.to('cuda')
from peft import LoraConfig,get_peft_model
model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,target_modules='all-linear',lora_dropout=0.0,bias='none',task_type='CAUSAL_LM'))
tasks=read_tasks('data/train.jsonl')[:2]
kw=dict(group_size=2,turns=3,max_new_tokens=128,context_tokens=4096,device='cuda',greedy=True)
a=rollout_group(model,tok,tasks[0],**kw); b=rollout_groups(model,tok,[tasks[0]],**kw)[0]
same=all(x['records'][t]['ids'].equal(y['records'][t]['ids']) and x['records'][t]['ref'].equal(y['records'][t]['ref']) and x['reward']==y['reward'] for x,y in zip(a,b) for t in range(3))
print('ONE_TASK_EXACT', same)
sep=[rollout_group(model,tok,t,**kw) for t in tasks]; bat=rollout_groups(model,tok,tasks,**kw)
acts=lambda g:[[tr['action'] for tr in e['trace']] for e in g]
print('TWO_TASK_ACTIONS_EQUAL', [acts(s)==acts(t) for s,t in zip(sep,bat)], 'rewards', [[round(e['reward'],4) for e in g] for g in sep], [[round(e['reward'],4) for e in g] for g in bat])
