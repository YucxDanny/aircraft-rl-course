"""Single-node DDP LoRA GRPO: one local prompt group per GPU per update.

All environment turns are fixed-length in COUNT, not token count. Every rank
therefore performs exactly group_size * turns forward/backward operations.
Loss averages tokens within an episode, then episodes, then DDP ranks.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from contextlib import nullcontext,ExitStack
import json
from pathlib import Path
import random
import time
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed,gather_object
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from .loading import load_base_model
from .data import parse_tasks
from .config import validate_config
from .objective import (group_advantages, loss_denominator, token_loss, training_rewards,
                        turn_advantages, verl_token_terms)
from .policy import rollout_group, action_logprobs,set_policy_train_mode
from .rollout_batched import batched_action_logprobs, pack_microbatches, rollout_groups
from .runtime import output_lease
from .provenance import training_identity,check_identity,validate_checkpoint,complete_checkpoint,startup_signature,check_rank_signatures

def save_trainable_state(models, weights, output_dir):
    """Accelerate passes the prepared model and its correspondingly wrapped state_dict."""
    model, = models
    state, = weights
    weights[0] = {
        name: state[name]
        for name, param in model.named_parameters(remove_duplicate=False)
        if param.requires_grad
    }


def load_trainable_state(models, input_dir):
    """Load only adapters, verifying that HF supplied precisely the omitted parameters."""
    model, = models
    params = dict(model.named_parameters(remove_duplicate=False))
    frozen = {name for name, param in params.items() if not param.requires_grad}
    state = load_file(str(Path(input_dir) / 'model.safetensors'))
    expected = params.keys() - frozen
    if state.keys() != expected:
        raise ValueError(f'Invalid trainable checkpoint: missing={sorted(expected - state.keys())}, '
                         f'unexpected={sorted(state.keys() - expected)}')
    for name, value in state.items():
        if value.dtype != params[name].dtype:
            raise ValueError(f'Checkpoint dtype differs for {name}')
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) != frozen:
        raise ValueError(f'Invalid restore: missing_keys differ from frozen by '
                         f'{sorted(set(missing) ^ frozen)}, unexpected_keys={unexpected}')
    # The hook owns model restore. Accelerate still restores optimizer and RNG on each rank.
    models.pop()


def default_micro_tokens(cfg, device):
    if cfg.get('train_micro_tokens') is not None:
        return cfg['train_micro_tokens']
    if device.type == 'cuda':
        total_mem = torch.cuda.get_device_properties(device).total_memory
        if cfg['gradient_checkpointing'] or total_mem >= 60 * (1024 ** 3):
            return 12288
    return 4096


def write_rollout_step(path, step_num, episodes, episode_tasks, advantages, train_rewards, cfg, verl):
    G = cfg['group_size']
    mode = cfg.get('reward_mode', 'score')
    lines = []
    for sample_index, episode in enumerate(episodes):
        extra = dict(prompt_index=sample_index // G) if verl else {}
        advantage = advantages[sample_index]
        if verl:
            if mode == 'score':
                advantage = advantage[0]
            else:
                extra['train_reward'] = train_rewards[sample_index]
        lines.append(json.dumps(dict(
            step=step_num, task_id=episode_tasks[sample_index]['id'],
            sample_index=sample_index % G if verl else sample_index, **extra,
            advantage=advantage,
            policy_records=[{k: v.tolist() if torch.is_tensor(v) else v for k, v in record.items()}
                            for record in episode['records']],
            **{k: v for k, v in episode.items() if k != 'records'})) + '\n')
    with path.open('a') as f:
        f.write(''.join(lines))


def verl_update(cfg,acc,model,unwrapped,optimizer,trainable,tok,tasks,step):
    """verl-style GRPO step: P prompt groups per rank, recomputed old logprobs,
    mini-batch updates, token-mean aggregation, dual-clip and low_var_kl."""
    P,G,T=cfg['prompts_per_rank'],cfg['group_size'],cfg['turns']
    base=(step*acc.num_processes+acc.process_index)*P
    episodes,advantages,episode_tasks=[],[],[]
    train_rewards, kept_groups = [], []
    dynamic = cfg.get("dynamic_sampling", False)
    need_ref = cfg['beta'] > 0
    step_tasks=[random.Random(cfg['seed']+base+p).choice(tasks) for p in range(P)]
    if cfg.get('batched_rollout', False):
        # one generate() per turn for all P*G trajectories (speed); same per-row logic
        step_groups=rollout_groups(unwrapped,tok,step_tasks,G,T,cfg['max_new_tokens'],
            cfg['context_tokens'],acc.device,cfg['temperature'],collect_ref=need_ref)
    else:
        step_groups=None
    for p in range(P):
        task=step_tasks[p]
        if step_groups is not None:
            group=step_groups[p]
        else:
            group=rollout_group(unwrapped,tok,task,G,T,cfg['max_new_tokens'],
                cfg['context_tokens'],acc.device,cfg['temperature'])
        episodes+=group
        returns = training_rewards(group, cfg.get("reward_mode", "score"), cfg.get("constraint_lambda", 0.5), T)
        advantages.extend(turn_advantages(returns, cfg.get("advantage_norm", "std")).tolist())
        group_rewards = [row[0] for row in returns]
        train_rewards.extend(group_rewards)
        kept_groups.append(len(set(group_rewards)) > 1)
        episode_tasks+=[task]*G
    set_policy_train_mode(model)
    E=len(episodes);M=cfg['mini_batches'];size=E//M
    updates=cfg['ppo_epochs']*M
    loss_sum=kl_sum=gradient_norm=0.0;clipped_tokens=total_tokens=0.0
    counts = [sum(r["ids"].shape[1] - r["prompt_length"] for r in episode["records"]) for episode in episodes]
    kept = [not dynamic or kept_groups[i // G] for i in range(E)]
    pad_id = tok.pad_token_id
    micro_tokens = default_micro_tokens(cfg, acc.device)
    loss_agg = cfg.get("loss_agg", "token-mean")

    # Before the first optimizer.step() (epoch 0, mini-batch 0), model weights are
    # unchanged, so active m=0 records obtain exact old=new.detach() without an extra pass.
    denom0 = loss_denominator(counts[:size], kept[:size], T, cfg["max_new_tokens"], loss_agg)
    reuse_in_m0 = ({(i, t) for i in range(size) for t in range(T)
                    if denom0 > 0 and (advantages[i][t] != 0.0 or need_ref)}
                   if cfg['ppo_epochs'] == 1 else set())
    behavior_delta = 0.0
    need_old = [(i, t) for i in range(E) for t in range(T) if (i, t) not in reuse_in_m0]
    if need_old:
        with torch.no_grad():
            recomputed = batched_action_logprobs(
                unwrapped,
                [(episodes[i]['records'][t]['ids'], episodes[i]['records'][t]['prompt_length'])
                 for i, t in need_old],
                acc.device, temperature=cfg['temperature'], pad_id=pad_id,
                max_tokens=max(micro_tokens * 2, 8192), deduplicate=True)
            deltas = []
            for (i, t), old in zip(need_old, recomputed):
                record = episodes[i]['records'][t]
                old_f = old.float()
                deltas.append((old_f - record['old'].to(acc.device, dtype=torch.float32)).abs().max())
                record['old'] = old_f.to(dtype=record['old'].dtype).cpu()
            behavior_delta = max(behavior_delta, torch.stack(deltas).max().item())

    for epoch_index in range(cfg['ppo_epochs']):
        for m in range(M):
            pairs=[(i,t) for i in range(m*size,(m+1)*size) for t in range(T)]
            batch = slice(m * size, (m + 1) * size)
            tokens = sum(counts[batch])  # KL diagnostic uses all observed tokens.
            total_tokens += tokens
            denominator = loss_denominator(counts[batch], kept[batch], T, cfg["max_new_tokens"], loss_agg)
            optimizer.zero_grad()
            active = ([(i, t) for i, t in pairs if advantages[i][t] != 0.0 or need_ref]
                      if denominator > 0 else [])
            if active:
                chunks = pack_microbatches(
                    [episodes[i]['records'][t]['ids'].shape[1] for i, t in active], micro_tokens)
                mb_loss = torch.zeros((), device=acc.device, dtype=torch.float32)
                mb_kl = torch.zeros((), device=acc.device, dtype=torch.float32)
                mb_clipped = torch.zeros((), device=acc.device, dtype=torch.float32)
                m0_deltas, m0_updates = [], []
                for ci, chunk in enumerate(chunks):
                    sync = nullcontext() if ci == len(chunks) - 1 else acc.no_sync(model)
                    chunk_pairs = [active[k] for k in chunk]
                    with sync:
                        news = batched_action_logprobs(
                            model,
                            [(episodes[i]['records'][t]['ids'], episodes[i]['records'][t]['prompt_length'])
                             for i, t in chunk_pairs],
                            acc.device, temperature=cfg['temperature'], pad_id=pad_id)
                        losses = []
                        for (i, t), new in zip(chunk_pairs, news):
                            record = episodes[i]['records'][t]
                            if epoch_index == 0 and m == 0 and (i, t) in reuse_in_m0:
                                old_f = new.detach().float()
                                m0_deltas.append(
                                    (old_f - record['old'].to(acc.device, dtype=torch.float32)).abs().max())
                                old_dev = old_f.to(dtype=record['old'].dtype)
                                m0_updates.append((record, old_dev))
                            else:
                                old_dev = record['old'].to(acc.device)
                            ref_dev = record['ref'].to(acc.device) if need_ref else old_dev
                            terms, kl, clipped = verl_token_terms(
                                new, old_dev, ref_dev, advantages[i][t], cfg['beta'],
                                cfg['clip_epsilon'], cfg.get('clip_ratio_c', 3.0),
                                cfg.get('clip_epsilon_high'))
                            losses.append(terms.sum() / denominator)
                            mb_kl = mb_kl + kl.detach().sum().float()
                            mb_clipped = mb_clipped + clipped.sum().float()
                        chunk_loss = torch.stack(losses).sum()
                        acc.backward(chunk_loss)
                        mb_loss = mb_loss + chunk_loss.detach().float()
                if not torch.isfinite(mb_loss):
                    raise FloatingPointError('nonfinite GRPO loss')
                if m0_deltas:
                    behavior_delta = max(behavior_delta, torch.stack(m0_deltas).max().item())
                for record, old_dev in m0_updates:
                    record['old'] = old_dev.cpu()
                loss_sum += mb_loss.item() / updates
                kl_sum += mb_kl.item() / tokens / updates
                clipped_tokens += mb_clipped.item()
            else:
                if need_ref:
                    with torch.no_grad():
                        news = batched_action_logprobs(
                            unwrapped,
                            [(episodes[i]['records'][t]['ids'], episodes[i]['records'][t]['prompt_length'])
                             for i, t in pairs],
                            acc.device, temperature=cfg['temperature'], pad_id=pad_id,
                            max_tokens=max(micro_tokens * 2, 8192), deduplicate=True)
                        mb_kl = torch.zeros((), device=acc.device, dtype=torch.float32)
                        for (i, t), new in zip(pairs, news):
                            record = episodes[i]['records'][t]
                            _, kl, _ = verl_token_terms(
                                new, record['old'].to(acc.device), record['ref'].to(acc.device),
                                advantages[i][t], cfg['beta'], cfg['clip_epsilon'],
                                cfg.get('clip_ratio_c', 3.0), cfg.get('clip_epsilon_high'))
                            mb_kl = mb_kl + kl.sum().float()
                        kl_sum += mb_kl.item() / tokens / updates
                r0 = episodes[pairs[0][0]]['records'][pairs[0][1]]
                dummy = action_logprobs(model, r0['ids'][:, :2].to(acc.device), 1, cfg['temperature']).sum() * 0.0
                acc.backward(dummy)
            norm=acc.clip_grad_norm_(trainable,1.0)
            if not torch.isfinite(norm):raise FloatingPointError('nonfinite gradient')
            gradient_norm+=norm.item()/updates
            optimizer.step()
    constant = kept_groups.count(False) / P
    return dict(episodes=episodes,advantages=advantages,episode_tasks=episode_tasks,loss_sum=loss_sum,
        kl_sum=kl_sum,gradient_norm=gradient_norm,behavior_delta=behavior_delta,
        clipfrac=clipped_tokens/total_tokens,constant=constant,train_rewards=train_rewards)


def validate_output(root, resume_step=None,resume_checkpoint=None):
    path=root/'metrics.jsonl'
    if path.exists():
        steps=[json.loads(line)['step'] for line in path.read_text().splitlines() if line.strip()]
        if not steps or any(a>=b for a,b in zip(steps,steps[1:])):
            raise ValueError('Existing metrics are empty or nonmonotonic; use fresh output')
        if resume_step is None or steps[-1]!=resume_step:
            raise ValueError('Output last step differs from resume checkpoint; use fresh output')
        if resume_checkpoint is None or Path(resume_checkpoint).resolve()!=(root/f'checkpoint-{resume_step}').resolve():
            raise ValueError('Existing output must resume its own checkpoint; use fresh output')
    elif any(p.name!='.run.lock' for p in root.iterdir()):
        raise ValueError('Output contains partial artifacts without metrics; use fresh output')

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/train.json')
    p.add_argument('--resume',help='checkpoint directory, same model/config/world size')
    args=p.parse_args();cfg=json.loads(Path(args.config).read_text())
    validate_config(cfg)
    handlers=[DistributedDataParallelKwargs(find_unused_parameters=False,broadcast_buffers=False)]
    # Optional override for hosts whose NCCL transport is broken (e.g. RTX 5090 cloud nodes):
    # AIRCRAFT_DIST_BACKEND=gloo. Unset keeps the default (NCCL) behaviour.
    backend=os.environ.get('AIRCRAFT_DIST_BACKEND')
    if backend:
        from datetime import timedelta
        from accelerate.utils import InitProcessGroupKwargs
        handlers.append(InitProcessGroupKwargs(backend=backend,timeout=timedelta(minutes=60)))
    acc=Accelerator(mixed_precision=cfg['precision'],kwargs_handlers=handlers)
    with ExitStack() as leases:
        if acc.is_main_process:leases.enter_context(output_lease(cfg['output']))
        acc.wait_for_everyone()
        train_run(args,cfg,acc)

def train_run(args,cfg,acc):
    set_seed(cfg['seed'])
    root=Path(cfg['output']);root.mkdir(parents=True,exist_ok=True)
    dataset_bytes=Path(cfg['data']).read_bytes()
    tasks=parse_tasks(dataset_bytes.decode())
    dtype=torch.float32 if cfg['precision']=='no' else torch.bfloat16
    base,tok=load_base_model(cfg['model'],dtype,cfg['context_tokens'],cfg.get('model_revision'))
    base.config.use_cache=False
    identity=training_identity(base,tok,include_weights=True)
    check_rank_signatures(gather_object([startup_signature(cfg,identity,dataset_bytes)]))
    model=get_peft_model(base,LoraConfig(r=cfg['lora_rank'],lora_alpha=cfg['lora_alpha'],
        target_modules='all-linear',lora_dropout=0.0,bias='none',task_type='CAUSAL_LM'))
    if cfg['gradient_checkpointing']:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg['learning_rate'])
    model,optimizer=acc.prepare(model,optimizer)
    acc.register_save_state_pre_hook(save_trainable_state)
    acc.register_load_state_pre_hook(load_trainable_state)
    unwrapped=acc.unwrap_model(model)
    trainable=[p for p in model.parameters() if p.requires_grad]
    start=0
    if args.resume:
        state=validate_checkpoint(args.resume,acc.num_processes)
        check_identity(state.get('identity'),identity)
        previous=state['config'].copy();current=cfg.copy()
        for k in ['steps','output','model_revision']:
            previous.pop(k,None);current.pop(k,None)
        if previous!=current or state['world_size']!=acc.num_processes:
            raise ValueError('resume requires same training configuration/world size')
        if (Path(args.resume)/'train.jsonl').read_bytes()!=dataset_bytes:
            raise ValueError('resume dataset differs')
        start=state['step']
        if cfg['steps']<=start:raise ValueError('Target steps must exceed restored step')
        validate_output(root,start,args.resume)
        acc.load_state(str(Path(args.resume)/'state'))
    else:
        validate_output(root)
    first_step=start+1
    if (root/'metrics.jsonl').exists():
        first_step=json.loads((root/'run.json').read_text())['first_step']
        if first_step!=state['run_first_step']:raise ValueError('Output history differs from checkpoint lineage')
    acc.wait_for_everyone()
    if acc.is_main_process:
        (root/'config.json').write_text(json.dumps(cfg,indent=2))
        (root/'train.jsonl').write_bytes(dataset_bytes)
        if not (root/'run.json').exists():
            (root/'run.json').write_text(json.dumps(dict(first_step=first_step,resume_checkpoint=args.resume)))
        unwrapped.print_trainable_parameters()
    verl=cfg.get('objective','grpo')=='verl'
    P=cfg['prompts_per_rank'] if verl else 1
    rollout_log=root/f'rollouts-rank{acc.process_index}.jsonl'
    with ThreadPoolExecutor(max_workers=1) as log_writer:
        pending_log=None
        for step in range(start,cfg['steps']):
            started=time.monotonic()
            train_rewards=None
            if verl:
                set_seed(cfg['seed']+step*acc.num_processes+acc.process_index)
                out=verl_update(cfg,acc,model,unwrapped,optimizer,trainable,tok,tasks,step)
                episodes,advantages,episode_tasks=out['episodes'],out['advantages'],out['episode_tasks']
                loss_sum,kl_sum,gradient_norm,behavior_delta=out['loss_sum'],out['kl_sum'],out['gradient_norm'],out['behavior_delta']
                rewards=[e['reward'] for e in episodes]
                constant=out['constant']
            else:
                set_seed(cfg['seed']+step*acc.num_processes+acc.process_index)
                task=random.Random(cfg['seed']+step*acc.num_processes+acc.process_index).choice(tasks)
                episodes=rollout_group(unwrapped,tok,task,cfg['group_size'],cfg['turns'],cfg['max_new_tokens'],
                    cfg['context_tokens'],acc.device,cfg['temperature'])
                rewards=[e['reward'] for e in episodes]
                advantages=group_advantages(rewards).tolist()
                loss_sum=kl_sum=0.0
                gradient_norm=0.0
                behavior_delta=0.0
                # eval() keeps dropout disabled for rollout/old/new probabilities alike;
                # autograd still trains adapters. Checkpointing activates in train mode,
                # so use train() (LoRA dropout is zero; base dropout must also be zero).
                set_policy_train_mode(model)
                micro_tokens=default_micro_tokens(cfg,acc.device)
                pad_id=tok.pad_token_id
                ep_counts=[sum(r['ids'].shape[1]-r['prompt_length'] for r in ep['records']) for ep in episodes]
                all_pairs=[(ei,ti) for ei in range(len(episodes)) for ti in range(cfg['turns'])]
                for epoch_index in range(cfg['ppo_epochs']):
                    optimizer.zero_grad()
                    active=[(ei,ti) for ei,ti in all_pairs if advantages[ei]!=0.0 or cfg['beta']>0]
                    if active:
                        chunks=pack_microbatches(
                            [episodes[ei]['records'][ti]['ids'].shape[1] for ei,ti in active],micro_tokens)
                        epoch_loss=torch.zeros((),device=acc.device,dtype=torch.float32)
                        epoch_kl=torch.zeros((),device=acc.device,dtype=torch.float32)
                        deltas=[]
                        for ci,chunk in enumerate(chunks):
                            sync=nullcontext() if ci==len(chunks)-1 else acc.no_sync(model)
                            chunk_pairs=[active[k] for k in chunk]
                            with sync:
                                news=batched_action_logprobs(
                                    model,
                                    [(episodes[ei]['records'][ti]['ids'],episodes[ei]['records'][ti]['prompt_length'])
                                     for ei,ti in chunk_pairs],
                                    acc.device,temperature=cfg['temperature'],pad_id=pad_id)
                                losses=[]
                                for (ei,ti),new in zip(chunk_pairs,news):
                                    record=episodes[ei]['records'][ti]
                                    old_dev=record['old'].to(acc.device)
                                    if epoch_index==0:
                                        deltas.append((new.detach()-old_dev).abs().max())
                                    terms,kl=token_loss(new,old_dev,record['ref'].to(acc.device),
                                        advantages[ei],cfg['beta'],cfg['clip_epsilon'])
                                    scale=ep_counts[ei]*cfg['group_size']
                                    losses.append(terms.sum()/scale)
                                    epoch_kl=epoch_kl+kl.detach().sum().float()/scale
                                chunk_loss=torch.stack(losses).sum()
                                acc.backward(chunk_loss)
                                epoch_loss=epoch_loss+chunk_loss.detach().float()
                        if not torch.isfinite(epoch_loss):raise FloatingPointError('nonfinite GRPO loss')
                        if deltas:
                            behavior_delta=max(behavior_delta,torch.stack(deltas).max().item())
                        loss_sum+=epoch_loss.item()/cfg['ppo_epochs']
                        kl_sum+=epoch_kl.item()/cfg['ppo_epochs']
                    else:
                        if epoch_index==0:
                            with torch.no_grad():
                                news=batched_action_logprobs(
                                    unwrapped,
                                    [(episodes[ei]['records'][ti]['ids'],episodes[ei]['records'][ti]['prompt_length'])
                                     for ei,ti in all_pairs],
                                    acc.device,temperature=cfg['temperature'],pad_id=pad_id,deduplicate=True)
                                deltas=[(new-episodes[ei]['records'][ti]['old'].to(acc.device)).abs().max()
                                        for (ei,ti),new in zip(all_pairs,news)]
                                if deltas:
                                    behavior_delta=max(behavior_delta,torch.stack(deltas).max().item())
                        r0=episodes[0]['records'][0]
                        acc.backward(action_logprobs(model,r0['ids'][:,:2].to(acc.device),1,cfg['temperature']).sum()*0.0)
                    norm=acc.clip_grad_norm_(trainable,1.0)
                    if not torch.isfinite(norm):raise FloatingPointError('nonfinite gradient')
                    gradient_norm+=norm.item()/cfg['ppo_epochs']
                    optimizer.step()
                episode_tasks=[task]*len(episodes)
                constant=float(max(rewards)==min(rewards))
            values=torch.tensor([sum(rewards)/len(rewards),loss_sum,kl_sum,
                sum(e['final']['metrics']['feasible'] for e in episodes)/len(episodes),
                sum(e['invalid'] for e in episodes)/len(episodes)/cfg['turns'],
                constant,gradient_norm,
                sum(t['token_cap_reached'] for e in episodes for t in e['trace'])/len(episodes)/cfg['turns']],device=acc.device)
            means=acc.reduce(values,reduction='mean').tolist()
            metrics=dict(zip(['reward','loss','kl','feasible_rate','invalid_action_rate',
                             'constant_reward_group_rate','grad_norm','token_cap_rate'],means))
            metrics.update(step=step+1,seconds=time.monotonic()-started,
                           episodes_per_step=cfg['group_size']*acc.num_processes*P)
            metrics['old_new_logprob_delta_max']=acc.gather(torch.tensor([behavior_delta],device=acc.device)).max().item()
            if verl:
                train_rewards = out['train_rewards']
                metrics['train_reward'] = acc.reduce(torch.tensor(sum(train_rewards) / len(train_rewards),
                                                                 device=acc.device), reduction='mean').item()
                if cfg.get('dynamic_sampling', False):
                    metrics['kept_group_rate'] = acc.reduce(torch.tensor(1.0 - constant, device=acc.device),
                                                            reduction='mean').item()
                metrics['pg_clipfrac']=acc.reduce(torch.tensor([out['clipfrac']],device=acc.device),reduction='mean').item()
            # Preserve every rank's original sampled actions asynchronously between steps.
            if pending_log is not None:
                pending_log.result()
            pending_log=log_writer.submit(
                write_rollout_step,rollout_log,step+1,episodes,episode_tasks,advantages,train_rewards,cfg,verl)
            if acc.is_main_process:
                print(json.dumps(metrics),flush=True)
                with (root/'metrics.jsonl').open('a') as f:f.write(json.dumps(metrics)+'\n')
            if (step+1)%cfg['save_every']==0 or step+1==cfg['steps']:
                pending_log.result();pending_log=None
                checkpoint=root/f'checkpoint-{step+1}'
                staging=root/f'checkpoint-{step+1}.incomplete'
                if acc.is_main_process:
                    if checkpoint.exists():raise FileExistsError('Checkpoint target already exists')
                    staging.mkdir() # atomic reservation by rank zero only
                acc.wait_for_everyone()
                acc.save_state(str(staging/'state'))
                acc.wait_for_everyone()
                if acc.is_main_process:
                    unwrapped.save_pretrained(staging/'adapter');tok.save_pretrained(staging/'adapter')
                    (staging/'trainer.json').write_text(json.dumps(dict(step=step+1,config=cfg,
                        world_size=acc.num_processes,identity=identity,run_first_step=first_step),indent=2))
                    (staging/'train.jsonl').write_bytes(dataset_bytes)
                    complete_checkpoint(staging,step+1,acc.num_processes)
                    staging.rename(checkpoint)
                acc.wait_for_everyone()
        if pending_log is not None:
            pending_log.result()

if __name__=='__main__':main()
