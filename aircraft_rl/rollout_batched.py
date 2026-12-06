"""Training-side batched rollouts and batched token logprob evaluation."""
import json
import torch
from .loading import stop_token_ids
from .policy import generation_config, action_logprobs


def pack_microbatches(lengths, max_tokens=None):
    """Group sequence indices in ascending length order within a padded token budget."""
    if not lengths:
        return []
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    if max_tokens is None:
        return [order]
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError('max_tokens must be a positive integer or None')
    chunks, current = [], []
    for idx in order:
        if current and (len(current) + 1) * lengths[idx] > max_tokens:
            chunks.append(current)
            current = [idx]
        else:
            current.append(idx)
    if current:
        chunks.append(current)
    return chunks


def batched_action_logprobs(model, items, device, temperature=1.0, pad_id=0,
                            max_tokens=None, deduplicate=False):
    """Left-padded batched equivalent of policy.action_logprobs with logits_to_keep slicing."""
    if not items:
        return []
    for ids, prompt_length in items:
        if ids.ndim != 2 or ids.shape[0] != 1 or not 0 < prompt_length < ids.shape[1]:
            raise ValueError('Expected a nonempty prompt and generated action')
    if deduplicate and len(items) > 1:
        unique_items, unique_map, back_index = [], {}, []
        for ids, prompt_length in items:
            key = (prompt_length, tuple(ids[0].tolist()))
            idx = unique_map.get(key)
            if idx is None:
                idx = len(unique_items)
                unique_map[key] = idx
                unique_items.append((ids, prompt_length))
            back_index.append(idx)
        if len(unique_items) < len(items):
            unique_out = batched_action_logprobs(
                model, unique_items, device, temperature=temperature,
                pad_id=pad_id, max_tokens=max_tokens, deduplicate=False)
            return [unique_out[idx].clone() for idx in back_index]

    pad_value = 0 if pad_id is None else int(pad_id)
    results = [None] * len(items)
    all_lengths = [ids.shape[1] for ids, _ in items]
    for chunk in pack_microbatches(all_lengths, max_tokens):
        if len(chunk) == 1:
            idx = chunk[0]
            ids, prompt_length = items[idx]
            results[idx] = action_logprobs(model, ids.to(device), prompt_length, temperature)
            continue
        lengths = [all_lengths[i] for i in chunk]
        actions = [items[i][0].shape[1] - items[i][1] for i in chunk]
        width = max(lengths)
        max_action = max(actions)
        padded = torch.full((len(chunk), width), pad_value, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, idx in enumerate(chunk):
            seq = items[idx][0][0]
            length = seq.shape[0]
            padded[row, width - length:] = seq.cpu() if seq.is_cuda else seq
            mask[row, width - length:] = 1
        padded = padded.to(device)
        mask = mask.to(device)
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        logits = model(
            input_ids=padded, attention_mask=mask, position_ids=position_ids,
            use_cache=False, logits_to_keep=max_action + 1
        ).logits[:, :-1]
        for row, (idx, action_len) in enumerate(zip(chunk, actions)):
            row_logits = logits[row:row+1, max_action - action_len:].float() / temperature
            targets = padded[row:row+1, width - action_len:]
            results[idx] = (row_logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                            - row_logits.logsumexp(-1))
    return results


def rollout_groups(model, tokenizer, tasks, group_size, turns, max_new_tokens, context_tokens,
                   device, temperature=1.0, collect_logprobs=True, greedy=False, collect_ref=True):
    """Batched variant of policy.rollout_group over several tasks: all len(tasks)*group_size
    trajectories share one generate() call per turn. Per-row logic is copied verbatim from
    policy.rollout_group (frozen evaluation code, which is left untouched). Returns one list of
    group_size episodes per task, in task order."""
    from .env import AircraftEnv

    if group_size < 1:
        raise ValueError('group_size must be positive')
    envs = [AircraftEnv(task, turns) for task in tasks for _ in range(group_size)]
    histories = [env.messages() for env in envs]
    records = [[] for _ in envs]
    traces = [[] for _ in envs]
    model.eval()
    stops = stop_token_ids(model.generation_config, tokenizer)
    config = generation_config(tokenizer, max_new_tokens, temperature, greedy, stops)

    for _ in range(turns):
        # Padding in the fast tokenizer would change its serialized backend
        # state and hence the tokenizer fingerprint saved with a checkpoint.
        prompts = tokenizer.apply_chat_template(histories, tokenize=True, add_generation_prompt=True)
        prompt_lengths = [len(prompt) for prompt in prompts]
        width = max(prompt_lengths)
        if width + max_new_tokens > context_tokens:
            raise ValueError('Context budget exceeded; shorten prompt/turns or enlarge context_tokens')
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(prompt, dtype=torch.long) for prompt in prompts], batch_first=True,
            padding_value=tokenizer.pad_token_id, padding_side='left')
        attention_mask = torch.arange(width) >= width - torch.tensor(prompt_lengths)[:, None]
        # Qwen3 generation derives per-row position_ids from this mask on every
        # step, including cached decode. Real prompt tokens can equal the pad ID.
        output = model.generate(
            input_ids=input_ids.to(device), attention_mask=attention_mask.long().to(device),
            generation_config=config, use_model_defaults=False, return_dict_in_generate=True,
            output_scores=collect_logprobs)
        sequences = output.sequences
        generated = sequences[:, width:]
        if collect_logprobs:
            old = torch.cat([
                scores.float().log_softmax(-1).gather(1, generated[:, i:i+1])
                for i, scores in enumerate(output.scores)
            ], dim=1).cpu()
        del output  # release full-vocabulary scores before the reference forwards

        turn_records = []
        for row, tokens in enumerate(generated.tolist()):
            # The first stop is a sampled action token even when it is also pad.
            length = next((i + 1 for i, token in enumerate(tokens) if token in stops), len(tokens))
            prompt_length = prompt_lengths[row]
            ids = sequences[row:row+1, width-prompt_length:width+length]
            record = dict(ids=ids.cpu(), prompt_length=prompt_length)
            if collect_logprobs:
                record['old'] = old[row:row+1, :length]
            text = tokenizer.decode(tokens[:length], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
            observation = envs[row].step(text)
            records[row].append(record)
            turn_records.append(record)
            traces[row].append(dict(
                action=text, observation=observation, generated_tokens=length,
                token_cap_reached=length == max_new_tokens and tokens[length-1] not in stops))
            histories[row].extend([dict(role='assistant', content=text),
                                   dict(role='user', content=json.dumps(observation))])

        if collect_logprobs:
            if collect_ref:
                with torch.no_grad(), model.disable_adapter():
                    refs = batched_action_logprobs(
                        model, [(r['ids'], r['prompt_length']) for r in turn_records],
                        device, temperature=temperature, pad_id=tokenizer.pad_token_id,
                        max_tokens=8192, deduplicate=True)
                for record, ref in zip(turn_records, refs):
                    record['ref'] = ref.cpu()
            else:
                for record in turn_records:
                    record['ref'] = torch.zeros_like(record['old'])

    episodes = [dict(records=turn_records, reward=env.reward(), invalid=env.invalid,
                     initial_score=env.initial_score, final=env.observation(), trace=trace)
                for env, turn_records, trace in zip(envs, records, traces)]
    return [episodes[k*group_size:(k+1)*group_size] for k in range(len(tasks))]
