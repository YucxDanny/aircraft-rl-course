"""Training-side batched rollouts (evaluation keeps using the frozen policy.rollout_group)."""
import json
import torch
from .loading import stop_token_ids
from .policy import generation_config, action_logprobs

def rollout_groups(model, tokenizer, tasks, group_size, turns, max_new_tokens, context_tokens,
                   device, temperature=1.0, collect_logprobs=True, greedy=False):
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

        for row, tokens in enumerate(generated.tolist()):
            # The first stop is a sampled action token even when it is also pad.
            length = next((i + 1 for i, token in enumerate(tokens) if token in stops), len(tokens))
            prompt_length = prompt_lengths[row]
            ids = sequences[row:row+1, width-prompt_length:width+length]
            record = dict(ids=ids.cpu(), prompt_length=prompt_length)
            if collect_logprobs:
                record['old'] = old[row:row+1, :length]
                with model.disable_adapter():
                    record['ref'] = action_logprobs(model, ids, prompt_length, temperature).cpu()
            text = tokenizer.decode(tokens[:length], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
            observation = envs[row].step(text)
            records[row].append(record)
            traces[row].append(dict(
                action=text, observation=observation, generated_tokens=length,
                token_cap_reached=length == max_new_tokens and tokens[length-1] not in stops))
            histories[row].extend([dict(role='assistant', content=text),
                                   dict(role='user', content=json.dumps(observation))])

    episodes = [dict(records=turn_records, reward=env.reward(), invalid=env.invalid,
                     initial_score=env.initial_score, final=env.observation(), trace=trace)
                for env, turn_records, trace in zip(envs, records, traces)]
    return [episodes[k*group_size:(k+1)*group_size] for k in range(len(tasks))]
