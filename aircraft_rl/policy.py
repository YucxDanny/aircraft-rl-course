"""Preserve generated token IDs; never train on environment observations."""
import json
import torch
from transformers import GenerationConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention
from .loading import stop_token_ids

def set_policy_train_mode(model):
    model.train() # retain gradient checkpointing
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):
            module.p=0.0 # GPT2 SDPA reads attn_dropout.p directly
            module.eval()
        if isinstance(module,Qwen3Attention):module.attention_dropout=0.0

def generation_config(tokenizer, max_new_tokens, temperature, greedy,stop_ids=None):
    # Start fresh: inherited repetition/min-p/suppression rules would make
    # recomputed raw softmax probabilities differ from the sampling policy.
    options = dict(max_new_tokens=max_new_tokens,do_sample=not greedy,
                   pad_token_id=tokenizer.pad_token_id,eos_token_id=stop_ids or tokenizer.eos_token_id,
                   use_cache=True)
    if not greedy:
        options.update(temperature=temperature,top_p=1.0,top_k=0)
    return GenerationConfig(**options)

def action_logprobs(model, ids, prompt_length, temperature=1.0):
    # Only generated token positions enter the objective, including EOS.
    if not 0 < prompt_length < ids.shape[1]:
        raise ValueError('Expected a nonempty prompt and generated action')
    # Supported GPT2/Qwen3 implementations slice hidden states BEFORE lm_head.
    # Keeping C+1 positions avoids an O(prompt_length * vocabulary) logits tensor.
    keep=ids.shape[1]-prompt_length+1
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   use_cache=False,logits_to_keep=keep).logits[:,:-1].float()/temperature
    targets = ids[:,prompt_length:]
    return logits.gather(-1,targets.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)

def rollout(model, tokenizer, task, turns, max_new_tokens, context_tokens, device,
            temperature=1.0, collect_logprobs=True, greedy=False):
    from .env import AircraftEnv
    env = AircraftEnv(task,turns)
    messages=env.messages(); records=[]; trace=[]
    model.eval()
    stops=stop_token_ids(model.generation_config,tokenizer)
    for _ in range(turns):
        prompt = tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                               return_tensors='pt').to(device)
        if prompt.shape[1]+max_new_tokens > context_tokens:
            raise ValueError('Context budget exceeded; shorten prompt/turns or enlarge context_tokens')
        with torch.no_grad():
            generated_output=model.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),
                generation_config=generation_config(tokenizer,max_new_tokens,temperature,greedy,stops),
                use_model_defaults=False,return_dict_in_generate=True,output_scores=collect_logprobs)
            ids=generated_output.sequences
            text=tokenizer.decode(ids[0,prompt.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            record=dict(ids=ids.cpu(),prompt_length=prompt.shape[1])
            if collect_logprobs:
                # Store the actual processed logits used by multinomial sampling;
                # cached generation and a later full forward need not be bitwise
                # identical, especially with BF16 kernels.
                record['old']=torch.stack([
                    scores.float().log_softmax(-1).gather(-1,ids[:,prompt.shape[1]+i,None]).squeeze(-1)
                    for i,scores in enumerate(generated_output.scores)],dim=1).cpu()
            del generated_output # release per-token full-vocabulary score buffers
            if collect_logprobs:
                with model.disable_adapter():
                    record['ref']=action_logprobs(model,ids,prompt.shape[1],temperature).cpu()
        observation=env.step(text)
        records.append(record)
        generated=ids.shape[1]-prompt.shape[1]
        trace.append(dict(action=text,observation=observation,generated_tokens=generated,
                          token_cap_reached=generated==max_new_tokens and ids[0,-1].item() not in stops))
        # Re-rendering prompts is allowed; each action trains with its ORIGINAL
        # generated IDs and original conditioning prompt saved above.
        messages.extend([dict(role='assistant',content=text),
                         dict(role='user',content=json.dumps(observation))])
    return dict(records=records,reward=env.reward(),invalid=env.invalid,
                initial_score=env.initial_score,final=env.observation(),trace=trace)


@torch.no_grad()
def rollout_group(model, tokenizer, task, group_size, turns, max_new_tokens, context_tokens,
                  device, temperature=1.0, collect_logprobs=True, greedy=False):
    """Sample one turn for all trajectories at once, keeping unpadded policy records."""
    from .env import AircraftEnv

    if group_size < 1:
        raise ValueError('group_size must be positive')
    envs = [AircraftEnv(task, turns) for _ in range(group_size)]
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

    return [dict(records=turn_records, reward=env.reward(), invalid=env.invalid,
                 initial_score=env.initial_score, final=env.observation(), trace=trace)
            for env, turn_records, trace in zip(envs, records, traces)]
