"""Pin config, tokenizer and weights to one Hub revision; validate text assets."""
from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM

DEFAULT_MODEL='Qwen/Qwen3-4B-Instruct-2507'
DEFAULT_REVISION='cdbee75f17c01a7cc42f958dc650907174af0554'

def stop_token_ids(generation,tokenizer):
    eos=getattr(generation,'eos_token_id',None)
    values=list(eos) if isinstance(eos,(list,tuple)) else ([] if eos is None else [eos])
    token_eos=getattr(tokenizer,'eos_token_id',None)
    if token_eos is not None:values.append(token_eos)
    if any(type(value) is not int or value<0 for value in values):raise ValueError('Invalid EOS token IDs')
    return sorted(set(values))

def validate_text_assets(config,tokenizer,context_tokens):
    if config.model_type not in ('qwen3','gpt2'):raise ValueError('Unsupported model architecture')
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError('Tokenizer requires a chat template and EOS')
    if type(context_tokens) is not int or context_tokens<1 or context_tokens>config.max_position_embeddings:
        raise ValueError('Requested context exceeds model capacity')
    ids=list(tokenizer.get_vocab().values())+stop_token_ids(config,tokenizer)
    if tokenizer.pad_token_id is not None:ids.append(tokenizer.pad_token_id)
    if not ids or any(type(t) is not int or not 0<=t<config.vocab_size for t in ids):
        raise ValueError('Tokenizer/special token IDs exceed model vocabulary')

def load_config_tokenizer(name,context_tokens,revision=None):
    if revision is not None and (not isinstance(revision,str) or not revision.strip()):raise ValueError('Invalid revision')
    if revision is None and name==DEFAULT_MODEL:revision=DEFAULT_REVISION
    config=AutoConfig.from_pretrained(name,revision=revision)
    fixed_revision=getattr(config,'_commit_hash',None) or revision
    tokenizer=AutoTokenizer.from_pretrained(name,revision=fixed_revision)
    validate_text_assets(config,tokenizer,context_tokens)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    return config,tokenizer,fixed_revision

def load_base_model(name,dtype,context_tokens,revision=None):
    config,tokenizer,fixed_revision=load_config_tokenizer(name,context_tokens,revision)
    model=AutoModelForCausalLM.from_pretrained(name,config=config,revision=fixed_revision,
                                            dtype=dtype,attn_implementation='sdpa')
    stops=stop_token_ids(model.generation_config,tokenizer)
    if not stops or any(t>=model.config.vocab_size for t in stops):raise ValueError('Invalid generation EOS IDs')
    return model,tokenizer
