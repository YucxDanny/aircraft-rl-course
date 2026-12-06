"""Training configuration validation."""

def validate_config(cfg):
    import math
    revision=cfg.get('model_revision')
    if revision is not None and (not isinstance(revision,str) or not revision.strip()):
        raise ValueError('model_revision must be a nonempty revision string')
    if type(cfg['seed']) is not int or cfg['seed']<0:raise ValueError('seed must be a nonnegative integer')
    if type(cfg['gradient_checkpointing']) is not bool:raise ValueError('gradient_checkpointing must be boolean')
    for key in ('steps','group_size','turns','ppo_epochs','max_new_tokens','context_tokens','save_every','lora_rank','lora_alpha'):
        if type(cfg[key]) is not int or cfg[key]<1:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['group_size']<2 or cfg['context_tokens']<=cfg['max_new_tokens']:
        raise ValueError('invalid group size or context budget')
    for key in ('temperature','learning_rate','beta','clip_epsilon'):
        value=cfg[key]
        try:valid=type(value) in (int,float) and math.isfinite(value) and value>=0
        except OverflowError:valid=False
        if not valid:
            raise ValueError(f'invalid {key}')
    if cfg['temperature']==0 or cfg['learning_rate']==0 or not 0<cfg['clip_epsilon']<1:
        raise ValueError('invalid sampling/optimizer settings')
    if cfg['precision'] not in ('no','bf16'):
        raise ValueError('supported precision: no or bf16')
    micro=cfg.get('train_micro_tokens')
    if micro is not None and (type(micro) is not int or micro<1):
        raise ValueError('train_micro_tokens must be a positive integer')
    objective=cfg.get('objective','grpo')
    if objective not in ('grpo','verl'):raise ValueError('objective must be grpo or verl')
    variants = ('advantage_norm', 'loss_agg', 'clip_epsilon_high', 'dynamic_sampling',
                'reward_mode', 'constraint_lambda', 'batched_rollout')
    if objective == 'grpo':
        for key in variants:
            if key in cfg:
                raise ValueError(f'{key} requires objective="verl"')
    if objective=='verl':
        for key, choices in [('advantage_norm', ('std', 'none')),
                             ('loss_agg', ('token-mean', 'constant')),
                             ('reward_mode', ('score', 'constraint', 'turn'))]:
            if cfg.get(key, choices[0]) not in choices:
                raise ValueError(f'{key} must be one of {choices}')
        if type(cfg.get('dynamic_sampling', False)) is not bool:
            raise ValueError('dynamic_sampling must be boolean')
        if type(cfg.get('batched_rollout', False)) is not bool:
            raise ValueError('batched_rollout must be boolean')
        high = cfg.get('clip_epsilon_high')
        if high is not None and not (type(high) in (int, float) and cfg['clip_epsilon'] <= high < 1):
            raise ValueError('clip_epsilon_high must be null or in [clip_epsilon, 1)')
        lam = cfg.get('constraint_lambda', 0.5)
        try:
            valid = type(lam) in (int, float) and lam > 0 and math.isfinite(lam)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError('constraint_lambda must be finite and positive')
        for key in ('prompts_per_rank','mini_batches'):
            if type(cfg.get(key)) is not int or cfg[key]<1:raise ValueError(f'{key} must be a positive integer')
        if (cfg['prompts_per_rank']*cfg['group_size'])%cfg['mini_batches']:
            raise ValueError('episodes per rank must split evenly into mini_batches')
        c=cfg.get('clip_ratio_c',3.0)
        if c is not None and not (type(c) in (int,float) and math.isfinite(c) and c>1):
            raise ValueError('clip_ratio_c must be a finite number above 1 or null')
