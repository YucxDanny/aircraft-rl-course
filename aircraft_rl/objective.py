"""Clipped GRPO policy objective with a sampled nonnegative KL estimator."""
import torch

def group_advantages(rewards, norm="std"):
    if norm not in ("std", "none"):
        raise ValueError("unknown advantage_norm")
    values=torch.as_tensor(rewards,dtype=torch.float32)
    if values.ndim!=1 or values.numel()<2 or not torch.isfinite(values).all():
        raise ValueError('A GRPO group requires at least two finite rewards')
    if torch.all(values == values[0]):
        return torch.zeros_like(values)
    if norm == "none":
        return values-values.mean()
    return (values-values.mean())/(values.std(unbiased=False)+1e-6)

def training_rewards(episodes, mode, lam, turns):
    """Return Python-precision training returns in episode, turn order."""
    returns = []
    for episode in episodes:
        if mode == "score":
            row = [episode["reward"]] * turns
        elif mode == "constraint":
            metrics = episode["final"]["metrics"]
            reward = metrics["score"] - 0.15 * episode["invalid"] - lam * sum(metrics["violations"].values())
            row = [reward] * turns
        elif mode == "turn":
            observations = [turn["observation"] for turn in episode["trace"]]
            if len(observations) != turns:
                raise ValueError("episode trace length differs from turns")
            scores = [episode["initial_score"]] + [obs["metrics"]["score"] for obs in observations]
            row = [0.0] * turns
            invalid = 0
            for t in reversed(range(turns)):
                invalid += observations[t]["action_error"] is not None
                # The score differences in the suffix sum telescope.
                row[t] = scores[-1] - scores[t] - 0.15 * invalid
        else:
            raise ValueError("unknown reward_mode")
        returns.append(row)
    return returns


def turn_advantages(returns_group, norm="std"):
    """Normalize across episodes independently for each turn."""
    columns = [group_advantages(column, norm) for column in zip(*returns_group)]
    return torch.stack(columns, dim=1)


def loss_denominator(token_counts, kept, turns, max_new_tokens, loss_agg="token-mean"):
    """Counts and retention flags cover the episodes in one local mini-batch.

    For token-mean, excluded groups still contribute KL gradients when beta > 0
    and the denominator is nonzero. A zero denominator zeroes the whole local
    loss while preserving each forward/backward and its DDP synchronization.
    """
    if loss_agg == "constant":
        return len(token_counts) * turns * max_new_tokens
    if loss_agg == "token-mean":
        return sum(count for count, keep in zip(token_counts, kept) if keep)
    raise ValueError("unknown loss_agg")


def token_loss(new,old,reference,advantage,beta,epsilon):
    ratio=(new-old).exp()
    surrogate=torch.minimum(ratio*advantage,ratio.clamp(1-epsilon,1+epsilon)*advantage)
    if beta==0:
        return -surrogate,torch.zeros_like(new)
    delta=reference-new
    kl=torch.expm1(delta)-delta
    return -surrogate+beta*kl,kl

def verl_token_terms(new,old,reference,advantage,beta,epsilon,clip_ratio_c=3.0,clip_epsilon_high=None):
    """verl-style per-token GRPO terms (core_algos.compute_policy_loss 'vanilla' + kl_penalty 'low_var_kl').

    Returns (terms, kl, clipped) per token; the caller supplies the mini-batch denominator.
    - log-ratio clamped to [-20, 20] before exp (as verl);
    - PPO clip with epsilon, plus dual-clip bound clip_ratio_c for negative advantages;
    - low_var_kl = k3 estimator of KL(new||ref), clamped to [-10, 10].
    """
    advantage=torch.as_tensor(advantage,dtype=new.dtype,device=new.device)
    ratio=torch.clamp(new-old,-20.0,20.0).exp()
    loss1=-advantage*ratio
    high = epsilon if clip_epsilon_high is None else clip_epsilon_high
    loss2=-advantage*ratio.clamp(1-epsilon,1+high)
    clip1=torch.maximum(loss1,loss2)
    clipped=(loss2>loss1).float()
    if clip_ratio_c is not None:
        if not clip_ratio_c>1:raise ValueError('clip_ratio_c must exceed 1')
        loss3=-advantage*clip_ratio_c
        clip1=torch.where(advantage<0,torch.minimum(loss3,clip1),clip1)
    if beta==0:
        return clip1,torch.zeros_like(new),clipped
    delta=torch.clamp(reference-new,-20.0,20.0)
    kl=torch.clamp(delta.exp()-delta-1,-10.0,10.0)
    return clip1+beta*kl,kl,clipped
