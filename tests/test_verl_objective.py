import math
import pytest
import torch
from aircraft_rl.objective import verl_token_terms
from aircraft_rl.train import validate_config

def _cfg(**kw):
    import json
    from pathlib import Path
    cfg=json.loads(Path('configs/train.json').read_text())
    cfg.update(kw);return cfg

def test_unit_ratio_gives_negative_advantage_without_kl():
    new=torch.tensor([-1.0,-2.0]);terms,kl,clipped=verl_token_terms(new,new.clone(),new.clone(),0.7,0.0,0.2)
    assert torch.allclose(terms,torch.tensor([-0.7,-0.7])) and torch.equal(kl,torch.zeros(2)) and clipped.sum()==0

def test_ppo_clip_for_positive_advantage():
    old=torch.zeros(1);new=torch.log(torch.tensor([1.5]))
    terms,_,clipped=verl_token_terms(new,old,old,1.0,0.0,0.2)
    assert math.isclose(terms.item(),-1.2,rel_tol=1e-6) and clipped.item()==1.0

def test_dual_clip_bounds_negative_advantage():
    old=torch.zeros(1);new=torch.log(torch.tensor([10.0]))
    terms,_,_=verl_token_terms(new,old,old,-1.0,0.0,0.2,clip_ratio_c=3.0)
    assert math.isclose(terms.item(),3.0,rel_tol=1e-6)
    terms,_,_=verl_token_terms(new,old,old,-1.0,0.0,0.2,clip_ratio_c=None)
    assert math.isclose(terms.item(),10.0,rel_tol=1e-5)

def test_low_var_kl_matches_k3_and_is_clamped():
    new=torch.tensor([-1.0]);ref=torch.tensor([-1.5])
    _,kl,_=verl_token_terms(new,new,ref,0.0,0.1,0.2)
    d=-0.5;assert math.isclose(kl.item(),math.exp(d)-d-1,rel_tol=1e-6)
    _,kl,_=verl_token_terms(torch.tensor([-40.0]),torch.tensor([-40.0]),torch.tensor([0.0]),0.0,0.1,0.2)
    assert kl.item()==10.0

def test_gradient_is_policy_gradient_at_unit_ratio():
    new=torch.tensor([-1.0,-0.5],requires_grad=True)
    terms,_,_=verl_token_terms(new,new.detach(),new.detach(),2.0,0.0,0.2)
    (terms.sum()/2).backward()
    assert torch.allclose(new.grad,torch.tensor([-1.0,-1.0]))

def test_verl_config_validation():
    validate_config(_cfg())
    validate_config(_cfg(objective='verl',prompts_per_rank=8,mini_batches=4))
    validate_config(_cfg(objective='verl',prompts_per_rank=8,mini_batches=4,clip_ratio_c=None))
    for bad in (dict(objective='ppo'),dict(objective='verl',prompts_per_rank=0,mini_batches=1),
                dict(objective='verl',prompts_per_rank=3,mini_batches=5),
                dict(objective='verl',prompts_per_rank=2,mini_batches=1,clip_ratio_c=1.0)):
        with pytest.raises(ValueError):validate_config(_cfg(**bad))
