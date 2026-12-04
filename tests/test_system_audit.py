import copy
import json
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from aircraft_rl.policy import action_logprobs
from aircraft_rl.provenance import weights_identity,check_adapter_base,complete_checkpoint,validate_checkpoint
from aircraft_rl.data import parse_tasks

def test_action_logits_are_sliced_before_vocabulary_projection():
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8))
    model.eval();ids=torch.tensor([[3,4,5,6,7,8,9,10]])
    with torch.no_grad():
        full=model(ids,use_cache=False).logits[:,5:-1].float().log_softmax(-1)
        expected=full.gather(-1,ids[:,6:,None]).squeeze(-1)
    positions=[]
    hook=model.lm_head.register_forward_pre_hook(lambda _,args:positions.append(args[0].shape[1]))
    result=action_logprobs(model,ids,6)
    hook.remove()
    assert positions==[3] # C+1, not eight prompt+completion positions
    torch.testing.assert_close(result,expected)
    (-result.mean()).backward()

def test_same_path_modified_weights_are_detected(tmp_path):
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8))
    model.config._name_or_path=str(tmp_path)
    model.config._commit_hash='stale-hub-metadata'
    weights=tmp_path/'model.safetensors';weights.write_bytes(b'original')
    before=weights_identity(model);weights.write_bytes(b'modified')
    after=weights_identity(model)
    assert before!=after
    saved=dict(weights=before,tokenizer_sha256='x',chat_template='x',special_tokens={})
    with pytest.raises(ValueError):check_adapter_base(saved,dict(saved,weights=after))

def test_incomplete_checkpoint_is_not_loadable(tmp_path):
    with pytest.raises(FileNotFoundError):validate_checkpoint(tmp_path,1)
    names=['trainer.json','train.jsonl','adapter/adapter_config.json','adapter/adapter_model.safetensors',
           'state/model.safetensors','state/optimizer.bin','state/random_states_0.pkl']
    for name in names:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
    (tmp_path/'trainer.json').write_text('{"step":2,"world_size":1}')
    complete_checkpoint(tmp_path,2,1);assert validate_checkpoint(tmp_path,1)['step']==2
    (tmp_path/'state/optimizer.bin').unlink()
    with pytest.raises(ValueError):validate_checkpoint(tmp_path,1)

def test_missing_initial_parameter_is_not_silently_defaulted():
    from aircraft_rl.data import make_tasks
    row=make_tasks(1,42,'t')[0];del row['initial']['tail_area_m2']
    with pytest.raises(ValueError):parse_tasks(json.dumps(row))

def test_disabled_kl_does_not_generate_zero_times_infinity():
    from aircraft_rl.objective import token_loss,group_advantages
    new=torch.tensor([-100.],requires_grad=True)
    loss,kl=token_loss(new,new.detach(),torch.tensor([0.]),1.,0.,.2)
    assert torch.isfinite(loss).all() and torch.equal(kl,torch.zeros_like(kl))
    loss.sum().backward();assert torch.isfinite(new.grad).all()
    for bad in ([float('nan'),1.],[float('inf'),0.],[1.]):
        with pytest.raises(ValueError):group_advantages(bad)

def test_parser_fuzz_preserves_finite_environment_and_atomic_rejection():
    import random,math
    from aircraft_rl.env import AircraftEnv
    from aircraft_rl.data import make_tasks
    rng=random.Random(42)
    scalars=[None,True,False,0,1,.85,1.15,.849999,1.150001,float('nan'),float('inf'),10**400,'x',[],{}]
    tasks=make_tasks(4,42,'fuzz')
    for _ in range(500):
        env=AircraftEnv(rng.choice(tasks));before=env.design
        action=json.dumps({k:rng.choice(scalars) for k in ('span_scale','wing_area_scale','tail_area_scale')})
        observed=env.step(action)
        json.dumps(observed,allow_nan=False)
        assert math.isfinite(env.reward()) and 0<=env.reward()<=1
        if observed['action_error']:assert env.design==before
    env=AircraftEnv(tasks[0]);assert env.step(None)['action_error']

def test_rank_config_and_dataset_disagreement_is_rejected():
    from aircraft_rl.provenance import startup_signature,check_rank_signatures
    one=startup_signature({'group_size':4},{'weights':'fixed'},b'original dataset')
    check_rank_signatures([one,copy.deepcopy(one)])
    two=startup_signature({'group_size':4},{'weights':'fixed'},b'changed dataset')
    with pytest.raises(ValueError):check_rank_signatures([one,two])
