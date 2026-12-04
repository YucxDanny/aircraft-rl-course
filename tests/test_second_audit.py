import json
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,AutoTokenizer
from peft import LoraConfig,get_peft_model
from aircraft_rl.env import AircraftEnv
from aircraft_rl.data import make_tasks
from aircraft_rl.policy import action_logprobs
from aircraft_rl.provenance import training_identity,check_identity

def test_model_huge_integer_and_deep_json_are_invalid_actions():
    env=AircraftEnv(make_tasks(1,42,'t')[0]);initial=env.design
    huge='{"span_scale":'+('9'*400)+',"wing_area_scale":1,"tail_area_scale":1}'
    assert env.step(huge)['action_error']
    assert env.step('['*1500+'0'+']'*1500)['action_error']
    assert env.invalid==2 and env.design==initial

def test_qwen3_bf16_checkpointed_lora_backward():
    torch.manual_seed(42)
    cfg=Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                   num_attention_heads=2,num_key_value_heads=1,head_dim=8)
    model=get_peft_model(Qwen3ForCausalLM(cfg).to(torch.bfloat16),
        LoraConfig(r=2,lora_alpha=4,target_modules='all-linear',task_type='CAUSAL_LM'))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    ids=torch.tensor([[3,4,5,6]])
    model.eval()
    with torch.no_grad():old=action_logprobs(model,ids,2)
    model.train()
    new=action_logprobs(model,ids,2)
    torch.testing.assert_close(old,new,atol=.02,rtol=.02)
    (-new.mean()).backward()
    assert sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)>0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

def test_checkpoint_identity_roundtrip_and_code_changes():
    # A tokenizer stub isolates serialization, including config integer keys.
    class Backend:
        def to_str(self):return '{"vocabulary":"fixed"}'
    class Tokenizer:
        backend_tokenizer=Backend()
        chat_template='fixed'
        special_tokens_map={'eos_token':'<eos>'}
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8))
    current=training_identity(model,Tokenizer())
    saved=json.loads(json.dumps(current));check_identity(saved,current)
    saved['sources']['env.py']='changed reward'
    with pytest.raises(ValueError):check_identity(saved,current)
