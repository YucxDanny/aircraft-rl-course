import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,GPT2Config,GPT2LMHeadModel
from peft import LoraConfig,get_peft_model
from aircraft_rl.runtime import output_lease
from aircraft_rl.train import validate_output
from aircraft_rl.policy import action_logprobs,set_policy_train_mode
from aircraft_rl.provenance import complete_checkpoint,validate_checkpoint,required_checkpoint_files

def test_output_lease_excludes_other_process_and_survives_stale_file(tmp_path):
    code='from aircraft_rl.runtime import output_lease\nwith output_lease('+repr(str(tmp_path))+'):\n print("acquired")\n'
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    with output_lease(tmp_path):
        validate_output(tmp_path)
        result=subprocess.run([sys.executable,'-c',code],env=env,text=True,capture_output=True)
        assert result.returncode!=0 and 'owned by another process' in result.stderr
    result=subprocess.run([sys.executable,'-c',code],env=env,text=True,capture_output=True)
    assert result.returncode==0 and 'acquired' in result.stdout

def test_functional_qwen_dropout_is_disabled_without_losing_checkpointing():
    torch.manual_seed(42)
    config=Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                      num_attention_heads=2,num_key_value_heads=1,head_dim=8,attention_dropout=.8)
    model=get_peft_model(Qwen3ForCausalLM(config),LoraConfig(r=2,target_modules='all-linear',task_type='CAUSAL_LM'))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    ids=torch.tensor([[3,4,5,6,7,8]])
    model.eval()
    with torch.no_grad():old=action_logprobs(model,ids,2)
    set_policy_train_mode(model)
    assert model.training and model.is_gradient_checkpointing
    new=action_logprobs(model,ids,2)
    torch.testing.assert_close(new,old)
    (-new.mean()).backward()
    assert sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)>0

def test_existing_checkpoint_file_modified_in_place_is_rejected(tmp_path):
    for name in required_checkpoint_files(1):
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
    (tmp_path/'trainer.json').write_text('{"step":1,"world_size":1}')
    complete_checkpoint(tmp_path,1,1);validate_checkpoint(tmp_path,1)
    (tmp_path/'adapter/adapter_model.safetensors').write_text('changed')
    with pytest.raises(ValueError,match='content changed'):validate_checkpoint(tmp_path,1)

def test_gpt2_sdpa_functional_dropout_is_disabled():
    torch.manual_seed(42)
    config=GPT2Config(vocab_size=32,n_embd=16,n_layer=1,n_head=2,
                      attn_pdrop=.8,resid_pdrop=.5,embd_pdrop=.5)
    config._attn_implementation='sdpa'
    model=get_peft_model(GPT2LMHeadModel(config),LoraConfig(r=2,target_modules='all-linear',task_type='CAUSAL_LM'))
    ids=torch.tensor([[3,4,5,6]])
    model.eval()
    with torch.no_grad():old=action_logprobs(model,ids,2)
    set_policy_train_mode(model)
    torch.testing.assert_close(action_logprobs(model,ids,2),old)
