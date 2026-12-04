"""Offline end-to-end gradient test with synthetic, explicitly nonengineering rewards."""
import torch
from peft import LoraConfig,get_peft_model
from transformers import GPT2Config,GPT2LMHeadModel
from aircraft_rl.policy import action_logprobs
from aircraft_rl.objective import group_advantages,token_loss
from aircraft_rl.policy import generation_config
from types import SimpleNamespace

def test_real_adapter_update_and_prompt_mask():
    torch.manual_seed(42)
    model=get_peft_model(GPT2LMHeadModel(GPT2Config(vocab_size=12,n_positions=32,
        n_embd=16,n_layer=1,n_head=2,resid_pdrop=0,attn_pdrop=0,embd_pdrop=0)),
        LoraConfig(r=2,lora_alpha=4,target_modules='all-linear',task_type='CAUSAL_LM'))
    model.eval()
    sequences=[torch.tensor([[3,4,5,6]]),torch.tensor([[3,4,7,8]])]
    advantages=group_advantages([1.,0.])
    trainable=[p for p in model.parameters() if p.requires_grad]
    before=[p.detach().clone() for p in trainable]
    optimizer=torch.optim.AdamW(trainable,lr=.01)
    optimizer.zero_grad()
    for ids,advantage in zip(sequences,advantages):
        with torch.no_grad():
            old=action_logprobs(model,ids,2)
            with model.disable_adapter():ref=action_logprobs(model,ids,2)
        new=action_logprobs(model,ids,2)
        assert new.shape==(1,2) # excludes both prompt tokens
        loss,_=token_loss(new,old,ref,advantage,.02,.2)
        (loss.mean()/2).backward()
    assert all(torch.isfinite(p.grad).all() for p in trainable if p.grad is not None)
    assert sum(p.grad.abs().sum() for p in trainable if p.grad is not None)>0
    optimizer.step()
    assert any(not torch.equal(a,p) for a,p in zip(before,trainable))

def test_generation_scores_match_training_logprobs():
    torch.manual_seed(7)
    model=GPT2LMHeadModel(GPT2Config(vocab_size=12,n_positions=32,n_embd=16,
        n_layer=1,n_head=2,resid_pdrop=0,attn_pdrop=0,embd_pdrop=0,eos_token_id=11,pad_token_id=0))
    model.eval()
    # Deliberately hostile inherited settings must not change the behavior policy.
    model.generation_config.repetition_penalty=3.
    model.generation_config.suppress_tokens=[1,2,3]
    cfg=generation_config(SimpleNamespace(pad_token_id=0,eos_token_id=11),4,.7,False)
    with torch.no_grad():
        out=model.generate(torch.tensor([[3,4]]),generation_config=cfg,
                           use_model_defaults=False,return_dict_in_generate=True,output_scores=True)
        selected=torch.stack([s.log_softmax(-1).gather(-1,out.sequences[:,2+i,None]).squeeze(-1)
                              for i,s in enumerate(out.scores)],dim=1)
        recomputed=action_logprobs(model,out.sequences,2,.7)
    torch.testing.assert_close(selected,recomputed,atol=1e-6,rtol=1e-5)
