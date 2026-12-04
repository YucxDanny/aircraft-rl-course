"""Synthetic-reward DDP audit: nonzero update == single-process global mean.

Run with torchrun --standalone --nproc_per_node=4 -m scripts.verify_ddp_update.
This is an optimization correctness check, not an aircraft learning result.
"""
from contextlib import nullcontext
import copy
import torch
from accelerate import Accelerator,DistributedDataParallelKwargs
from peft import LoraConfig,get_peft_model
from transformers import GPT2Config,GPT2LMHeadModel
from aircraft_rl.policy import action_logprobs
from aircraft_rl.objective import token_loss

def make_model():
    torch.manual_seed(42)
    model=get_peft_model(GPT2LMHeadModel(GPT2Config(vocab_size=16,n_positions=32,
        n_embd=16,n_layer=1,n_head=2,resid_pdrop=0,attn_pdrop=0,embd_pdrop=0)),
        LoraConfig(r=2,lora_alpha=4,target_modules='all-linear',task_type='CAUSAL_LM'))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return model

def term(model,unwrapped,ids,adv):
    with torch.no_grad():
        old=action_logprobs(unwrapped,ids,2)
        with unwrapped.disable_adapter():ref=action_logprobs(unwrapped,ids,2)
    new=action_logprobs(model,ids,2)
    terms,_=token_loss(new,old,ref,adv,.02,.2)
    return terms.sum()

def main():
    acc=Accelerator(mixed_precision='no',kwargs_handlers=[
        DistributedDataParallelKwargs(find_unused_parameters=False,broadcast_buffers=False)])
    model=make_model();initial=copy.deepcopy(model.state_dict())
    model=acc.prepare(model);unwrapped=acc.unwrap_model(model)
    model.train()
    # Two unequal-length turns per rank, normalized jointly as one episode.
    def sequences(rank):
        return [torch.tensor([[3,4,5+rank,6]],device=acc.device),
                torch.tensor([[3,4,7+rank,8,9]],device=acc.device)]
    for i,ids in enumerate(sequences(acc.process_index)):
        with (acc.no_sync(model) if i==0 else nullcontext()):
            acc.backward(term(model,unwrapped,ids,1. if acc.process_index%2==0 else -1.)/5)
    expected=make_model().to(acc.device);expected.load_state_dict(initial);expected.train()
    for rank in range(acc.num_processes):
        for ids in sequences(rank):
            loss=term(expected,expected,ids,1. if rank%2==0 else -1.)/5/acc.num_processes
            loss.backward()
    actual=dict(unwrapped.named_parameters());reference=dict(expected.named_parameters())
    norm=0.
    for name,p in actual.items():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(),name
            torch.testing.assert_close(p.grad,reference[name].grad,rtol=2e-4,atol=2e-6)
            norm+=p.grad.abs().sum().item()
    assert norm>0
    optimizer=torch.optim.SGD((p for p in model.parameters() if p.requires_grad),lr=.01)
    optimizer.step()
    assert any(not torch.equal(initial[name].to(p.device),p) for name,p in actual.items() if p.requires_grad)
    vector=torch.cat([p.detach().flatten() for p in actual.values() if p.requires_grad])
    copies=acc.gather(vector).reshape(acc.num_processes,-1)
    for row in copies:torch.testing.assert_close(row,copies[0],rtol=0,atol=0)
    acc.print(f'PASS: {acc.num_processes} ranks, nonzero gradient, global-mean equivalence, identical updated adapters')

if __name__=='__main__':main()
