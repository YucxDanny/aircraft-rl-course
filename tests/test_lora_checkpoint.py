"""Exercise Accelerate's ordinary and DDP-wrapped state dictionaries on CPU."""
import pytest
import torch
import torch.distributed as dist
from accelerate import Accelerator
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import GPT2Config, GPT2LMHeadModel

from aircraft_rl.train import load_trainable_state, save_trainable_state


@pytest.fixture(params=[False, True], ids=['plain', 'ddp'])
def wrapped(request, tmp_path):
    if not request.param:
        yield False
        return
    dist.init_process_group('gloo', init_method=(tmp_path/'rendezvous').as_uri(),
                            rank=0, world_size=1)
    try:
        yield True
    finally:
        dist.destroy_process_group()


def prepare(wrapped):
    # Reset the seed to reconstruct the exact same frozen base on restore.
    torch.manual_seed(17)
    config = GPT2Config(vocab_size=16, n_positions=16, n_embd=8, n_layer=1, n_head=2)
    model = get_peft_model(GPT2LMHeadModel(config), LoraConfig(
        r=2, target_modules='all-linear', task_type='CAUSAL_LM'))
    if wrapped:
        model = torch.nn.parallel.DistributedDataParallel(model)
    acc = Accelerator(cpu=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    model, optimizer = acc.prepare(model, optimizer)
    acc.register_save_state_pre_hook(save_trainable_state)
    acc.register_load_state_pre_hook(load_trainable_state)
    return acc, model, optimizer


def assert_bits(expected, actual):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(expected.detach().reshape(-1).view(torch.uint8),
                       actual.detach().reshape(-1).view(torch.uint8))


def test_accelerate_lora_checkpoint_round_trip(tmp_path, wrapped):
    acc, model, opt = prepare(wrapped)
    ids = torch.tensor([[1, 3, 7, 2]])
    for _ in range(2):
        opt.zero_grad()
        acc.backward(model(input_ids=ids, labels=ids).loss)
        opt.step()
    path = tmp_path/'state'
    acc.save_state(path)
    saved = load_file(str(path/'model.safetensors'))
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    assert saved.keys() == trainable.keys()
    assert saved and all(k.startswith('module.') == wrapped for k in saved)
    for key in saved:
        assert_bits(trainable[key], saved[key])

    restored, new_model, new_opt = prepare(wrapped)
    assert any(not torch.equal(p, saved[k]) for k, p in new_model.named_parameters() if k in saved)
    assert not new_opt.state_dict()['state']
    restored.load_state(path)
    for key, param in new_model.named_parameters(remove_duplicate=False):
        assert_bits(model.get_parameter(key), param)
    expected, actual = opt.state_dict(), new_opt.state_dict()
    assert expected['param_groups'] == actual['param_groups']
    assert expected['state'] and expected['state'].keys() == actual['state'].keys()
    for key, slots in expected['state'].items():
        assert slots.keys() == actual['state'][key].keys()
        for slot, tensor in slots.items():
            assert_bits(tensor, actual['state'][key][slot])


@pytest.mark.parametrize('damage', ['missing_trainable', 'included_frozen', 'unknown_key'])
def test_load_rejects_invalid_model_keys(tmp_path, damage):
    acc, model, _ = prepare(False)
    state = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    if damage == 'missing_trainable':
        bad_key = next(iter(state))
        del state[bad_key]
    elif damage == 'included_frozen':
        bad_key, frozen = next((k, p) for k, p in model.named_parameters() if not p.requires_grad)
        state[bad_key] = frozen.detach().clone()
    else:
        bad_key = 'unknown.weight'
        state[bad_key] = torch.ones(1)
    save_file(state, str(tmp_path/'model.safetensors'))
    with pytest.raises(ValueError, match='Invalid trainable checkpoint') as error:
        acc.load_state(tmp_path)
    assert bad_key in str(error.value)
