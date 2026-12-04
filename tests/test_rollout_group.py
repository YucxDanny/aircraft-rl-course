import itertools

import pytest
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from aircraft_rl import env
from aircraft_rl.data import make_tasks
from aircraft_rl.policy import action_logprobs, rollout, rollout_group


@pytest.fixture
def policy():
    vocab = {word: i for i, word in enumerate(
        ['<pad>', '<eos>', '<unk>', 'short', 'long', 'feedback', 'assistant'])}
    backend = Tokenizer(WordLevel(vocab, unk_token='<unk>'))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='<pad>',
                                  eos_token='<eos>', unk_token='<unk>')
    # A real pad-ID token inside the prompt must stay visible to attention.
    tok.chat_template = ("<pad> {% for m in messages %}{{ m.content + ' ' }}{% endfor %}"
                         "{% if add_generation_prompt %}assistant{% endif %}")
    torch.manual_seed(42)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        pad_token_id=0, eos_token_id=[0, 1], max_position_embeddings=2048))
    model = get_peft_model(base.float(), LoraConfig(
        r=2, lora_alpha=4, target_modules='all-linear', lora_dropout=0., task_type='CAUSAL_LM'))
    # Ensure that a reference forward with adapters enabled would fail the comparison.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'lora_B' in name:
                param.normal_(std=.1)
    return model, tok, make_tasks(1, 42, 'test')[0]


def test_greedy_matches_individual_rollouts_with_left_padding(policy, monkeypatch):
    model, tok, task = policy
    # Identical greedy policies and deterministic envs cannot diverge on their
    # own. Supply different feedback after turn one in BOTH paths.
    feedback = itertools.cycle(['short', 'long feedback feedback'])

    class FeedbackEnv(env.AircraftEnv):
        def __init__(self, *args):
            super().__init__(*args)
            self.feedback = next(feedback)

        def step(self, text):
            return dict(super().step(text), feedback=self.feedback)

    monkeypatch.setattr(env, 'AircraftEnv', FeedbackEnv)
    kwargs = dict(turns=3, max_new_tokens=4, context_tokens=2048, device='cpu',
                  greedy=True, collect_logprobs=False)
    expected = [rollout(model, tok, task, **kwargs) for _ in range(2)]
    prompt_masks = []

    def check_positions(module, args, inputs):
        mask = inputs['attention_mask']
        positions = inputs['position_ids']
        # Inspect what Qwen3 actually receives on prefill AND cached decode.
        width = inputs['input_ids'].shape[1]
        valid = mask[:, -width:].bool()
        assert torch.equal(positions[valid], (mask.cumsum(-1) - 1)[:, -width:][valid])
        if width > 1:
            prompt_masks.append(mask.clone())

    with model.get_base_model().register_forward_pre_hook(check_positions, with_kwargs=True):
        actual = rollout_group(model, tok, task, 2, **kwargs)
    assert len(prompt_masks) == 3
    assert prompt_masks[0].all()
    assert not prompt_masks[1][0, 0] and prompt_masks[1][1].all()
    for got, want in zip(actual, expected):
        assert {k: v for k, v in got.items() if k != 'records'} == {
            k: v for k, v in want.items() if k != 'records'}
        for record, single in zip(got['records'], want['records']):
            assert record.keys() == single.keys() == {'ids', 'prompt_length'}
            assert record['prompt_length'] == single['prompt_length']
            assert torch.equal(record['ids'], single['ids'])


def test_sampled_scores_and_first_stop_including_pad(policy, monkeypatch):
    model, tok, task = policy
    # Control only the draws. Qwen's logits, temperature, stopping and post-EOS
    # padding still pass through the real Transformers generation loop.
    draws = itertools.cycle([[0, 3, 4, 5], [4, 1, 3, 3], [4, 4, 0, 3]])
    monkeypatch.setattr(torch, 'multinomial', lambda probs, num_samples:
                        torch.tensor(next(draws), device=probs.device)[:, None])
    temperature = .7
    episodes = rollout_group(model, tok, task, 4, 2, 3, 2048, 'cpu', temperature)
    assert len({ep['records'][1]['prompt_length'] for ep in episodes}) > 1
    for episode, tokens in zip(episodes, [[0], [3, 1], [4, 3, 0], [5, 3, 3]]):
        for record, turn in zip(episode['records'], episode['trace']):
            ids, boundary = record['ids'], record['prompt_length']
            assert ids.shape == (1, boundary + len(tokens))
            assert ids[0, boundary:].tolist() == tokens
            assert turn['generated_tokens'] == len(tokens)
            assert turn['token_cap_reached'] is (tokens[-1] not in (0, 1))
            assert turn['action'] == tok.decode(tokens, skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)
            with torch.no_grad():
                recomputed = action_logprobs(model, ids, boundary, temperature)
                with model.disable_adapter():
                    reference = action_logprobs(model, ids, boundary, temperature)
            assert record['old'].shape == record['ref'].shape == (1, len(tokens))
            torch.testing.assert_close(record['old'], recomputed, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(record['ref'], reference, atol=0, rtol=0)
