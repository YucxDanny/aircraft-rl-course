"""Equivalence and audit regression tests for batched training and persistent sharded evaluation."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from aircraft_rl.compare import load_paired
from aircraft_rl.config import validate_config
from aircraft_rl.data import make_tasks, parse_tasks
from aircraft_rl.objective import loss_denominator, training_rewards, turn_advantages, verl_token_terms
from aircraft_rl.policy import action_logprobs, set_policy_train_mode
from aircraft_rl.rollout_batched import batched_action_logprobs, pack_microbatches, rollout_groups
from aircraft_rl.train import verl_update
from scripts.check_training_run import audit


def _load_launch_evaluate():
    path = Path(__file__).resolve().parents[1] / "launch" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("launch_evaluate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("arch", ["qwen3", "gpt2"])
def test_batched_action_logprobs_matches_serial_forward_and_backward(arch):
    torch.manual_seed(123)
    if arch == "qwen3":
        cfg = Qwen3Config(
            vocab_size=48, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0)
        cfg._attn_implementation = "sdpa"
        base = Qwen3ForCausalLM(cfg)
    else:
        cfg = GPT2Config(
            vocab_size=48, n_positions=64, n_embd=16, n_layer=2, n_head=2,
            resid_pdrop=0.0, attn_pdrop=0.0, embd_pdrop=0.0, pad_token_id=0)
        cfg._attn_implementation = "sdpa"
        base = GPT2LMHeadModel(cfg)

    m_serial = get_peft_model(
        copy.deepcopy(base).float(),
        LoraConfig(r=2, lora_alpha=4, target_modules="all-linear", lora_dropout=0.0, task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, p in m_serial.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.05)
    m_batch = copy.deepcopy(m_serial)
    m_serial.eval()
    m_batch.eval()

    # Include real pad_id (0) inside prompts as well as unequal prompt and action lengths.
    items = [
        (torch.tensor([[0, 5, 6, 7, 8]]), 3),            # prompt=3, action=2
        (torch.tensor([[3, 0, 9, 10, 11, 12, 13, 14]]), 4),  # prompt=4, action=4
        (torch.tensor([[4, 5, 15]]), 2),                  # prompt=2, action=1
        (torch.tensor([[0, 5, 6, 7, 8]]), 3),            # exact duplicate of item 0
    ]
    weights = [0.7, -1.3, 0.5, 0.2]
    temperature = 0.8

    serial_outs = []
    for (ids, pl), w in zip(items, weights):
        out = action_logprobs(m_serial, ids, pl, temperature)
        serial_outs.append(out.detach())
        (out.sum() * w).backward()

    sliced_widths = []
    lm_head = m_batch.get_base_model().lm_head
    hook = lm_head.register_forward_pre_hook(lambda _, args: sliced_widths.append(args[0].shape[1]))
    try:
        batch_outs = batched_action_logprobs(m_batch, items, "cpu", temperature=temperature, pad_id=0, max_tokens=20)
    finally:
        hook.remove()

    # Max action length is 4, so lm_head never sees more than 4+1=5 positions per row.
    assert all(w <= 5 for w in sliced_widths)
    loss = sum(out.sum() * w for out, w in zip(batch_outs, weights))
    loss.backward()

    for got, want in zip(batch_outs, serial_outs):
        torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(m_serial.named_parameters(), m_batch.named_parameters()):
        assert n1 == n2
        if p1.requires_grad:
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-6, rtol=1e-5)

    # Deduplication skips the duplicate row in no_grad mode and matches single-row bitwise when all rows match.
    calls = []
    hook2 = lm_head.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[0]))
    try:
        with torch.no_grad():
            dedup_outs = batched_action_logprobs(
                m_batch, items, "cpu", temperature=temperature, pad_id=0, deduplicate=True)
            identical = batched_action_logprobs(
                m_batch, [items[1], items[1], items[1]], "cpu", temperature=temperature, pad_id=0, deduplicate=True)
    finally:
        hook2.remove()
    with torch.no_grad():
        single_ref = action_logprobs(m_batch, items[1][0], items[1][1], temperature)
    assert calls == [3, 1]
    for got, want in zip(dedup_outs, serial_outs):
        torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-5)
    for got in identical:
        assert torch.equal(got, single_ref)


def test_pack_microbatches_respects_budget_and_sorts_lengths():
    lengths = [100, 20, 25, 95, 30]
    chunks = pack_microbatches(lengths, max_tokens=80)
    assert chunks == [[1, 2], [4], [3], [0]]
    for chunk in chunks:
        if len(chunk) > 1:
            assert len(chunk) * max(lengths[i] for i in chunk) <= 80


def _make_action_fixture():
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    for s1 in (0.85, 1.0, 1.15):
        for s2 in (0.85, 1.05):
            act = json.dumps({"span_scale": s1, "wing_area_scale": s2, "tail_area_scale": 0.9}, separators=(",", ":"))
            vocab[act] = len(vocab)
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    tok.chat_template = (
        "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + '\n' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=2048, pad_token_id=0, eos_token_id=1)
    cfg._attn_implementation = "sdpa"
    base = Qwen3ForCausalLM(cfg)
    return base, tok, make_tasks(6, 11, "t")


def test_rollout_groups_batched_ref_and_collect_ref_false():
    base, tok, tasks = _make_action_fixture()
    model = get_peft_model(
        base.float(),
        LoraConfig(r=2, lora_alpha=4, target_modules="all-linear", lora_dropout=0.0, task_type="CAUSAL_LM"))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(std=0.1)

    ref_calls = []
    orig_forward = model.get_base_model().forward

    def spy_forward(*args, **kwargs):
        if model.active_adapters and getattr(model.base_model, "disable_adapter_layers", False):
            ref_calls.append(1)
        return orig_forward(*args, **kwargs)

    set_seed(99)
    groups_ref = rollout_groups(model, tok, tasks[:2], 2, 2, 2, 2048, "cpu", temperature=0.9, collect_ref=True)
    for group in groups_ref:
        for ep in group:
            for rec in ep["records"]:
                with torch.no_grad(), model.disable_adapter():
                    want = action_logprobs(model, rec["ids"], rec["prompt_length"], 0.9)
                torch.testing.assert_close(rec["ref"], want, atol=1e-6, rtol=1e-5)

    lm_calls = []
    hook = model.get_base_model().lm_head.register_forward_pre_hook(lambda _, a: lm_calls.append(a[0].shape[0]))
    try:
        set_seed(99)
        groups_noref = rollout_groups(model, tok, tasks[:2], 2, 2, 2, 2048, "cpu", temperature=0.9, collect_ref=False)
    finally:
        hook.remove()
    # Only generate() calls lm_head when collect_ref=False (zero reference forward passes).
    for group in groups_noref:
        for ep in group:
            for rec in ep["records"]:
                assert rec["ref"].shape == rec["old"].shape and torch.equal(rec["ref"], torch.zeros_like(rec["old"]))


def _serial_verl_reference(cfg, acc, model, unwrapped, optimizer, trainable, tok, tasks, step):
    """Exact original serial verl_update implementation for numerical comparison."""
    import random
    P, G, T = cfg["prompts_per_rank"], cfg["group_size"], cfg["turns"]
    base = (step * acc.num_processes + acc.process_index) * P
    episodes, advantages = [], []
    train_rewards, kept_groups = [], []
    dynamic = cfg.get("dynamic_sampling", False)
    step_tasks = [random.Random(cfg["seed"] + base + p).choice(tasks) for p in range(P)]
    step_groups = rollout_groups(
        unwrapped, tok, step_tasks, G, T, cfg["max_new_tokens"],
        cfg["context_tokens"], acc.device, cfg["temperature"], collect_ref=True)
    for p in range(P):
        group = step_groups[p]
        episodes += group
        returns = training_rewards(group, cfg.get("reward_mode", "score"), cfg.get("constraint_lambda", 0.5), T)
        advantages.extend(turn_advantages(returns, cfg.get("advantage_norm", "std")).tolist())
        group_rewards = [row[0] for row in returns]
        train_rewards.extend(group_rewards)
        kept_groups.append(len(set(group_rewards)) > 1)
    set_policy_train_mode(model)
    behavior_delta = 0.0
    with torch.no_grad():
        for ep in episodes:
            for rec in ep["records"]:
                ids = rec["ids"].to(acc.device)
                old = action_logprobs(unwrapped, ids, rec["prompt_length"], cfg["temperature"]).float()
                rollout_old = rec["old"].to(acc.device).float()
                behavior_delta = max(behavior_delta, (old - rollout_old).abs().max().item())
                rec["old"] = old.to(device=rec["old"].device, dtype=rec["old"].dtype)
    E = len(episodes)
    M = cfg["mini_batches"]
    size = E // M
    updates = cfg["ppo_epochs"] * M
    loss_sum = kl_sum = gradient_norm = 0.0
    clipped_tokens = total_tokens = 0.0
    counts = [sum(r["ids"].shape[1] - r["prompt_length"] for r in ep["records"]) for ep in episodes]
    kept = [not dynamic or kept_groups[i // G] for i in range(E)]
    for _ in range(cfg["ppo_epochs"]):
        for m in range(M):
            pairs = [(i, t) for i in range(m * size, (m + 1) * size) for t in range(T)]
            batch = slice(m * size, (m + 1) * size)
            tokens = sum(counts[batch])
            denom = loss_denominator(counts[batch], kept[batch], T, cfg["max_new_tokens"], cfg.get("loss_agg", "token-mean"))
            optimizer.zero_grad()
            for i, t in pairs:
                rec = episodes[i]["records"][t]
                new = action_logprobs(model, rec["ids"].to(acc.device), rec["prompt_length"], cfg["temperature"])
                terms, kl, clipped = verl_token_terms(
                    new, rec["old"].to(acc.device), rec["ref"].to(acc.device),
                    advantages[i][t], cfg["beta"], cfg["clip_epsilon"],
                    cfg.get("clip_ratio_c", 3.0), cfg.get("clip_epsilon_high"))
                loss = terms.sum() / denom if denom else terms.sum() * 0
                acc.backward(loss)
                loss_sum += loss.detach().float().item() / updates
                kl_sum += kl.detach().sum().item() / tokens / updates
                clipped_tokens += clipped.sum().item()
                total_tokens += clipped.numel()
            norm = acc.clip_grad_norm_(trainable, 1.0)
            gradient_norm += norm.item() / updates
            optimizer.step()
    return dict(loss_sum=loss_sum, kl_sum=kl_sum, gradient_norm=gradient_norm,
                behavior_delta=behavior_delta, clipfrac=clipped_tokens / total_tokens)


@pytest.mark.parametrize("variant_updates", [
    dict(beta=0.02, dynamic_sampling=False, reward_mode="score", ppo_epochs=1),
    dict(beta=0.0, dynamic_sampling=True, clip_epsilon_high=0.28, reward_mode="score", ppo_epochs=1),
    dict(beta=0.02, dynamic_sampling=False, reward_mode="turn", ppo_epochs=2),
])
def test_verl_update_matches_serial_reference(variant_updates):
    base, tok, tasks = _make_action_fixture()
    cfg = dict(
        seed=42, steps=1, group_size=2, turns=2, max_new_tokens=1, context_tokens=2048,
        learning_rate=1e-3, beta=0.02, clip_epsilon=0.2, temperature=1.0, ppo_epochs=1,
        lora_rank=2, lora_alpha=4, save_every=1, precision="no", gradient_checkpointing=False,
        objective="verl", prompts_per_rank=2, mini_batches=2, clip_ratio_c=3.0,
        batched_rollout=True, train_micro_tokens=64,
    )
    cfg.update(variant_updates)
    set_seed(777)
    init_peft = get_peft_model(
        copy.deepcopy(base).float(),
        LoraConfig(r=2, lora_alpha=4, target_modules="all-linear", lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    with torch.no_grad():
        for n, p in init_peft.named_parameters():
            if "lora_B" in n:
                p.fill_(0.02)

    def build():
        acc = Accelerator(cpu=True)
        m = copy.deepcopy(init_peft)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=cfg["learning_rate"])
        m, opt = acc.prepare(m, opt)
        return acc, m, acc.unwrap_model(m), opt, [p for p in m.parameters() if p.requires_grad]

    acc1, m1, u1, opt1, tr1 = build()
    set_seed(cfg["seed"])
    got = verl_update(cfg, acc1, m1, u1, opt1, tr1, tok, tasks, 0)

    acc2, m2, u2, opt2, tr2 = build()
    set_seed(cfg["seed"])
    want = _serial_verl_reference(cfg, acc2, m2, u2, opt2, tr2, tok, tasks, 0)

    for key in ("loss_sum", "kl_sum", "gradient_norm", "behavior_delta", "clipfrac"):
        assert got[key] == pytest.approx(want[key], rel=1e-4, abs=1e-6), key
    for p_got, p_want in zip(tr1, tr2):
        torch.testing.assert_close(p_got, p_want, atol=1e-6, rtol=1e-5)


def test_end_to_end_verl_dapo_run_passes_audit_and_persistent_worker_pool_matches(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1",
               ACCELERATE_USE_CPU="true", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    fixture = tmp_path / "fixture"
    subprocess.run([sys.executable, "-m", "scripts.make_integration_fixture", "--root", str(fixture)],
                   env=env, check=True)
    tasks = make_tasks(8, 19, "eval")
    task_file = tmp_path / "tasks.jsonl"
    task_file.write_text("".join(json.dumps(t) + "\n" for t in tasks))

    cfg = json.loads((fixture / "split.json").read_text())
    cfg.update(
        data=str(task_file), output=str(tmp_path / "verl-dapo-run"),
        steps=2, save_every=1, turns=2, max_new_tokens=1,
        objective="verl", prompts_per_rank=2, mini_batches=2, clip_ratio_c=3.0,
        beta=0.0, clip_epsilon_high=0.28, dynamic_sampling=True,
        batched_rollout=True, gradient_checkpointing=False,
    )
    cfg_path = tmp_path / "verl_dapo.json"
    cfg_path.write_text(json.dumps(cfg))
    subprocess.run([sys.executable, "-m", "aircraft_rl.train", "--config", str(cfg_path)],
                   env=env, check=True)
    report = audit(cfg["output"], 1, require_signal=True)
    assert report["steps"] == 2 and report["learning_signal_seen"]

    launch_eval = _load_launch_evaluate()
    repo_aircraft = Path(__file__).resolve().parents[1] / "aircraft_rl"
    hashes = {k: hashlib.md5((repo_aircraft / k).read_bytes()).hexdigest() for k in launch_eval.FROZEN_MD5}
    assert hashes == launch_eval.FROZEN_MD5

    pool = launch_eval.ModelWorkerPool(
        ["0", "1"], model=str(fixture / "model"), revision=None, context_tokens=4096, device="cpu")
    try:
        for label, adapter in [
            ("ckpt1", Path(cfg["output"]) / "checkpoint-1/adapter"),
            ("base", None),
            ("ckpt2", Path(cfg["output"]) / "checkpoint-2/adapter"),
        ]:
            pooled_dir = tmp_path / f"pooled-{label}"
            pool.run_evaluation(
                pooled_dir, task_file, tasks, method="model", adapter=adapter,
                seed=77, turns=2, max_new_tokens=1)
            serial_dir = tmp_path / f"serial-{label}"
            cmd = [
                sys.executable, "-m", "aircraft_rl.evaluate", "--method", "model",
                "--model", str(fixture / "model"), "--device", "cpu",
                "--data", str(task_file), "--seed", "77", "--turns", "2",
                "--max-new-tokens", "1", "--output", str(serial_dir),
            ]
            if adapter is not None:
                cmd.extend(["--adapter", str(adapter)])
            subprocess.run(cmd, env=env, check=True)
            assert (pooled_dir / "episodes.jsonl").read_text() == (serial_dir / "episodes.jsonl").read_text()
            assert json.loads((pooled_dir / "summary.json").read_text())["metrics"] == json.loads(
                (serial_dir / "summary.json").read_text())["metrics"]

        rows = load_paired([tmp_path / "pooled-base", tmp_path / "pooled-ckpt2"])
        assert len(rows) == 2 and len(rows[0]) == 8
    finally:
        pool.close()


def test_all_release_configs_pass_validation():
    configs_root = Path(__file__).resolve().parents[1] / "configs"
    for path in sorted(configs_root.rglob("*.json")):
        validate_config(json.loads(path.read_text()))
