"""Evaluate complete checkpoints with the frozen course evaluator."""
import argparse
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import queue
import random
import subprocess
import sys
import time
from pathlib import Path

from aircraft_rl.env import AircraftEnv
from aircraft_rl.evaluate import baseline_action, evaluation_sources, summarize, verified_adapter
from aircraft_rl.runtime import output_lease

STEPS = range(10, 101, 10)
VARIANTS = ("base", "turn", "dapo", "constraint", "drgrpo")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


FROZEN_MD5 = {
    "env.py": "09152ac6f9c8747ac7579f88ea82dedd",
    "policy.py": "b51592e5c78bf93b487cd9031464c0e0",
    "evaluate.py": "0a003aa02409e906919fadc551c18f72",
    "loading.py": "0df0623cc17ad31893740d00fa64ed9e",
}


def read(path):
    return json.loads(path.read_text())


def worker_loop():
    """Persistent single-device evaluator worker: loads base weights once and hot-swaps LoRA adapters."""
    proto_out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    init = json.loads(sys.stdin.readline())
    device = init["device"]
    import torch
    from transformers import set_seed
    from peft import PeftModel
    from aircraft_rl.loading import load_base_model
    from aircraft_rl.policy import rollout
    from aircraft_rl.provenance import check_adapter_base, training_identity

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    base_model, tok = load_base_model(init["model"], dtype, init["context_tokens"], init["revision"])
    base_model = base_model.to(device)
    model_identity = training_identity(base_model, tok, include_weights=True)
    proto_out.write(json.dumps({"status": "ready", "model_identity": model_identity}) + "\n")

    peft_model = None
    active_name = None
    active_path = None
    adapter_seq = 0

    for raw in sys.stdin:
        if not raw.strip():
            continue
        req = json.loads(raw)
        if req["op"] == "close":
            break
        adapter = req["adapter"]
        adapter_identity = None
        if adapter is not None:
            verified_path, training_base, adapter_identity = verified_adapter(adapter)
            check_adapter_base(training_base, model_identity)
            verified_str = str(verified_path)
            if peft_model is None:
                active_name = "adapter_0"
                peft_model = PeftModel.from_pretrained(
                    base_model, verified_path, adapter_name=active_name, torch_device=device
                ).eval()
                active_path = verified_str
            elif active_path != verified_str:
                adapter_seq += 1
                next_name = f"adapter_{adapter_seq}"
                peft_model.load_adapter(verified_path, adapter_name=next_name, torch_device=device)
                peft_model.set_adapter(next_name)
                peft_model.delete_adapter(active_name)
                active_name = next_name
                active_path = verified_str
            run_model = peft_model
            ctx = nullcontext()
        else:
            run_model = peft_model if peft_model is not None else base_model
            ctx = peft_model.disable_adapter() if peft_model is not None else nullcontext()

        rows = []
        with ctx:
            for idx, task in zip(req["indices"], req["tasks"]):
                set_seed(req["seed"] + idx)
                episode = rollout(
                    run_model, tok, task, req["turns"], req["max_new_tokens"],
                    req["context_tokens"], device, temperature=req["temperature"],
                    collect_logprobs=False, greedy=req["greedy"])
                episode.pop("records")
                rows.append([idx, dict(task_id=task["id"], turns=req["turns"], **episode)])
        proto_out.write(json.dumps({
            "status": "ok", "rows": rows, "adapter_identity": adapter_identity
        }) + "\n")
    proto_out.close()


class ModelWorkerPool:
    """Lazily spawned pool of persistent per-GPU evaluation workers with dynamic task sharding."""

    def __init__(self, devices, *, model=MODEL, revision=REVISION, context_tokens=4096, device="cuda:0"):
        self.devices = list(devices)
        self.model = model
        self.revision = revision
        self.context_tokens = context_tokens
        self.device = device
        self._procs = []
        self._idle = queue.Queue()
        self.model_identity = None

    def _ensure_started(self):
        if self._procs:
            return
        repo_root = str(Path(__file__).resolve().parents[1])
        script = str(Path(__file__).resolve())
        for visible_dev in self.devices:
            env = dict(os.environ)
            env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            if self.device != "cpu":
                env["CUDA_VISIBLE_DEVICES"] = str(visible_dev)
            proc = subprocess.Popen(
                [sys.executable, script, "--worker-loop"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
            self._procs.append(proc)
        try:
            init_msg = json.dumps({
                "model": self.model, "revision": self.revision,
                "context_tokens": self.context_tokens, "device": self.device,
            }) + "\n"
            for proc in self._procs:
                proc.stdin.write(init_msg)
                proc.stdin.flush()
            identities = []
            for proc in self._procs:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"Evaluation worker exited early with code {proc.poll()}")
                reply = json.loads(line)
                identities.append(reply["model_identity"])
                self._idle.put(proc)
            if any(ident != identities[0] for ident in identities[1:]):
                raise ValueError("Evaluation workers disagree on base model identity")
            self.model_identity = identities[0]
        except Exception:
            self.close()
            raise

    def run_evaluation(self, dest, task_file, tasks, *, method="model", adapter=None, seed=123,
                       turns=3, greedy=False, max_new_tokens=128, temperature=1.0):
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        sources = evaluation_sources()
        settings = dict(
            method=method, data=str(task_file), output=str(dest), model=self.model,
            adapter=str(adapter) if adapter is not None else None, revision=self.revision,
            turns=turns, seed=seed, limit=None, device=self.device, greedy=greedy,
            max_new_tokens=max_new_tokens, context_tokens=self.context_tokens,
            temperature=temperature)
        with output_lease(dest):
            if any(p.name != ".run.lock" for p in dest.iterdir()):
                raise FileExistsError("Use an empty evaluation output")
            if method in ("initial", "random"):
                rows = []
                for i, task in enumerate(tasks):
                    env = AircraftEnv(task, turns)
                    trace = []
                    rng = random.Random(seed + i)
                    for _ in range(turns):
                        action = json.dumps(baseline_action(method, rng))
                        trace.append(dict(action=action, observation=env.step(action)))
                    episode = dict(reward=env.reward(), invalid=env.invalid,
                                   initial_score=env.initial_score, final=env.observation(), trace=trace)
                    rows.append(dict(task_id=task["id"], turns=turns, **episode))
                model_identity = None
                adapter_identity = None
            elif method == "model":
                self._ensure_started()
                n_workers = len(self._procs)
                chunk_size = max(1, min(16, math.ceil(len(tasks) / (n_workers * 2))))
                shards = [list(range(start, min(start + chunk_size, len(tasks))))
                          for start in range(0, len(tasks), chunk_size)]

                def eval_shard(indices):
                    proc = self._idle.get()
                    try:
                        req = dict(
                            op="shard", adapter=str(adapter) if adapter is not None else None,
                            indices=indices, tasks=[tasks[i] for i in indices],
                            seed=seed, turns=turns, max_new_tokens=max_new_tokens,
                            context_tokens=self.context_tokens, temperature=temperature, greedy=greedy)
                        proc.stdin.write(json.dumps(req) + "\n")
                        proc.stdin.flush()
                        line = proc.stdout.readline()
                        if not line:
                            raise RuntimeError(f"Evaluation worker exited with code {proc.poll()}")
                        return json.loads(line)
                    finally:
                        self._idle.put(proc)

                with ThreadPoolExecutor(max_workers=n_workers) as executor:
                    shard_outputs = list(executor.map(eval_shard, shards))
                indexed = [pair for out in shard_outputs for pair in out["rows"]]
                indexed.sort(key=lambda pair: pair[0])
                rows = [row for _, row in indexed]
                model_identity = self.model_identity
                adapter_identity = shard_outputs[0]["adapter_identity"]
            else:
                raise ValueError(f"Unknown method {method!r}")

            (dest / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            result = dict(settings=settings, metrics=summarize(rows),
                          model_identity=model_identity, adapter_identity=adapter_identity)
            (dest / "summary.json").write_text(json.dumps(result, indent=2))
            (dest / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
            (dest / "evaluator.json").write_text(json.dumps(sources, indent=2))
            (dest / "complete.json").write_text(json.dumps(dict(tasks=len(rows))))
            print(json.dumps(dict(settings=settings, metrics=result["metrics"]), indent=2), flush=True)

    def close(self):
        procs, self._procs = self._procs, []
        for proc in procs:
            try:
                if proc.poll() is None and proc.stdin:
                    proc.stdin.write(json.dumps({"op": "close"}) + "\n")
                    proc.stdin.flush()
            except OSError:
                pass
        for proc in procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--worker-loop":
        worker_loop()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("val", "test", "all", "baselines", "seeds", "watch"))
    parser.add_argument("run", nargs="?", default="verllr",
                        choices=("verllr", *VARIANTS))
    parser.add_argument("steps", nargs="*", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if any(step not in STEPS for step in args.steps):
        parser.error("checkpoint steps must be multiples of 10 from 10 through 100")
    if args.workers < 1 or (args.steps and args.stage != "watch"):
        parser.error("use positive workers and pass explicit steps only for watch")
    if args.stage == "seeds" and args.run != "verllr":
        parser.error("the archived seed check is for verllr")

    out = Path(os.environ["OUT_DIR"])
    evaluations = Path(os.environ["EVAL_DIR"])
    data = Path(os.environ["DATA_DIR"])
    tag = "verllr" if args.run == "verllr" else f"v3x6-{args.run}"
    run = out / ("grpo-2gpu-verl-lr5e5" if args.run == "verllr" else tag)
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible is not None else list(map(str, range(args.workers)))
    if args.workers > len(devices):
        parser.error("workers exceeds visible device count")
    sources = evaluation_sources()
    root = Path(__file__).resolve().parents[1] / "aircraft_rl"
    hashes = {k: hashlib.md5((root / k).read_bytes()).hexdigest() for k in sources}
    if hashes != FROZEN_MD5:
        raise ValueError("Evaluator files differ from the frozen course release")
    print("Frozen evaluator MD5", hashes, flush=True)

    pool = ModelWorkerPool(devices[:args.workers])
    try:
        def evaluate(split, step=None, *, method="model", label=None, seed=123, read_only=False):
            label = label or f"{tag}-ckpt{step}"
            suffix = "" if seed == 123 else f"-seed{seed}"
            dest = evaluations / f"eval-{label}-{split}{suffix}"
            task_file = data / f"{split}.jsonl"
            tasks = [json.loads(line) for line in task_file.read_text().splitlines()]
            expected_count = {"val": 64, "test": 128}[split]
            if len(tasks) != expected_count:
                raise ValueError(f"Expected {expected_count} tasks in {task_file}")
            adapter = run / f"checkpoint-{step}/adapter" if step is not None else None
            if not (dest / "complete.json").is_file() and not read_only:
                pool.run_evaluation(dest, task_file, tasks, method=method, adapter=adapter, seed=seed)

            summary = read(dest / "summary.json")
            expected = dict(method=method, seed=seed, model=MODEL, revision=REVISION, turns=3,
                            greedy=False, temperature=1.0, limit=None, context_tokens=4096, max_new_tokens=128)
            if (read(dest / "complete.json") != {"tasks": expected_count}
                    or summary["metrics"]["tasks"] != expected_count
                    or read(dest / "evaluator.json") != sources
                    or any(summary["settings"][k] != v for k, v in expected.items())
                    or [json.loads(x) for x in (dest / "tasks.jsonl").read_text().splitlines()] != tasks):
                raise ValueError(f"Mismatched evaluation in {dest}; use a fresh EVAL_DIR")
            identity = None
            if adapter:
                identity = {"step": step}
                for key, name in (("config_sha256", "adapter_config.json"),
                                  ("weights_sha256", "adapter_model.safetensors")):
                    digest = hashlib.sha256()
                    with (adapter / name).open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1 << 20), b""):
                            digest.update(chunk)
                    identity[key] = digest.hexdigest()
            if summary["adapter_identity"] != identity:
                raise ValueError(f"Adapter differs from completed evaluation {dest}")
            score = summary["metrics"]["reward"]
            if not math.isfinite(score):
                raise ValueError(f"Invalid reward in {dest}")
            return score

        if args.stage == "baselines":
            for split in ("val", "test"):
                for method in ("initial", "random", "model"):
                    evaluate(split, method=method, label="base" if method == "model" else method)
            return
        if args.stage == "seeds":
            for step in (80, 90):
                for seed in (1, 2):
                    evaluate("val", step, seed=seed)
            return
        if args.stage == "watch":
            for step in args.steps or STEPS:
                while not (run / f"checkpoint-{step}/complete.json").is_file():
                    time.sleep(30)
                evaluate("val", step)
            return

        if args.stage in ("val", "all"):
            for step in STEPS:
                evaluate("val", step)

        scores = {step: evaluate("val", step, read_only=True) for step in STEPS}
        best = max(scores, key=scores.get)
        print(json.dumps({"run": tag, "validation": scores, "selected": best}), flush=True)
        if args.stage in ("test", "all"):
            for step in sorted({best} if tag == "verllr" else {best, 100}):
                evaluate("test", step)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
