"""Evaluate complete checkpoints with the frozen course evaluator."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aircraft_rl.evaluate import evaluation_sources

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


def main():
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
    sources = evaluation_sources()
    root = Path(__file__).resolve().parents[1] / "aircraft_rl"
    hashes = {k: hashlib.md5((root / k).read_bytes()).hexdigest() for k in sources}
    if hashes != FROZEN_MD5:
        raise ValueError("Evaluator files differ from the frozen course release")
    print("Frozen evaluator MD5", hashes, flush=True)

    def evaluate(split, step=None, *, method="model", label=None, seed=123, gpu=0, read_only=False):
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
            cmd = [sys.executable, "-m", "aircraft_rl.evaluate", "--method", method,
                   "--data", str(task_file), "--revision", REVISION, "--seed", str(seed),
                   "--output", str(dest)]
            if adapter:
                cmd.extend(("--adapter", str(adapter)))
            subprocess.run(cmd, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[gpu]))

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
        if args.workers > len(devices):
            parser.error("workers exceeds visible device count")
        def sweep(gpu):
            for step in list(STEPS)[gpu::args.workers]:
                evaluate("val", step, gpu=gpu)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(sweep, range(args.workers)))

    scores = {step: evaluate("val", step, read_only=True) for step in STEPS}
    best = max(scores, key=scores.get)
    print(json.dumps({"run": tag, "validation": scores, "selected": best}), flush=True)
    if args.stage in ("test", "all"):
        for step in sorted({best} if tag == "verllr" else {best, 100}):
            evaluate("test", step)


if __name__ == "__main__":
    main()
