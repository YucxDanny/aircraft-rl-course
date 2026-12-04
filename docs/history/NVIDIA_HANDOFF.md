> **历史记录，内容已过时（测试数量、卡数、文件名均为当时版本），以仓库根目录 README 为准。**

# NVIDIA 集群运行交接 · 2026-11-20

本次移交的是 Qwen3-4B-Instruct-2507 的三轮参数优化课程实验。训练使用 LoRA + GRPO，教学环境提供奖励。交接包包含源码、配置、测试及运行说明。默认数据可按种子重建，基础模型权重需要另行准备。

**验收状态**　44 项测试已在 CPU 通过。微型 Qwen3 已完成四进程 Gloo 训练、恢复、BF16 更新及 adapter 评测。其 8 项任务的训练前后平均奖励差为零。真实 4B 模型的 CUDA/NCCL、显存、耗时及学习收益待目标集群实测。

## 1. 在持久化工作目录解包

将版本包和同名 .sha256 文件放到一个新目录，执行以下命令。后续命令都从解包后的项目根目录执行。

```bash
sha256sum -c aircraft-rl-course-nvidia-20261120.zip.sha256
unzip -q aircraft-rl-course-nvidia-20261120.zip
cd aircraft-rl-course
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install -e .
python -m aircraft_rl.data --seed 42
sha256sum -c <<'SUMS'
7799e8445243dfdacd03c98422a9603bc10a20b7d13600afaf7d03854da9674f  data/train.jsonl
bf244d42d653dce6236502c6a1124bbf5a8145a701e8f33f6be368ce852666dc  data/val.jsonl
b37ae59bb8f6d8d74c3d64687fb1688b00dc68a45ff31f7ecd29a44006e8cd15  data/test.jsonl
SUMS
python -m pytest -q
```

训练、验证、测试分别为 256、64、128 条。驱动需支持所选 CUDA wheel。若计算节点断网，在可联网且与计算节点兼容的环境准备依赖，并将模型缓存在两端都可读的持久目录。在联网准备阶段运行下面这段，计算节点沿用同一个 HF_HOME。

```bash
export HF_HOME="$PWD/.hf-cache"
python - <<'PY'
import json
from huggingface_hub import snapshot_download
cfg = json.load(open("configs/train.json"))
snapshot_download(cfg["model"], revision=cfg["model_revision"])
PY
```

模型版本固定为 `cdbee75f17c01a7cc42f958dc650907174af0554`。完成缓存后可设置 `HF_HUB_OFFLINE=1`。也可以把完整快照放在本地目录，并统一修改训练配置的 `model` 和评测命令的 `--model`。

## 2. 在分配到的单节点上启动一次

申请同一节点的四张 H100。每卡一份 BF16 基础模型，四个 rank 同步 LoRA 梯度。由调度器设置 GPU 可见范围。启动器会自行创建四个训练进程，批处理脚本只启动一次。Slurm 用户可申请 `--nodes=1 --ntasks=1 --gres=gpu:h100:4`，GPU 名称、分区、账户和时限按本站配置填写。主机内存 64 GB、训练检查点空间约 120 GB 是初始规划值，另计模型缓存和环境空间。

在计算节点进入项目根目录，激活环境。以下命令用新输出目录保存两步运行的证据。

```bash
set -euo pipefail
source .venv/bin/activate
export HF_HOME="$PWD/.hf-cache"
unset ACCELERATE_USE_CPU
mkdir -p logs
nvidia-smi > logs/nvidia-smi.txt
python -m pip freeze > logs/packages.txt
python - <<'PY'
import json
from pathlib import Path
cfg = json.loads(Path("configs/train.json").read_text())
cfg.update(steps=2, save_every=1, output="outputs/gpu-smoke")
Path("configs/gpu-smoke.json").write_text(json.dumps(cfg, indent=2))
PY
bash scripts/train_4gpu.sh --config configs/gpu-smoke.json 2>&1 | tee logs/smoke.log
python -m scripts.check_training_run --run outputs/gpu-smoke --require-signal | tee logs/smoke-audit.json
```

预期为 4 个 rank、2 步、32 条 episode，审计输出 `learning_signal_seen: true`。审计会对照检查点重放轨迹，核对采样和奖励。查看 `metrics.jsonl` 中的非法动作率、同分组率、截断率和首次更新前的 logprob 偏差。两步数据用于判断管线和梯度信号，学习收益由独立测评判断。

## 3. 正式训练与交付

冒烟验收通过后，在同类四卡作业中执行。默认正式训练从基础模型开始，输出目录为 `outputs/grpo`。

```bash
set -euo pipefail
bash scripts/train_4gpu.sh --config configs/train.json 2>&1 | tee logs/train.log
python -m scripts.check_training_run --run outputs/grpo --require-signal | tee logs/train-audit.json
```

先用验证集选择检查点，再在测试集上用相同生成预算评测基础模型和选定 adapter。README 第 5 节给出成对评测与比较命令。在调度器分配的可见卡内使用 `--device cuda:0`。归档提交包摘要、作业号、硬件和软件记录、配置、原始 rollout、指标、选定的完整检查点及两组评测输出。

| 遇到的情况 | 首先检查 |
|---|---|
| CUDA 不可用或卡数不等于 4 | 在计算节点检查作业实际分配、可见设备和 PyTorch wheel。 |
| 下载失败 | 检查计算节点能否读取同一 HF_HOME 和固定 revision 的完整快照。 |
| OOM 或 NCCL 中断 | 保留四个 rank 最早的报错、GPU 占用和调度日志。改变生成预算后用新配置重跑冒烟，并保持各评测组预算一致。 |
| 两步全同分或无有效梯度 | 查看 rollout 的原始 JSON、环境错误、组内奖励和截断率。仅两步未观察到信号时，正式实验的学习效果仍待验证。 |
| 时限中断 | 保留原输出。使用有 complete.json 的完整 checkpoint 恢复，维持相同代码、模型、数据和四卡配置。若日志已有更晚步骤，设置新的 output，从最近完整检查点分支恢复。命令见 README 第 4 节。 |
