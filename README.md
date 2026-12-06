# Qwen3-4B 用三轮反馈调整飞机参数

这是一个 LoRA + GRPO 课程实验。给定任务质量、飞行速度、翼载和静稳定裕度要求，Qwen3-4B-Instruct-2507 每轮输出三个比例因子，调整翼展、机翼面积与尾翼面积。教学用低阶代理环境返回约束违反项和分数，模型据此作出下一轮决策。结果衡量策略在该代理上的表现，不适用于真实飞机设计、适航或安全判断。

训练、验证、测试分别有 256、64、128 道同分布任务。H100 最终方案在第 80 步取得最高验证奖励，在测试集取得 **0.5490** 平均奖励，88/128 题满足全部约束。

## 目录

| 路径 | 内容 |
|---|---|
| `aircraft_rl/` | 代理环境、采样、GRPO、LoRA 训练、评测和逐题比较 |
| `configs/{h100,rtx5090,archive}/` | 最终方案、五变体与早期配置；顶层三个相对符号链接兼容原脚本和测试 |
| `launch/{h100,rtx5090}/` | 两种机器的环境安装、训练、验证和测试入口 |
| `launch/acp/` | 单机多卡作业表单和 startup script 示例 |
| `data/` | 三个固定划分及种子、条数清单 |
| `scripts/`、`tests/` | 训练证据检查、微型集成流程、CPU 回归与手动 GPU 检查 |
| `analysis/`、`results/` | 原报告分析程序、两份结果 JSON、六张原图 |
| `docs/history/` | 早期审计、集群交接和验证记录；日期与运行状态对应当时版本 |

## 安装环境与缓存权重

在已分配 GPU 的单个 Linux 节点、仓库根目录执行。需要 Bash、Python 3.10、uv，以及支持相应 CUDA wheel 的 NVIDIA 驱动。两个入口分别安装并检查以下环境。

| 训练节点 | PyTorch wheel | Transformers | PEFT | Accelerate | 命令 |
|---|---|---|---|---|---|
| 2 × H100 | 2.6.0+cu124 | 4.57.1 | 0.17.1 | 1.10.1 | `bash launch/h100/setup.sh` |
| 4 × RTX 5090（sm_120） | 2.7.1+cu128 | 4.57.1 | 0.17.1 | 1.10.1 | `bash launch/rtx5090/setup.sh` |

`REPO_DIR` 默认由脚本定位。可设置绝对路径 `VENV`（默认仓库下的 `.venv-h100` 或 `.venv-rtx5090`）、`HF_HOME`（默认 `.hf-cache/`）、`DATA_DIR`（默认 `data/`）、`OUT_DIR`（默认 `outputs/`）和 `EVAL_DIR`（默认同 `OUT_DIR`）。安装允许覆盖 `PYTHON` 和 `TORCH_INDEX_URL`。5090 支持把 `VENV` 放到节点本地盘，把 `VENV_TAR` 放到持久盘；默认缓存名按 venv 路径、解释器和架构区分。复用 tar 时应使用相同镜像、解释器和 venv 绝对路径。

在可联网的准备环境用同一 HF 缓存下载固定 revision，以下以 H100 的默认 venv 为例。训练与模型评测默认离线运行。setup 脚本最后会检查 GPU，因此建议直接在联网的 GPU 节点上完成安装与下载；在纯 CPU 机器上运行时，包已装好但最后的 GPU 检查会报错，可忽略。

```bash
export HF_HOME="${HF_HOME:-$PWD/.hf-cache}"
"${VENV:-$PWD/.venv-h100}/bin/python" - <<'PY'
import json
from huggingface_hub import snapshot_download
with open("configs/h100/train-2gpu-verl-lr5e5.json") as f:
    cfg = json.load(f)
snapshot_download(cfg["model"], revision=cfg["model_revision"])
PY
```

## 配置与每步预算

每步回答数按完整三轮轨迹计算。world 是训练进程数，每进程抽 P 道题，每题采样 G 条轨迹。表中列出 JSON 值，缺省项按训练器默认值展开。clip 表示比值下、上界分别偏离 1 的幅度。所有正式配置均为 bf16，训练种子 42，LoRA rank/alpha 为 16/32，三轮、每轮最多 128 个新 token，上下文 4096，温度 1，PPO epoch 为 1。

| 配置（目录/文件，省略 .json） | 目标 | lr | 步数 / 保存间隔 | world×P×G | β | clip 低/高 | reward_mode | advantage_norm | loss_agg | dynamic_sampling |
|---|---|---:|---:|---|---:|---|---|---|---|---|
| `h100/train-2gpu-verl-lr5e5` | verl | 5e-05 | 100 / 10 | 2×8×4 = 64 | 0.02 | 0.2/0.2 | score | std | token-mean | false |
| `rtx5090/train-v3x6-base` | verl | 5e-05 | 100 / 10 | 4×4×4 = 64 | 0.02 | 0.2/0.2 | score | std | token-mean | false |
| `rtx5090/train-v3x6-constraint` | verl | 5e-05 | 100 / 10 | 4×4×4 = 64 | 0.02 | 0.2/0.2 | constraint | std | token-mean | false |
| `rtx5090/train-v3x6-dapo` | verl | 5e-05 | 100 / 10 | 4×4×4 = 64 | 0.0 | 0.2/0.28 | score | std | token-mean | true |
| `rtx5090/train-v3x6-drgrpo` | verl | 5e-05 | 100 / 10 | 4×4×4 = 64 | 0.02 | 0.2/0.2 | score | none | constant | false |
| `rtx5090/train-v3x6-turn` | verl | 5e-05 | 100 / 10 | 4×4×4 = 64 | 0.02 | 0.2/0.2 | turn | std | token-mean | false |
| `archive/gpu-smoke-2gpu` | grpo | 2e-05 | 2 / 1 | 2×1×4 = 8 | 0.02 | 0.2/0.2 | score | std | 轨迹均值 | false |
| `archive/train-2gpu-g8` | grpo | 2e-05 | 200 / 20 | 2×1×8 = 16 | 0.02 | 0.2/0.2 | score | std | 轨迹均值 | false |
| `archive/train-2gpu-v2` | grpo | 1e-05 | 200 / 20 | 2×1×8 = 16 | 0.1 | 0.2/0.2 | score | std | 轨迹均值 | false |
| `archive/train-2gpu-v2b` | grpo | 1e-05 | 200 / 40 | 2×1×8 = 16 | 0.1 | 0.2/0.2 | score | std | 轨迹均值 | false |
| `archive/train-2gpu-verl` | verl | 2e-05 | 50 / 5 | 2×8×4 = 64 | 0.02 | 0.2/0.2 | score | std | token-mean | false |
| `archive/train-2gpu` | grpo | 2e-05 | 200 / 20 | 2×1×4 = 8 | 0.02 | 0.2/0.2 | score | std | 轨迹均值 | false |
| `archive/train` | grpo | 2e-05 | 200 / 20 | 4×1×4 = 16 | 0.02 | 0.2/0.2 | score | std | 轨迹均值 | false |

所有 `verl` 配置使用 4 个 mini-batch、dual-clip 系数 3，并启用 `batched_rollout`、关闭 `gradient_checkpointing`（历史 H100 实验运行于引入 `batched_rollout` 之前，当时开启梯度检查点）。逐轮奖励计算从当前轮到终局的收益；constraint 额外扣除违反量之和的 0.5 倍。DAPO 的动态采样屏蔽同奖组的策略损失，每步仍生成表中所列轨迹。Dr.GRPO 保留组内去均值，按固定最大 token 预算归一化损失。早期 `grpo` 按轨迹归一后在组内平均，表中的“轨迹均值”指这条实现路径。

归档配置的用途如下。

- `train.json` 是最初四卡 GRPO 模板，保留给微型集成测试和早期复现。
- `train-2gpu.json` 是双卡早期 GRPO；其第 200 步作为 H100 报告中的历史对照，最终选用 verl 配方。
- `gpu-smoke-2gpu.json` 只跑两步，检查训练、保存与学习信号。
- `accelerate_1gpu.yaml` 是早期单卡启动描述。正式训练使用两卡或四卡，单个检查点的评测直接启动 Python。
- `train-2gpu-v2.json` 尝试 G=8、加强 KL 并降低学习率；v2b 继承此设置，保存间隔从 20 步改为 40 步。该组强 KL 加低学习率使策略更新受限，v2b 未进入最终方案。
- `train-2gpu-g8.json` 只把早期双卡基线的组大小改为 8，实验未观察到明显改善。
- `train-2gpu-verl.json` 是 lr=2e-5 的 verl 版本，50 步内未见提升；正式版使用 lr=5e-5。

## 运行训练与评测

从仓库根目录执行。训练入口读取对应 JSON，只将任务和输出路径写入 `$OUT_DIR/logs/<run>/config.json`。每个正式实验保存 10 个检查点（10、20、…、100），训练结束后运行审计并在训练节点分卡验证。H100 的审计失败会结束作业；5090 沿用原实验流程，记录审计错误后继续验证，可在日志中检查。训练遇到已有运行目录会退出。可以单独调用评测入口；部分写入的评测目录会被报告为错误。

**两张 H100** 使用 Accelerate 启动两个训练进程，每步 2 × 8 × 4 = 64 条轨迹。

```bash
bash launch/h100/train.sh smoke        # 可选，两步连通性检查
bash launch/h100/train.sh              # 正式训练和十点验证
bash launch/h100/evaluate.sh test verllr
bash launch/h100/evaluate.sh baselines # initial、random、未训练 Qwen 的 val/test
bash launch/h100/evaluate.sh seeds     # 可选，80/90 步用种子 1、2 复核验证奖励
```

**四张 RTX 5090** 的每步预算同为 64 条。每个 rank 对 P × G 行一起生成，每轮一次批推理。启动器设置 `AIRCRAFT_DIST_BACKEND=gloo`。在本批节点上 NCCL 2.26.2 的大消息集合通信曾触发 `illegal memory access`；gloo、batched rollout 与关闭梯度检查点的历史组合约为 24 秒/步。

```bash
bash launch/rtx5090/run_all.sh         # 安装或恢复环境，再串行跑五个实验和验证
# 或者安装环境后只运行一个实验
bash launch/rtx5090/train.sh dapo
```

**验证集选点和测试集评测。** 对每个模型使用固定 evaluator，在 64 道验证题上计算 10 个检查点的平均环境奖励，取最大值；如完全并列，分析脚本和发布入口都选较早步数。用同一组 128 道测试题、三轮、默认采样种子 123（第 i 题使用 123+i），评测该选点。五变体另外评测第 100 步，供分析后期退化，选点和末步相同则只测一次。训练奖励变体均用统一的环境奖励做验证和测试。

历史五变体在 5090 上验证、在 H100 上测试。两台机器挂载同一份 `OUT_DIR` 和 `EVAL_DIR`，其中保留完整 checkpoint、验证摘要、任务和完成标记。在 H100 环境执行以下命令。

```bash
for variant in base turn dapo constraint drgrpo; do
  bash launch/h100/evaluate.sh test "$variant"
done
```

两个平台的 `evaluate.sh` 都支持 `val`、`test`、`all`（先验证后测试）。`EVAL_WORKERS` 默认等于训练卡数，可调低，调度器给定的可见 GPU 顺序会被保留。单独值守可用 `bash launch/h100/evaluate.sh watch verllr 80 90`，待指定检查点的 `complete.json` 出现即评验证集；请为同时运行的评测作业分配不同输出目录。入口启动时核对四个评测源码的冻结 MD5；每次评测保存 `evaluator.json`、逐题记录、模型身份和汇总。

## 历史结果

H100 最终模型（verl-lr5e5，第 80 步）的验证奖励为 **0.5702**。测试比较按相同任务 ID 配对。

| H100 测试对照 | 平均奖励 | 可行率 | 最终模型相对该项的配对 p |
|---|---:|---:|---:|
| 初始方案 | 0.3994 | 49.22% | 0.000050 |
| 随机策略 | 0.3444 | 45.31% | — |
| 未训练 Qwen | 0.3540 | 48.44% | 0.000050 |
| 早期 GRPO，第 200 步 | 0.5241 | 62.50% | 0.409480 |
| verl-lr5e5，第 80 步 | 0.5490 | 68.75% | — |

五变体表中的基准是同批训练的 5090 base GRPO。差值为该方法减去 base 的测试平均奖励。p 值来自 20,000 次双侧配对符号翻转，95% 区间来自 10,000 次逐题配对 bootstrap。表内 p 值为原报告未经多重比较调整的值。

| 5090 训练方案 | 选中步 | 验证奖励 | 测试奖励 | 测试可行率 | Δ 奖励 [95% CI] | 配对 p |
|---|---:|---:|---:|---:|---|---:|
| base | 100 | 0.5111 | 0.5010 | 56.25% | 参照 | — |
| turn | 70 | 0.5526 | 0.5287 | 64.84% | +0.0277 [-0.0357, +0.0905] | 0.39153 |
| constraint | 50 | 0.5454 | 0.5095 | 58.59% | +0.0085 [-0.0541, +0.0704] | 0.78226 |
| dapo | 50 | 0.5317 | 0.5326 | 68.75% | +0.0316 [-0.0287, +0.0924] | 0.30358 |
| drgrpo | 90 | 0.4282 | 0.4047 | 54.69% | -0.0963 [-0.1630, -0.0313] | 0.00425 |

**三种改进方法与基准差异不显著，Dr.GRPO 显著更差**（双侧 α=0.05）。turn、constraint、DAPO 与基准的区间均跨零；这组数据不能证明方法等价。

两份原始汇总和训练/验证曲线见 [H100 统计](results/analysis.json)、[五变体统计](results/analysis_v3.json)、[H100 曲线](results/fig1_training_curve.png)、[五变体曲线](results/figA_curves.png)。

## 重新运行分析

使用上面的训练/评测产物目录，或将参数指向历史归档。分析默认写到 `outputs/analysis/`；`results/` 保存原报告副本。复算需要原始 `metrics.jsonl`、验证 `summary.json` 和测试 `episodes.jsonl`。仓库提供任务数据、汇总和图，权重、检查点与逐题输出需另行生成或准备。

```bash
out="${OUT_DIR:-$PWD/outputs}"
evals="${EVAL_DIR:-$out}"
uv run --with numpy --with matplotlib python analysis/analyze_v3.py \
  --train-dir "$out" --eval-dir "$evals" --output-dir "$out/analysis/v3"
uv run --with numpy --with matplotlib python analysis/analyze.py \
  --train-dir "$out" --val-dir "$evals" --eval-dir "$evals" --output-dir "$out/analysis/h100"
```

五变体分析还读取未训练模型的验证和测试、初始策略的测试。H100 分析还需要随机、初始、未训练、早期 v1 第 200 步及最终第 80 步的测试记录；其中历史 v1 记录的目录名为 `eval-v1-ckpt200-test`。发布入口没有封装这一早期对照，需要时可手动训练 `configs/archive/train-2gpu.json`（`accelerate launch --config_file configs/h100/accelerate_2gpu.yaml -m aircraft_rl.train --config configs/archive/train-2gpu.json`），再用 `python -m aircraft_rl.evaluate --method model --data data/test.jsonl --revision <model_revision> --adapter <输出目录>/checkpoint-200/adapter --output "$EVAL_DIR/eval-v1-ckpt200-test"` 生成测试记录；否则该行只能视为原报告数字。如果保留原归档的目录层级，可只传 `--data-dir <归档根目录>`。参数对应的环境变量是 `ANALYSIS_DATA_DIR`、`TRAIN_DIR`、`EVAL_DIR`、`VAL_DIR`（H100）和 `ANALYSIS_OUT_DIR`。图中中文使用系统字体，可按系统安装情况调整字体。

## 测试与已知问题

```bash
uv run --python 3.10 --with torch==2.6.0 --with-requirements requirements.txt --with pytest python -m pytest -q
```

本地 Apple Silicon 的受限环境中，PyTorch 2.6.0 自带 OpenMP 在子进程触发过 `OMP: Error #179: Function Can't open SHM failed`。本次验收单独将 `DYLD_LIBRARY_PATH` 指向含 LLVM OpenMP 22.1.0 的目录，使用上面同一条命令，64 项 CPU 测试通过。

默认 pytest 排除 `tests/test_rollout_batched_gpu.py`。该手动程序在导入时即加载固定版本 4B 权重，在 CUDA 上打印单任务一致性及双任务动作、奖励对照。在已准备 GPU 环境和模型缓存的仓库根目录可运行 `HF_HOME=$PWD/.hf-cache HF_HUB_OFFLINE=1 PYTHONPATH=. .venv-h100/bin/python tests/test_rollout_batched_gpu.py`。

- 后期更新可能降低可行率与奖励。例如逐轮奖励在第 70 步选点，测试奖励 0.529，第 100 步降至 0.413。报告主结果使用验证集选点。
- bf16 下，缓存式生成与完整序列训练前向存在固有舍入差异。`old_new_logprob_delta_max` 在 verl 路径记录采样 logprob 与更新前重算值的最大偏差；训练在参数更新前重算 old logprob。该诊断量与更新后的策略变化含义不同。
- 5090 的 NCCL 故障与上述节点、版本和消息规模有关；发布入口沿用当时可用的 gloo 配置。
