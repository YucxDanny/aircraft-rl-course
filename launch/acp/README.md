# ACP 单机多卡作业

在 ACP 训练控制台创建自定义训练作业。把仓库、模型缓存和输出放在所有阶段都能访问的持久卷上；容器镜像应提供 Bash、Python 3.10、uv 和适配驱动的运行环境。

| 表单字段 | H100 训练 | RTX 5090 五变体 |
|---|---|---|
| 工作空间 | `<WORKSPACE_ID>` | `<WORKSPACE_ID>` |
| 容器镜像 | `<H100_IMAGE>` | `<RTX5090_IMAGE>` |
| 挂载 ID / 容器路径 | `<MOUNT_ID>` / `<MOUNT_PATH>` | `<MOUNT_ID>` / `<MOUNT_PATH>` |
| 节点数 × 每节点 GPU 数 | 1 × 2 H100 | 1 × 4 RTX 5090 |
| 启动进程数 | 每节点一次 | 每节点一次 |

将以下启动脚本粘贴到作业的 startup script 栏，替换尖括号字段，选择 GPU 规格后提交。Accelerate 会在该节点派生训练进程。先按项目 README 把固定版本模型缓存到 `HF_HOME`。

```bash
set -euo pipefail
export REPO_DIR="<MOUNT_PATH>/aircraft-rl-course-release"
export OUT_DIR="<MOUNT_PATH>/outputs"
export HF_HOME="<MOUNT_PATH>/model-cache"
cd "$REPO_DIR"
bash launch/h100/setup.sh
bash launch/h100/train.sh
bash launch/h100/evaluate.sh test verllr
```

5090 作业沿用上面三项环境变量和工作目录，启动命令换成以下两行。五个实验串行执行，每个实验完成四卡训练和十个检查点的验证。

```bash
export VENV="${TMPDIR:-/tmp}/course-cu128"
bash launch/rtx5090/run_all.sh
```

历史五变体测试使用 H100。等 5090 验证作业完成后，创建挂载同一卷的 H100 作业，复用上述路径与 H100 环境，运行以下命令。

```bash
bash launch/h100/setup.sh
for variant in base turn dapo constraint drgrpo; do
  bash launch/h100/evaluate.sh test "$variant"
done
```
