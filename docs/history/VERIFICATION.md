# 实际验证记录

更新于 2026 年 11 月 18 日。执行机器没有可见 NVIDIA 设备，硬件验证限于 CPU。

**最新系统核查结果以[AUDIT.md](AUDIT.md)为准。** 下方保留早期迭代记录，旧检查点及测评元数据不一定兼容当前协议。

## 系统核查最终记录

### 11 月 18 日训练记录和评测来源复核

- 离线 pytest 共 43 项通过。新增回归覆盖重复字段、错误基线标签、同级目录中的错误 adapter，以及配置、数据、tokenizer、EOS 和截断标记不一致的情形。
- `scripts/run_cpu_integration.sh outputs/evidence-audit` 完成四进程训练、断点恢复、CPU BF16 两轮 PPO 和适配器评测。FP32 最大梯度范数约 0.116，BF16 约 0.103。微型模型 8 项任务上的配对平均奖励差为 0。
- 独立重跑 `outputs/evidence-baseline-initial` 与 `outputs/evidence-baseline-random` 的 128 项任务，按原始种子验证每个动作并重放得分。随机策略相对初始方案的平均奖励差为 −0.0550。
- 将微型基础模型移出训练时的路径，验收仍可从检查点重放。默认 Qwen 的缓存 tokenizer 在保存、离线重载后，词表指纹、聊天模板和特殊 token 均一致。本项只读取分词资源。

### 加载与停止条件续查

- 当前pytest：32 passed。新增同commit加载、错误词表/上下文提前拒绝、多EOS停止、cleanup不得修复JSON及默认revision固定验证。
- 默认Qwen真实配置核对commit为`cdbee75f17c01a7cc42f958dc650907174af0554`；EOS集合151643/151645、模型/Tokenizer词表151936/151669、最大上下文262144。只读取小型配置及tokenizer，没有加载4B权重。
- 本地权重带过期Hub commit时仍通过实际文件摘要验证，不把残留元数据当作本地权重身份。
- 完整回归命令为`scripts/run_cpu_integration.sh outputs/loading-final-verified`；旧协议实验产物继续保留，不直接恢复到新版源码。

### 运行时一致性续查

- 当前pytest：27 passed，2条测试用GPT2 Conv1D提示。新增跨进程输出锁、非零Qwen3/GPT2函数式dropout一致性、checkpoint内容变化回归。
- `scripts/run_cpu_integration.sh outputs/runtime-final`完整退出0；新锁、逐文件内容摘要、恢复历史及严格训练审计参与了此次实际四进程训练/恢复/BF16/推理流程。
- 临时副本故意修改metrics、重复sample_index、改写行动token、损坏adapter、删除第一步全部日志，均被拒绝。原始运行产物未修改。
- 新checkpoint完成协议v2和日志字段与此前产物不兼容；旧历史保留用于审阅，不能手工补字段当作新协议结果。

- 最新pytest：23 passed。新增完整初始参数要求、局部lm_head投影、真实权重变动检测、残缺checkpoint拒绝、beta=0数值、500次解析fuzz、跨rank身份一致性测试。
- `PATH="$PWD/.venv-test/bin:$PATH" bash scripts/run_cpu_integration.sh outputs/system-final`退出0。四进程真实环境奖励更新、连续/恢复对照、CPU BF16两次PPO、基础/adapter推理、计分重放全部完成。
- 实际生成scores作为old概率，最终CPU FP32采样/前向最大logprob差约4.77e-7，CPU BF16约2.38e-7。仍未测CUDA误差。
- `scripts.check_training_run`重放训练奖励并检查各rank完整消费与token记录；另在临时副本中破坏概率和删除rank记录，均被拒绝。
- 四进程全局均值及更新后rank间一致性检查通过。最终单进程连续/恢复模型与optimizer逐值相同；四进程用明确容差通过，不标为逐值一致。
- 完整128任务initial/random计分重放通过。微型模型八任务前后同分，不宣称学习收益。
- editable安装和/tmp下导入通过；Python/Bash语法通过。源码包核对全部文件并重新解包运行测试。

## 11月17日复核与修正

### 第二轮对抗核查

- 复现模型输出400位整数时的`OverflowError`，原代码会中断episode。改为先检查数值区间，超大整数、非有限数及深层JSON均按非法行动处理；加入回归测试。
- 原恢复校验不检查源码/tokenizer变化，现冻结训练源文件、模型config/远程commit、tokenizer指纹，并拒绝变化后继续恢复。实际修改env.py后，旧检查点恢复已被拒绝。无identity的早期检查点不兼容本轮恢复协议。
- 最新pytest：16 passed，1条微型GPT2 Conv1D提示；新增Qwen3微型BF16 + LoRA + 非重入梯度检查点的非零反向传播测试，以及identity JSON保存回读测试。
- 下载默认Qwen3-4B-Instruct-2507的真实tokenizer（未下载4B权重），在256条训练任务的三轮合法no-op轨迹上检查提示长度：455至1415 token；不是任意模型输出的最坏长度上界。
- 13点/轴的三轮可达范围网格检查：train/val/test分别2/2/3条任务未找到可行点。保留原划分，提供`python -m scripts.audit_tasks`诊断；网格失败不证明连续域无解。
- `scripts.verify_env_learning`用16任务、27种恒定三轮行动策略、每组16采样验证环境奖励可学：离散策略期望奖励0.2744升至0.6872，枚举上限0.6877。这是每任务独立的离散策略，既不是LLM训练结果，也不检验泛化。
- 原随机微型语言模型仍无法输出合法JSON，其零优势smoke记录不能证明有效工程学习。真正4B模型的格式率、奖励方差和学习效果仍需目标机器实跑。
- 最终源码下重新完成四进程CPU step1保存与step2恢复，目录`outputs/audit2-final`；两任务微型模型/adapter推理及配对汇总通过，目录`outputs/audit2-model-base`和`outputs/audit2-model-adapter`。随后仅将终端输出缩为设置和指标，完整identity仍保留在summary.json。

- 修复采样概率不一致的实际风险：用重复惩罚3和token屏蔽配置构造反例，原默认继承行为使采样与重算logprob出现约0.315的偏差；关闭`use_model_defaults`并使用独立生成配置后，逐token对照测试通过。
- 评测汇总原先会静默覆盖重复任务、漏检双方都缺失的任务。现在按冻结任务全集检查唯一性与完整性，并比较评价代码快照和采样参数；补充adapter基础模型匹配检查。
- 增加恢复步数与输出日志一致性检查，拒绝旧检查点覆盖较新运行及无metrics的部分产物目录；限制支持精度、校验训练配置及任务输入。
- 最新pytest结果：13 passed，1条微型GPT2的PEFT Conv1D自动设置提示。
- 四进程CPU非零更新检查通过：启用非重入梯度检查点，不同rank使用不同样本，两轮不同长度行动token积累；DDP梯度与单进程全局均值在rtol=2e-4、atol=2e-6下相符，更新后各rank适配器逐值相同。
- 重新完成128条initial/random策略评测及完整性核验。较强的随机搜索算法仍未实现，random是随机游走。
- 最终修正版四进程CPU训练完成step1保存，并恢复至step2；微型基础模型和其adapter各完成2任务推理与配对测评，结果相同，符合该随机模型无有效优势的情况。记录位于`outputs/recheck-final`、`outputs/recheck-model-base`和`outputs/recheck-model-adapter`。
- Python编译和四卡脚本Bash语法检查再次通过；源码压缩包已同步修正版。

上述非零更新检查使用合成奖励，证明优化与同步正确性，不是4B模型的工程学习实验。

## 已完成

- 新建隔离CPU虚拟环境`.venv-test`，安装PyTorch 2.6.0+cpu，以及requirements.txt中固定的Transformers 4.57.1、PEFT 0.17.1、Accelerate 1.10.1等依赖。未修改原项目训练环境。
- 首轮`python -m pytest -q`：7 passed。复核后结果见上。包括JSON错误、原子越界拒绝、奖励范围、优势标准化、策略梯度方向、clipping以及真实微型语言模型LoRA参数的非零梯度和参数更新。
- 生成256/64/128条任务，完成全部128条测试任务的initial/random策略评测与配对比较。
- 微型随机GPT2模型完成1步训练、检查点保存，并从checkpoint-1恢复到step2。
- `torchrun --standalone --nproc_per_node=4`配合`ACCELERATE_USE_CPU=true`完成四进程CPU分布式训练一步，启用梯度检查点，产生四份rank轨迹及检查点。
- Python编译和四卡启动脚本的Bash语法检查通过。

微型模型是本地随机初始化，仅用于接口验证；其输出无效JSON，同组终态奖励相同，训练日志梯度为零是预期行为，不能解释为学习成功。非零LoRA更新由独立的合成奖励梯度测试确认，也不代表飞机策略改善。

## 尚需在目标机器验证

- CUDA、NCCL与四卡BF16运行；4B模型加载、实际显存、速度、两步分布式训练。
- 真实4B模型的有效行动比例、非零组优势及工程奖励提升。
- 完整200步、多训练种子以及独立验证/测试结果。
- OpenVSP/VSPAERO没有集成，本版本工程结果仅来自教学代理式。

CPU四进程测试不等同四卡NCCL测试。README中的GPU命令和验收步骤供目标环境运行。
