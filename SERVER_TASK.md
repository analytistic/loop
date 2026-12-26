# 给 GPU 服务器智能体的实验任务

请在当前 LoopCTR 仓库中实际执行以下实验，记录日志并核查结果。目标是检验多循环训练是否让零循环表征更有用，以及换预测头的收益有多少在普通的零循环训练中也存在。本轮暂停自适应退出、路由和 TTT 实验。只跑 Amazon Electronics。

## 执行顺序

1. 检查工作树和可用的 GPU，保留已有工作。在 main 分支快进到包含本文件的版本。使用现有 CUDA PyTorch 环境和 Python 3.11+。在仓库根目录执行下面命令。若调度器已设置可见卡，沿用调度器分配。脚本默认最多占用两张可见卡，按独立模型分配，不需要 torchrun。
2. 先完成冒烟测试和第一组 0/3 对照。检查第一组结果再补全 8 个模型。两次运行使用同一工作目录，已完成的检查点和评估自动复用。长任务请在服务器的持久会话或调度系统中执行，持续监控至完成。失败时保留日志并修复环境后从原命令恢复。
3. 最后报告两组结果和失败项。只回传汇总 CSV、对照 JSON 以及必要的训练配置，保留模型与逐条预测在服务器。不需要提交代码或推送数据。

```bash
git submodule update --init --recursive
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.device_count()); assert torch.cuda.is_available()'
bash readout.sh smoke
bash readout.sh first
cat runs/readout/summary_epoch2.csv
cat runs/readout/contrasts_epoch2.json
bash readout.sh all
```

如果没有调度器且确认 0、1 号卡均可用，可先执行 `export CUDA_VISIBLE_DEVICES=0,1`。只有一张卡时设置为对应卡号。子进程各自只看到一张 GPU。不要同时运行 first 和 all。脚本自动处理 Amazon ZIP 校验及缓存构建，无需转换成官方 pickle，也不依赖旧的研究缓存。

- 训练日志位于 `runs/readout/L{训练次数}_seed{种子}/console.log`，最新训练状态在同目录的 `status.json`。该状态只反映主干训练。评估完成后应出现 `probe2.json`。
- 用 `bash readout.sh summarize` 可重新汇总。最终 `runs/readout/summary_epoch2.csv` 应有 56 行数据，`runs/readout/contrasts_epoch2.json` 应有 6 组比较。first 单独完成时为 14 行和 1 组。已有其他结果也会一起汇总。
- 若显存不足，先检查设备占用。仅评估阶段可单独降低 `python readout_probe.py --seed 42 --loops 0 --batch-size 256` 中的批大小，按需替换种子和深度。不要擅自改变训练批次、损失、epoch 和划分。

## 固定实验口径

每个 seed 42、73 独立训练 L=0、1、2、3，均从头开始。保持官方 masked MoE、全局 batch 2048、256 × 8 累积、同种子相同样本顺序、相同初始化方案和优化器。主干训练 2,539,380 行。每个模型取固定第 2 轮检查点，所有模型推理深度统一为 0。不同 L 的训练 FLOPs 不同。L=0 仍含同构的共享块参数，前向不会执行该块。

冻结整个主干。对原训练文件中保留的 69,384 行按用户确定 21,822 人的 43,644 行，只在这些行拟合二阶段二分类头。统一标准化和 L2 系数 0.001。所有二阶段头在测试之前拟合完毕，不引入共现表、训练负例频次、第二候选或额外历史统计。测试集 384,806 行，192,403 人。另报剔除所有留出组用户后的测试 AUC，此子集仍可能有用户参与了主干训练。测试标签只做评估。

| 输出名 | 含义 |
|---|---|
| raw | 原生零层分数 |
| z_only | 仅用原生分数拟合逻辑回归，单调性检查应与 raw AUC 一致 |
| last64 | 同一末层输入，仅重拟合最后的线性层 |
| exit192 | 取原始 MLP 的输入（Exit 模块输出）拟合线性头 |
| entry256 | 三个全局向量拼接及有效历史均值 |
| all448 | entry256 与 exit192 拼接 |
| all449 | all448 再加原生零层 logit，对齐此前的 0.877342 实验 |

## 需要回答的问题

主对照为 L=3 对 L=0，分别报告两个种子的 AUC、用户内 GAUC、BCE、剔除留出组用户后的 AUC 以及下列差值。不要从测试结果挑选最优头或种子。重点看 all449 和 last64，其他组帮助解释差异。

- `same_head` 衡量给两种主干配相同规格且各自拟合的头后，L 次训练相比 L=0 的 AUC 差。
- `gain_over_native` 衡量该训练深度下，重拟合的头相对原生头的 AUC 差。
- `extra_readout_gain` 衡量两次提升之差，即 [新头(L) − 原头(L)] − [新头(0) − 原头(0)]。若接近 0，大幅涨点也可能来自通用的二阶段拟合。
- 对照区间用测试用户聚类的配对影响函数正态近似，反映固定模型上的抽样波动。两个种子使用同一测试集，不能当成两份独立数据。若差值明显为正，再考虑同计算量的非共享层、只监督最终出口、分离读出头等机制实验。当前实验单独不能证明循环共享是唯一原因。
