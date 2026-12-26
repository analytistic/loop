# 实验复核

[研究报告](README.md) · [主干配置与数据](../amazon_masked_seed42/README.md)

在项目根目录使用已有的 .venv 环境。复核需要 [best.pt](../amazon_masked_seed42/best.pt)、验证和测试轨迹、按 [amazon_data.py](../../amazon_data.py) 生成的缓存以及相同版本的官方仓库。全程固定主干。脚本会覆盖同目录下的同名结果，重复执行前可单独备份。

```sh
.venv/bin/python extract_prefix.py
.venv/bin/python dev_decision.py
.venv/bin/python freeze_policy.py
.venv/bin/python test_loop_policy.py
.venv/bin/python verify_loop_policy.py
.venv/bin/python online_policy.py
.venv/bin/python check_readouts.py
.venv/bin/python incremental_policy.py
.venv/bin/python bench_increment.py
```

| 文件 | 用途 |
|---|---|
| [extract_prefix.py](../../extract_prefix.py) | 利用冻结的 Entry 和零循环 Exit 提取 448 维特征，并和已有模型轨迹校验零循环 logit |
| [loop_policy.py](../../loop_policy.py) | 训练统计、逻辑回归、改分方向回归、严格停止和回退 |
| [dev_decision.py](../../dev_decision.py) | 在验证集内部按用户划分开发样本，仅比较其中每用户两个候选的子集，详见 [dev_decisions.json](dev_decisions.json) |
| [freeze_policy.py](../../freeze_policy.py) | 用全验证集拟合统计参照和方向预测器，保存 [参数](projections.npz) 和 [冻结配置](frozen.json) |
| [test_loop_policy.py](../../test_loop_policy.py) | 先保存[路由决定](decisions.npz)，之后才读测试标签统计 [AUC 和置信区间](metrics.json) |
| [verify_loop_policy.py](../../verify_loop_policy.py) | 对回退实验篡改未观察后缀，核对严格单调路径上的最小损失出口，见 [checks.json](checks.json) |
| [online_policy.py](../../online_policy.py) | 原出口分流和 MPS 实测，见 [mps.json](mps.json) |
| [check_readouts.py](../../check_readouts.py) | 每层拟合相同结构的浅层预测头，和用首次改分量作额外特征的方案比较，见 [readouts.json](readouts.json) |
| [incremental_policy.py](../../incremental_policy.py) | 第一轮改分的预算分配，见 [阈值](incremental_frozen.json) 和 [统计](incremental_results.json) |
| [bench_increment.py](../../bench_increment.py) | 强浅层头的 0 或 1 次真实分流，见 [计时](incremental_latency.json) |

## 读表

[policy_table.csv](policy_table.csv) 从 metrics.json 导出。每行对应一个算法。shrink 表示原始 logit 收缩，sampling 表示负采样频次，meta 表示仅初始分数和统计特征，linear 表示初始分数加 448 维特征，rich 还加入 8 个统计特征。pair 使用同用户另一个候选作参照，shuffled 则随机换参照。direct 直接输出参照，不能用原 Oracle 归一化。strict 返回当前层，backtrack 允许返回上一层，gate 在零循环时先过滤，fullscan 一定跑满，one_three 在第一次后决定是否直接算到第三次。每组决策数组两列分别是输出深度与执行深度。

训练后增加的辅助头只使用验证集。所有回归特征先逐列标准化，线性逻辑回归的平均 BCE 加权重 L2 正则，系数 0.003，低维 meta 为 0.0001。截距不正则化。用于首次循环过滤的岭回归系数为 0.001，学习目标为各次 logit 改变量。推理时的第一步预测只用其首列。

开发阶段和同一测试集上多项追加分析均为探索性质。最终权重独立于测试标签。严格的新任务外推检验应使用新样本或另一个数据集。
