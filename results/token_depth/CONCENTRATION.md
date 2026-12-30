# 同类 token 的最优深度是否集中

在已完成全量 Amazon token_probe 的仓库根目录运行。默认读取 seed 42 的 33_e2 干预分片。只用 CPU、NumPy 和 SciPy，检查总行数和配对顺序哈希。无需模型权重，无需重新推理。原始预测保持在服务器。

```bash
.venv/bin/python -m loop_ttt.depth_concentration --out runs/token_probe/seed42/depth_distribution.json
```

可用 --probe runs/token_probe/seed42/main/full/33_e1 分析另一轮，配合不同的 --out 文件名。报告输出按深度 1、2、3 排列。只有已经保存逐位置分数的检查点能做完整的三选一分析。role_study 只保留统一深度与 User 第一次停止的逐行分数，不能填补其他分片。

1. 每次只限制一个字段，其他 token 保留三轮更新且能继续读取该位置。Sequence 是包含 BOS、EOS 的整组历史。结果是给定其余位置深度的条件偏好。
2. 每行按最低二元交叉熵选深度，正样本取最大 logit，负样本取最小 logit，平局均分。label_swap_expectation 对同用户一正一负以相同概率交换标签，固定分数，精确求两种分配下的期望。对近似单调的轨迹，随机标签也常选两端。
3. gap_sensitivity 按次低与最低 BCE 差分别过滤，保留率与条件比例同时汇报。阈值为描述性敏感度检查，不用于选择模型。stop1_vs3 把胜率与胜负幅度分开。largest_margin 记录哪一轮让同用户正候选减负候选的 logit 差最大。pairs_no_change 是三个深度下 GAUC 得分完全相同的用户比例。
4. information.four 按 User、Item、Category、Sequence 四行等权计算角色与最优深度的互信息。global_only 仅用三个 Global 字段。mode_advantage 是知道角色后分别取各行众数，相比所有行统一取一个众数，多命中的比例。这是测试集上的描述统计，不是部署路由器的预测效果。AUC、GAUC 和 BCE 另按真实分数计算，不能由最优深度票数直接推出。
