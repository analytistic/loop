# LoopCTR 自适应推理实验

围绕 [LoopCTR](https://arxiv.org/abs/2604.19550) 研究单条 CTR 样本在 0、1、2、3 次循环中何时退出。官方代码作为 Git 子模块固定在 [be32b9a](https://github.com/TangJiakai/LoopCTR/tree/be32b9a7aacc05b9a92281d0ee3d911673081776)。本仓库提供数据转换、训练入口和本地分析脚本。数据、权重、逐样本预测文件均不上传。

本分支的 12 组 Amazon 全量训练见 [参数共享与出口监督实验](CTR12.md)，入口为 `bash run_ctr12.sh`。

## 在 GPU 服务器上开始

使用 Python 3.11 或更高版本、Git、Bash、curl，并先安装适合本机驱动的 CUDA 版 PyTorch。以下命令在仓库根目录执行。普通 clone 后也能通过第一条命令补齐子模块。

```bash
git submodule update --init --recursive
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.cuda.is_available(),torch.cuda.device_count())'
bash data/launch.sh
```

[下载说明](data/README.md) 包含单数据集、断点续传和数据转换。第一次训练会自动准备缺少的数据。

### 官方训练器

```bash
CUDA_VISIBLE_DEVICES=0,1 bash gpu.sh amazon
CUDA_VISIBLE_DEVICES=0,1 bash gpu.sh taobaoads
CUDA_VISIBLE_DEVICES=0,1 bash gpu.sh kuaivideo
```

每条命令分别运行一个数据集。默认采用 masked MoE、3 次训练循环、全局 batch 2048，双卡各 1024。Amazon 默认 2 轮，另两个数据集各 1 轮。额外参数例如 `training.epochs=4` 可放在命令末尾。模型与日志输出到 `runs/`。官方训练器用 test.pkl 做评估和模型选择，不适合作为完全独立的最终评测。公开 CSV 到 pickle 的转换由本项目实现，论文未发布原始预处理，绝对指标可能存在差异。

### 复现本次 Amazon 研究的划分

```bash
CUDA_VISIBLE_DEVICES=0 bash gpu.sh study-amazon
```

单卡模式与本机研究保持相同划分，在训练文件中留出 32,768 个用户的最长历史组，使用验证 AUC 选择权重。每次更新使用 256 × 8 微批。运行结束后在 `results/amazon_masked_seed42/` 下产生 best.pt、四层轨迹和评估报告，在 `results/loop_policy/` 下生成零循环表征。该模式只读 Amazon ZIP，无需转换成官方 pickle。完整训练会覆盖仓库内同名本地结果文件，已有 latest.pt 时会自动续训，请将不同设备的运行放在独立工作目录内。

### 测试时适应和退出策略

在 `study-amazon` 完成后，从同一环境执行以下命令。辅助统计、预测器和逐条决策在本地生成，仓库只提交汇总数据。每次更换数据版本或重新训练主干时应使用独立工作目录，避免沿用上一版的 `results/ttt_study/cache/`。

```bash
CUDA_VISIBLE_DEVICES=0 bash ttt.sh 42
# 可选，独立训练另一个随机种子，保持相同验证用户
CUDA_VISIBLE_DEVICES=0 python train_amazon.py --seed 73 --epochs 2
CUDA_VISIBLE_DEVICES=0 bash ttt.sh 73
```

`ttt.sh` 在原始输入上构造 40 万条预测轨迹辅助训练数据。开发时的 seed 42 沿用了早先存好的 MPS 改分轨迹以及 CPU 零层表征，去掉两者不一致的 3 条记录。新的运行统一在同一设备计算这两项，因此预期有小幅差异。脚本先保存策略与参数指纹，再用独立进程评估。两个种子都会测预算分配和实际批次耗时。运行 seed 42 时还会执行额外的梯度和候选上下文对照。

[两次 Amazon 实验结果](results/ttt_study/README.md)显示，严格逐层退出回收了标签 Oracle 相对最佳固定深度增益的 15.40% 和 15.55%。第 0 层一次性分配预算、平均约 0.5 次循环，在本机 MPS 上比固定两次省约 25% 至 27% 的批耗时，仍比固定一次慢约 7% 至 8%。直接用额外历史参照重打分在这两次实验中都更强。尚未测量 H20。完成研究后可单独执行计时和无需数据的单元测试。

```bash
python -m loop_ttt.benchmark --device cuda --seed 42 --bs 512
python -m unittest loop_ttt.test_study -v
```

## 研究记录

- [两阶段目标与方法](LoopCTR-adaptive-depth.md) 和 [H20 预算估计](LoopCTR-H20.md)
- [Amazon 单次训练](results/amazon_masked_seed42/report.md) 和 [原始出口路由](results/loop_policy/README.md)
- [AUC 可换序样本对与信息上界](results/ttt_history/pair_ceiling.md)
- [测试时适应与退出实测](results/ttt_study/README.md) 和 [实验设计](results/ttt_study/protocol.md)

仓库内的历史指标来自 Apple Silicon 单机。专用 MPS 计时脚本仅用于本机，GPU 请使用上述入口。

## 训练深度和冻结表征的对照

[服务器实验说明](SERVER_TASK.md) 给出完整复现步骤。用 `bash readout.sh smoke` 检查环境，`bash readout.sh first` 训练 0 次和 3 次循环的首组对照，`bash readout.sh all` 补齐两个种子的四种训练深度。所有模型在零循环推理时比较，输出到独立的 `runs/readout/`。该实验不依赖 TTT 脚本。

[本机 0 次和 3 次训练的对照结果](results/readout/README.md) 包括最后一层重训、不同中间表征、共享预测头与留出记录的实验，以及[既有研究和分析方法](results/readout/method.md)。
