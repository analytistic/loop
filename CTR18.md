# Amazon Electronics 上的交互方向与参数共享

主比较是同一随机种子下 uu_multi 减 loop_multi，固定第二轮末的第 3 个出口。第 1 个出口用于检查一次推理的效果。四个出口均保留，出口 0 只经过 Entry 和 Exit。第一轮的分数只用于观察训练过程。

## 8 张 CUDA 卡并行运行

从之前 loop-ctr12 目录的上一级开始。确认 8 张已分配的卡空闲。调度器保留外部可见卡列表，每个训练子进程仅可见其中一张。每组各自训练，不跨卡同步梯度，单组有效批次仍为 2,048。

```bash
git clone --single-branch -b experiment/ctr-interactions https://github.com/analytistic/loop.git loop-ctr18
cd loop-ctr18
export CTR18_GPUS=8
setsid nohup bash run_ctr18.sh >>ctr18.log 2>&1 </dev/null &
echo $! > ctr18.pid
```

如果之前已克隆，先检查分支、未提交内容和占卡进程，在干净的实验分支执行 git pull --ff-only。不要与已经运行的单卡任务重复启动。输出目录锁阻止并发写入。单卡任务若已退出，可以用同一输出目录在多卡恢复。CTR18_GPUS 默认是 1，配置为 8 时需要至少 8 张可见 GPU。保留原调度器给定的可见卡顺序，不手工改成物理编号 0 至 7。

队列优先启动三个种子的 uu_multi 和 loop_multi。每个空闲进程槽分配下一组任务。单组日志在 full/seed编号/组名/worker.log，主日志的 CTR18_DONE 表示一组完成，CTR18_FAILED 标出失败目录。单组失败时继续其余组，最后以非零状态退出。只有主进程写汇总，重新执行相同命令会跳过已完成的组并恢复未完成组。并行时延为训练并发环境下测得，不同卡的负载可能影响时延。

## 在单张 CUDA 卡上运行

从之前 loop-ctr12 工作目录的上一级开始。使用调度器分配的可见设备，不改 CUDA_VISIBLE_DEVICES。

```bash
git clone --single-branch -b experiment/ctr-interactions https://github.com/analytistic/loop.git loop-ctr18
cd loop-ctr18
set -o pipefail
bash run_ctr18.sh 2>&1 | tee -a ctr18.log
```

启动前检查 GPU 空闲。无 tmux 的服务器也可以在持久任务环境里用 setsid nohup bash run_ctr18.sh >>ctr18.log 2>&1 </dev/null & 启动。再次启动时保留同一个输出目录。脚本会做数值测试、校验四个数据数组的 SHA256，用 43 行训练样本和 48 行测试样本跑通全部六组，再进行正式训练。成功标志为 CTR18_COMPLETE。单独执行 bash run_ctr18.sh check、prepare、smoke 或 report 可分别检查代码、准备数据、运行小规模检查或重建正式报告。运行时读取 progress.json 即可，不要同时运行 report。

- PYTHON 指向 Python 3.11+ 且有 CUDA PyTorch 的解释器。默认依次尝试本目录、同级 loop-ctr12 和 loop 下的 .venv/bin/python，然后尝试 python3。
- CTR_CACHE 指向本地盘的 Amazon 数组目录，默认是 $HOME/loop_cache/ctr12_amazon。已有 amazon_prefix_v1 缓存可直接指定。不使用 valid_idx.npy。缺少缓存会尝试读取同级仓库数据包或自动下载。训练前需确保缓存所在磁盘支持大文件 mmap。
- CTR12_FULL 指向已有 CTR12 的 full 目录，默认是同级 loop-ctr12/runs/ctr12/full。只有 loop_multi 和 stack_multi 的完整配置、种子、版本、数据哈希、两个检查点和训练记录匹配时，才会导入旧模型，重新计算两轮的测试指标。缺少旧模型时自动训练。复用结果的目录有 reused.json。旧目录只读。
- CTR18_OUT 默认是当前仓库的 runs/ctr18，建议预留 8 GiB 可用空间。每 250 步和第一轮结束时保存模型、优化器和随机数状态。中断后重新运行原命令即可。训练完成后保留两轮权重，评估中断只重做评估。不同环境使用不同的输出路径。

## 六种结构

S 表示历史序列及其边界，U 表示 User、Item、Category 三个非序列 token。方向按信息来源到接收者书写。所有结构都屏蔽 U→S。每一步由上一时刻的 S 和 U 同时更新。U 读取 S 和 U 的注意力分数共同归一化。

| 组 | 跨深度独立的参数 | 参数量 |
|---|---|---:|
| loop_multi | 中间块全部共享 | 17,666,281 |
| uu_multi | U→U 的 Q、K、V 专家 | 18,087,913 |
| stack_multi | 三个完整独立的中间块 | 18,479,121 |
| su_multi | S→U 的 Q、K、V 专家 | 18,087,913 |
| read_multi | S→U 和 U→U 在每一层共用该层专属的 Q、K、V 专家 | 18,087,913 |
| dual_multi | S 使用一个共享完整块，U 使用三个独立完整块 | 18,885,541 |

三组只拆 QKV 的结构保持 O、路由、HCR 和 FFN 共享。新增参数从同一个 Loop 初值复制，三个副本分别训练。对照组沿用 CTR12 的原生初始化，Stack 后两块独立随机初始化。所有组建模后按 seed + 100000 重新设置随机数。相同种子使用相同的训练样本顺序。双分支对 S 单独运行共享块，对完整输入运行独立块后只保留 U 输出，按实际接收位置合并两路路由统计，每个输出位置只统计一次。该实现包含额外计算，分支间的 dropout 采样形状也会变化。不同参数量的组用于比较整套结构，不能单独归因于共享位置。

## 训练与输出

使用 CTR12 锁定的官方 LoopCTR be32b9a。AmazonElectronics_x1 全量训练 2,608,764 行，不切验证集，测试 384,806 行。种子 42、73、137。每轮 1,274 次更新，保留尾批，两轮。四出口 BCE 等权，masked MoE 系数 0.01。AdamW，学习率 0.001，嵌入权重衰减 0.0001，其他部分 0，裁剪 10，FP32，批次 2,048，微批次 256。所有组在两轮训练都完成以后，分别评测两轮的固定检查点。报告不选最优轮次。

- full/summary.md 和 full/progress.json 随每一组完成更新。正式结束时 complete 有 18 组，remaining 为空。
- full/metrics.csv 共 144 行，含两轮各四个出口的 AUC、GAUC、测试 BCE、用户内成对损失、按曝光加权的训练 BCE、训练总损失、参数量、是否复用和第二轮出口 3 的推理时间。每位用户一正一负，成对损失为 softplus(负分减正分)，只用于评价。延迟用同一批随机 256 行、完整深度单出口，预热 10 次，再取 40 次 CUDA 事件计时中位数，排除数据传输。
- full/contrasts.csv 共 288 行，每项比较为前者减后者。95% 区间按同一批测试用户配对，只反映固定模型的测试抽样误差。
- full/means.csv 提供种子均值、样本标准差和有利方向的种子数。重点看 uu_multi 与 loop_multi、stack_multi 及同参数量 su_multi、read_multi 的差异。三个种子共用同一测试集。
- full/seed42/uu_multi 等目录下有 config.json、history.json、events.jsonl、status.json、两轮权重和逐行预测。只回传汇总表，保留训练数据和模型在本机。
