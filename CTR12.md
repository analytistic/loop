# Amazon 上的参数共享与出口监督

要回答的问题是，保留 User 的第一层表征，对权重共享和权重独立的模型能否带来不同的排序收益，以及多出口监督是否改变这一差异。

## 单卡启动

在分配好 GPU 的持久会话里执行。使用带 CUDA PyTorch 的 Python 3.11+ 环境。脚本只使用当前第一张可见卡，保留调度器设置。

```bash
git clone --single-branch -b experiment/ctr-sharing-supervision https://github.com/analytistic/loop.git loop-ctr12
cd loop-ctr12
set -o pipefail
bash run_ctr12.sh 2>&1 | tee -a ctr12.log
```

默认依次尝试当前目录和同级 loop 目录的 .venv/bin/python、PATH 中的 python3。可用 PYTHON 指定绝对路径。脚本会初始化锁定的官方子模块，按需安装数据依赖，运行 6 项单元测试，校验数据，再用少量真实数据对四组做小规模检查，最后串行完成 12 次训练。

- 数据采用 RecZoo 的 AmazonElectronics_x1。优先使用同级 loop/data 下的同名压缩文件，缺失时调用 data/launch.sh 仅下载 Amazon。支持 HF_ENDPOINT。缓存位于 $HOME/loop_cache/ctr12_amazon。CTR_CACHE 可指向已有的 amazon_prefix_v1 目录，脚本核对四个数组的 SHA256，直接读取所有行，不读取 valid_idx.npy。缓存需放在适合 mmap 的本地盘上。
- CTR_OUT 默认为仓库下 runs/ctr12。可设为持久存储的绝对路径。正式输出位于其 full 子目录，小规模检查位于 smoke。数据和输出共用磁盘时建议预留 8 GiB。不要与另一个任务同时写入同一目录。
- 中断后以相同环境及目录重新运行 bash run_ctr12.sh。每 250 步及第一轮末保存模型、优化器、随机数状态和累计损失。训练完成后保留两轮权重，清理临时优化器。若断在评估，只重做评估。已成功的组自动跳过。启动参数不同时使用不同的 CTR_OUT。
- 可单独执行 bash run_ctr12.sh check、prepare、smoke 或 report。report 从已完成组的本地分数重算跨模型比较，请在训练进程退出后执行。运行中可随时读取 summary.md、progress.json 和各任务的 status.json。

## 实验设计

种子依次为 42、73、137。每个种子按下表顺序训练，不复用旧的留出训练检查点。

| 组 | 中间三个 Block | 出口 0 / 1 / 2 / 3 的 BCE 权重 |
|---|---|---|
| loop_multi | 参数共享 | 0.25 / 0.25 / 0.25 / 0.25 |
| stack_multi | 参数独立 | 0.25 / 0.25 / 0.25 / 0.25 |
| loop_last | 参数共享 | 0 / 0 / 0 / 1 |
| stack_last | 参数独立 | 0 / 0 / 0 / 1 |

LoopCTR 使用[官方版本 be32b9a](https://github.com/TangJiakai/LoopCTR/tree/be32b9a7aacc05b9a92281d0ee3d911673081776)。StackCTR 在本仓库用三个独立的官方中间块重建。两者共用相同结构的 Embedding、Entry、Exit 和预测头。相同种子的两类模型在这些部分和第一块上初值相同。Stack 另两块独立初始化，参数量随之增加。初始化后重置随机数，让四组从相同的 dropout 随机状态出发。每轮使用相同的训练行排列和批内长度排序。

四组每次前向均执行四个出口。仅末层组只对末层 BCE 求梯度，梯度可回传到全部中间层。各组都保留修正后的 masked MoE 均衡项，系数 0.01。Stack 中间三个独立块的均衡项取平均，避免增加额外的三倍惩罚。两种模型绑定为同一权重时，单元测试核对前向、均衡项与共享梯度。

- 训练全集 2,608,764 行，固定两轮，共 2,548 次更新。最后一个不足 2,048 的批次保留。每组仅评估第二轮末，验证集为 0，不根据测试结果选择轮次。
- AdamW，学习率 0.001，嵌入权重衰减 0.0001，其他参数权重衰减 0，梯度裁剪 10，FP32。有效批次 2,048，微批次 256，末批按真实行数加权。
- 原始测试集 384,806 行，192,403 个用户。AUC 和 BCE 以曝光为单位，GAUC 以双标签用户的曝光数加权，同分按半分处理。

## 怎样读结果

每组记录 4 个原生出口以及 8 种单独的干预。user@1 表示 User 保留第一层状态，其他位置一直更新到第三层。已停止的位置仍可作为上下文被读取。之后的块用干预后的表征重算，最终仍调用同一个 Exit。item、category 和 sequence 分别表示目标商品、目标类别和包括边界位置的整段历史。每个角色各测第 1、2 层停止。保留密集计算，评估质量，不据此推断加速。

主比较为 user@1。对每个模型先算 D = AUC(user@1) − AUC(exit3)。比较两种监督下各自的 D(Loop) − D(Stack)，再算交互项 [D(loop_multi) − D(stack_multi)] − [D(loop_last) − D(stack_last)]。交互项为正表示多出口监督使共享与独立两组的早停收益之差向正方向移动。需要同时看绝对 AUC，防止把基线变差当作停止后模型变好。其他角色和深度作为探索性对照。

| full 目录下的文件 | 内容 |
|---|---|
| summary.md | 每组出口 1、3 的分数，User@1 收益及各角色跨种子比较 |
| progress.json | 完成和剩余任务，完成时有 12 组，remaining 为空 |
| metrics.csv | 144 行绝对 AUC、GAUC、BCE |
| contrasts.csv | 276 行差值和按用户配对的近似 95% 区间。原生出口行比较绝对分数，干预行比较相对本模型出口 3 的变化 |
| means.csv | 逐指标种子均值、样本标准差和正差值次数。BCE 负差更好，n 表示实际完成数 |
| seedN/组名/history.json | 每轮四个出口的训练 BCE、任务损失和加权 MoE 项 |

区间基于固定模型的用户影响函数，种子共用测试集。区间不覆盖重新训练的不确定性，也未做多重比较校正。最终以进程退出码 0、CTR12_COMPLETE 和完整的 progress.json 为准。仅回传汇总，原始数据、逐条分数和权重保留在服务器。
