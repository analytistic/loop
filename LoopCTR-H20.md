# LoopCTR 复现预算与模型大小

按 8 张 H20、全局批量 2,048、每个公开集训练一次三循环模型估算，三个数据集合计约 **3–10 H20 卡时**，中间情景为 **6.1 卡时**。只做 Amazon 与 TaobaoAds 约 **2.3–6.9 卡时**。这是用于申请资源的情景估算，尚无 H20 训练实测。一次训练就能评估固定深度 0、1、2、3 和 Oracle。

## 卡时怎么算

[论文附录 D 和表 6](https://arxiv.org/pdf/2604.19550#page=18) 给出了硬件及推理时间。[官方仓库的论文配置](https://github.com/TangJiakai/LoopCTR#paper-settings) 给出了全局批量和训练轮数。Amazon 在第 2 轮取得原文选用的模型，连续 2 轮无改善后停止，预算按跑完 4 轮算。另两个数据集各训练 1 轮。按下表公开训练集行数取完整批次。

| 数据集与公开下载 | 训练样本 | 轮数 | 全局更新步数 | 50 ms/步 | 100 ms/步 | 150 ms/步 |
|---|---:|---:|---:|---:|---:|---:|
| [Amazon Electronics](https://huggingface.co/datasets/reczoo/AmazonElectronics_x1) | 2,608,764 | 4 | 5,092 | 0.74 | 1.47 | 2.21 |
| [TaobaoAds](https://huggingface.co/datasets/reczoo/TaobaoAd_x1) | 21,929,911 | 1 | 10,707 | 1.55 | 3.09 | 4.64 |
| [KuaiVideo](https://huggingface.co/datasets/reczoo/KuaiVideo_x1) | 10,931,092 | 1 | 5,337 | 0.77 | 1.54 | 2.31 |
| 合计（H20 卡时） | | | 21,136 | 3.05 | 6.11 | 9.16 |

表中步时是三种预算假设，均指 8 卡同步完成一次全局参数更新的墙钟时间。总卡时 = 步数 × 每步秒数 × 8 ÷ 3,600 × 1.30。最后的 30% 给验证、Oracle 评估和存盘留余量。数据转换、缓存构建、超参搜索、失败重跑和新路由器训练另计。若实际为 200 ms/步，三套数据会用约 12.2 卡时。换用单卡时要重新测步时与显存。

[表 6](https://arxiv.org/pdf/2604.19550#page=20) 的三循环推理时间依次为 29.24、50.60、33.03 ms/批。训练涉及四次 Exit、反向传播和梯度同步。[开源实现](https://github.com/TangJiakai/LoopCTR/blob/master/code/src/models/loopctr.py#L162-L170) 会先计算全部专家，再选出两个输出。推理延迟和稀疏 FLOPs 都无法直接换算训练步时。首次上机时建议从训练日志取第 100 到 500 步的耗时差，除以 400，分别替换各数据集的假设值。

- 三个公开集各跑 3 个种子约 9–28 卡时，未含调参。
- 若补齐表 2 公开部分的 12 个对照模型，假设平均每个对照耗时是 LoopCTR 的 1/4 到 1/2，单种子合计约 12–65 卡时。这一项不确定性最高。官方未发布基线代码和训练计时，预算不含消融与完整超参搜索。
- 复现表 3 的训练深度扫描还需要分别训练 L=0、1、2。论文对 L=1、2 也外推到推理深度 3，官方评估脚本默认只支持推理到训练深度 L。

## 模型有多大

[表 6](https://arxiv.org/pdf/2604.19550#page=20) 报告激活或部署的稠密参数。下面的可训练总量按[开源模型配置](https://github.com/TangJiakai/LoopCTR/blob/master/code/configs/models/loopctr.yaml)、[特征定义](https://github.com/TangJiakai/LoopCTR/blob/master/code/src/data/feature_config.py)和[嵌入实现](https://github.com/TangJiakai/LoopCTR/blob/master/code/src/models/embedding.py)构建模型后统计，包含可学习的嵌入表和全部专家。M 表示百万参数。FP32 权重体积含冻结权重，不含梯度、优化器状态和激活。

| 数据集 | 论文零循环稠密参数 | 论文 1–3 循环稠密参数 | 含嵌入的可训练参数估算 | FP32 权重体积 |
|---|---:|---:|---:|---:|
| Amazon | 0.73 M | 1.27 M | 17.67 M | 71 MB |
| TaobaoAds | 0.59 M | 0.80 M | 约 232 M，按原始 ID 范围分配 | 约 929 MB |
| KuaiVideo | 0.74 M | 1.14 M | 209.30 M，另有约 207.38 M 冻结视觉参数 | 约 1.67 GB |
| InHouse | 1.15 M | 1.56 M | 未公开词表 | 未知 |

共享 Loop Block 意味着从 1 次循环增加到 3 次时，参数量不变。自适应模型需要保留 Loop Block。只有固定零循环部署才可移除这部分权重。

- Amazon 采用实际核验的用户、商品、类目基数，各加一个 padding 行。嵌入表为 16,397,312 个参数，其他参数 1,268,969 个，合计 17,666,281 个。
- TaobaoAds 用公开包的 17 个非序列字段和 3 个历史字段。按[公开数据的 ID 上限](https://huggingface.co/datasets/reczoo/TaobaoAd_x1)分配，假设历史品牌和类目的 ID 范围与目标字段相同，但各有独立的表。低频过滤和连续重编码会改变大小。仅按论文用户和广告数量各建一张 64 维表就约有 121 M 参数。
- KuaiVideo 按论文商品数和公开压缩包中 64 维的 item_visual_emb_dim64.h5 估算。公开实现会冻结这张表。作者的原始词表与权重均未发布。

## I2945 的复现风险

[公开仓库](https://github.com/TangJiakai/LoopCTR#public-datasets)提供模型、训练、评估与输入格式。三个 RecZoo 包的交互总量与论文表 1 逐一吻合，作者未确认使用完全相同的预处理和划分。需要自行转成 train.pkl、test.pkl、vocab.pkl。InHouse 的 6,115,949 条工业样本未公开。

Amazon 的两个 CSV 均通过数据卡校验。按列名计数得到 192,403 个用户、63,001 个商品和 801 个类目。论文表 1 的用户数、商品数恰好互换。按用户计算 GAUC 时应核实分组字段。训练脚本原本用测试 AUC 选模型，新实验宜独立划分验证集。

[表 2](https://arxiv.org/pdf/2604.19550#page=7) 中，三循环训练后最佳固定深度比零循环高 0.0013、0.0002、0.0002 AUC，Oracle 比最佳固定深度高 0.0130、0.0231、0.0138。[Oracle 实现](https://github.com/TangJiakai/LoopCTR/blob/master/code/src/engine/evaluator.py)使用真实标签，正样本偏向最高分，负样本偏向最低分。双峰分布本身无法证明难度可预测。

建议先在 Amazon 上冻结主干，用独立验证数据训练轻量的 0/1 循环路由器，在相同额外循环比例下比较随机路由、置信度排序与学习路由。测试时同时比较零循环和固定一次循环，测量包含路由、拆批与回填的端到端延迟。三个公开包的字段中都没有明确的请求 ID，若用同用户历史构造候选组，应单独标注为模拟请求。
