# 三个公开数据集上的交互方向实验

使用 [CTR18 的六种结构](CTR18.md)，分别训练 42、73、137 三个种子。主要比较是同一数据集、同一种子下 uu_multi 相对 loop_multi 的最终出口表现。保留 Stack 和三组等参数量的 QKV 拆分对照，观察不同深度的训练与测试损失。不要跨数据集混算 AUC。

## 八卡启动

从原 loop-ctr18 的上一级目录开始。使用调度器实际分配的 GPU，确认没有其他任务占用。若旧 Amazon 任务仍在运行，保留旧目录和进程，让新脚本使用相同的 CTR18_OUT。脚本会先准备数据，等待旧目录的写锁释放后再启动训练。只在同一节点、同一套支持 flock 的文件系统上共享输出目录。

```bash
git clone --single-branch -b experiment/ctr-interactions https://github.com/analytistic/loop.git loop-ctr54
cd loop-ctr54
export CTR18_GPUS=8
setsid nohup bash run_ctr54.sh >>ctr54.log 2>&1 </dev/null &
echo $! > ctr54.pid
tail -f ctr54.log
```

每组独占一张可见卡。按结构、种子、数据集分配任务，空闲卡领取下一组。旧 CTR18 任务使用相同训练配置、数据指纹和输出路径时自动跳过。CTR12 的两类 Amazon 基线也可按原协议复用。训练使用全局 batch 2,048，单卡内按 256 条微批累积，保留尾批。脚本不改变父进程的 GPU 掩码。不同卡的耗时只作参考。

- PYTHON 可指定 Python 3.11+ 的 CUDA PyTorch 环境。默认依次尝试当前目录、同级 loop-ctr18、loop-ctr12 和 loop 的 .venv，最后尝试 python3。
- CTR_CACHE 指向已校验的 Amazon 数组目录，默认是 $HOME/loop_cache/ctr12_amazon。ROLE_CACHE 指向淘宝和快手的本地盘数组缓存父目录，默认是 $HOME/loop_cache/ctr54_v1。避免在不支持大文件 mmap 的挂载盘上建缓存。
- 如果已有本仓库转换的可信数据，可设置 CTR54_PROCESSED 为同时含 taobaoads 和 kuaivideo 子目录的 processed 目录。未设置时读取当前仓库 data/processed，缺失会按校验和下载 RecZoo ZIP 并转换。首次准备数据可能耗时较长。脚本只应读取可信的本地 pickle。
- CTR18_OUT 指向已有 Amazon 输出的父目录，例如 ../loop-ctr18/runs/ctr18，内含 full 和 smoke。默认优先用当前仓库 runs/ctr18，若不存在则尝试同级 loop-ctr18/runs/ctr18。CTR12_FULL 直接指向旧 CTR12 的 full 目录。CTR54_OUT 默认是当前仓库 runs/ctr54。所有路径建议使用绝对路径。
- 从零运行建议总共预留至少 180 GiB 可用空间，含数据转换、缓存、大词表权重、临时优化器检查点和评估文件。只准备数据可运行 bash run_ctr54.sh prepare。check 运行单元测试，smoke 在真实词表上跑小规模检查，report 重建汇总。默认 run 执行测试、smoke 和正式任务。单组日志在对应 seed 和模型目录的 worker.log。中断后使用相同路径和命令重启即可。
- 正式训练中，Amazon 每 250 步、其余两套每 1,000 步保存可恢复检查点。第二阶段扩展到多数据集时，已有 Amazon 组使用之前的签名和原输出位置。只有匹配协议的已完成任务能被跳过。

## 数据和训练

| 数据集 | 训练行数 | 测试行数 | 额外验证 | 每轮更新 | 轮数 | 测试正例 | 可算 GAUC 的用户 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Amazon Electronics | 2,608,764 | 384,806 | 0 | 1,274 | 2 | 192,403 | 192,403 |
| TaobaoAds | 21,929,911 | 3,099,515 | 0 | 10,708 | 1 | 155,437 | 97,990 |
| KuaiVideo | 10,931,092 | 2,730,291 | 0 | 5,338 | 1 | 528,180 | 9,973 |

使用 [RecZoo 公开包](data/README.md) 的 train.csv 和 test.csv 原始划分，不抽验证集，不重采样。所有作业启动前按原顺序检查用户 ID、目标商品或广告 ID 和点击标签的 SHA256 指纹，ID 均按模型输入约定加 1。可运行 python -m loop_ttt.check_ctr_splits --data data 从三个 ZIP 独立复查。Amazon 另校验全部特征和历史数组。指纹验证的是公开划分和指定列，原作者的原始转换脚本未公开。

按 [官方版本说明](https://github.com/TangJiakai/LoopCTR/blob/be32b9a7aacc05b9a92281d0ee3d911673081776/README.md) 使用数据集特定超参数，固定 Amazon 第 2 轮、淘宝和快手第 1 轮。Amazon 与淘宝沿用本项目选择的修正后 masked MoE，系数 0.01。原论文这两组使用修正前的目标。淘宝 d_attn 为 64，非序列输入含价格在内共 17 个字段。快手保留正负两路历史和冻结的视觉嵌入，非嵌入权重衰减 0.0005，MoE 辅助项系数为 0。AdamW，学习率 0.001，嵌入权重衰减 0.0001，FP32，四出口 BCE 等权。训练集不读取 test 标签。

AUC 和测试 BCE 使用所有曝光。GAUC 只统计同时有正负曝光的用户，按其曝光数加权。用户内成对损失先对每位用户全部正负组合计算 softplus(负分减正分) 均值，再按与 GAUC 相同的权重聚合。成对损失只作评价。用户配对区间描述固定模型的抽样波动，不能替代跨种子复现。

## 完成检查

正式全量任务的结束标志是 CTR54_COMPLETE。CTR54_SMOKE_OK 只代表小规模检查。查看 CTR54_OUT/full 下的汇总。

- progress.json 应有 54 组，remaining 为空。出现 CTR54_FAILED 时按 worker.log 处理，重启后复用已完成组。
- metrics.csv 共 288 行，不含表头。每轮每个出口记录训练 BCE、测试 BCE、AUC、GAUC 和成对损失，附训练任务均值、加权 MoE、总损失、参数量和最终出口耗时。
- contrasts.csv 共 576 行，比较方向为前者减后者。means.csv 提供每个数据集、出口和轮次的跨种子均值、标准差和有利方向的种子数。summary.md 按数据集列出最终轮指标。
- 只回传汇总，不上传原始数据、权重、训练状态或逐条预测。

## 跨深度历史注意力首选重合率

在原 CTR54 工作目录运行 `bash run_history_overlap.sh`。沿用启动 CTR54 时的路径环境变量和 Python 环境。在一张空闲卡上依次读取 3 个数据集 × 3 个种子 × Loop 和 Stack 的多出口检查点，Amazon 用第 2 轮，另两套用第 1 轮。只前向，不改权重或原始输出。也可用 `--datasets amazon --seeds 73 137` 筛选。路径沿用 CTR54 的 CTR18_OUT、CTR54_OUT、CTR_CACHE、ROLE_CACHE 和 CTR54_PROCESSED。原始输入和本地缓存应已存在。

- 只取中间三次计算中 Global 查询对真实历史位置的注意力。去掉每路序列各自的 BOS、EOS 和填充，快手的正负历史合在一起比较。按头求和再对历史归一化。首选指注意力最高的位置，出现并列时取两个首选集合的交并比。
- 每条记录的各 Global 字段等权，各测试记录等权。主统计 top1 是第 1 与 2 层、第 1 与 3 层两项重合率的平均。TV 是相同两组历史权重分布总变差距离的平均。第 2 与 3 层单列。nonempty 排除无历史样本，at_least_two 还排除只有一条历史的样本。
- 默认输出在 runs/history_overlap。paired.csv 按数据集、种子和历史范围报告 Loop、Stack 和两者之差，重合率用 0 到 1 的比例表示。by_field.csv 含每个字段的明细。每个模型完成后缓存聚合统计，同样命令重跑可跳过已有结果。缺失模型会列出路径并返回非零状态，不会触发补训。用 --out 指定单独的结果目录可避免不同筛选条件共用汇总表。
