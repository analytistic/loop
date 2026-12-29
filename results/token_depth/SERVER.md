# 单卡 Amazon 训练

在服务器已经存在的 LoopCTR 仓库根目录操作，保留原有数据、权重和工作树。代码兼容 6facb5f 和 52b5978 版本。只使用分配的一张卡，保留调度器给的 CUDA_VISIBLE_DEVICES。没有调度器时先指定分配到的物理卡号。

1. 使用之前的 Python 3.11+ 和 CUDA PyTorch 环境。默认优先使用仓库下的 .venv/bin/python，可用环境变量 PYTHON 指定其他解释器。
2. 确认 data/amazon_prefix_v1 指向有效的本地磁盘缓存。不要在不支持 mmap 的挂载点重建缓存。脚本在无缓存时会下载并校验 Amazon ZIP。已有缓存的机器无需再下载。
3. 在持久会话里运行下列命令。脚本先运行数值对照，再依次跑 11、31、13、33、22、21、12、32、23，每组独立训练两个 epoch。中断可按原命令恢复。同一目录不能并发启动第二份。

```bash
set -eo pipefail
mkdir -p runs/token_depth/seed42
bash loop_ttt/run_token_depth.sh 42 2>&1 | tee -a runs/token_depth/seed42/console.log
cat results/token_depth/seed42.md
```

进度在 runs/token_depth/seed42/status.json，单组详细进度在相应子目录的 status.json。若已有来自其他设备的同名实验目录，使用独立工作目录并保留旧结果。不要更改批次、数据划分、训练轮数或模型超参。检查九组各完成 2480 步，最终 status.json 的 event 为 report_complete。回传 results/token_depth 下的 seed42.md、seed42.json 和 seed42_selection.json 即可，权重和逐条预测留在服务器。
