# 三个公开数据集

从仓库根目录执行，或进入 data 后执行 `bash launch.sh`。默认下载全部 ZIP 到脚本所在目录，支持续传、校验、重复运行。只下载需要 Bash、curl 和 Python 3。预处理 KuaiVideo 还需要 h5py 和 NumPy，推荐使用已激活的项目环境。

```bash
bash data/launch.sh                      # 下载全部并校验，约 4.84 GB
bash data/launch.sh amazon               # 仅 Amazon
bash data/launch.sh taobaoads kuaivideo  # 可组合
bash data/launch.sh --check              # 离线校验全部
bash data/launch.sh amazon --extract      # 另存原始 CSV 到 data/raw/amazon/
bash data/launch.sh --prepare             # 直接从 ZIP 生成三套官方输入
```

| 数据 | 命令参数 | 下载量 | 原始文件解压后 |
|---|---|---:|---:|
| [Amazon Electronics](https://huggingface.co/datasets/reczoo/AmazonElectronics_x1) | amazon | 131.71 MB | 309 MB |
| [TaobaoAd](https://huggingface.co/datasets/reczoo/TaobaoAd_x1) | taobaoads | 2.44 GB | 18.68 GB |
| [KuaiVideo](https://huggingface.co/datasets/reczoo/KuaiVideo_x1) | kuaivideo | 2.27 GB | 16.54 GB |

默认来源为 Hugging Face RecZoo。每个 ZIP 使用 `SHA256SUMS` 中的本地实测指纹校验。中断后重新执行同一命令即可续传。若服务器使用自己的 Hugging Face 镜像，可设置 `HF_ENDPOINT`，保留校验。用 `PYTHON=python` 指定解释器。请遵守各数据集的使用条款。

`--prepare` 无需 `--extract`。脚本流式生成 `data/processed/<数据集>/train.pkl`、`test.pkl`、`vocab.pkl` 和 `manifest.json`。官方训练器还会在首次训练时生成 NumPy 缓存，建议为全部训练预留至少 100 GB 可用空间。中途停止后可重新执行。校验失败的既有 ZIP、与当前脚本不兼容的输出目录不会被静默覆盖。

转换使用公开包原始切分和行序。分类 ID 加 1，0 用于 padding。Amazon 保留前 100 个对齐的商品与类别。TaobaoAds 采用 clk、17 个非序列字段与三个长度 50 的历史字段，customer 映射为 customer_id，price 保持浮点数。KuaiVideo 采用 is_click，正负历史各取前 100 项，按 HDF5 key 映射 64 维物品向量，未匹配的位置为零。第三方原始 pickle 请勿直接加载。

### 转换结果验证

```bash
python data/check.py --forward amazon  # 检查一个已经处理好的数据集
python data/check.py --forward         # 依次检查三个数据集
```

实测在本机将三个 ZIP 全量转换为官方训练器格式。下面的体积不含首次训练生成的 NumPy 缓存。每个训练集和测试集各用官方读取器检查了前 8,192 条，抽取 32 条在 CPU 上做一次四出口前向，均通过有限值和形状检查。参数量含冻结的视觉向量表。

| 数据集 | 训练条数 | 测试条数 | 转换后 | 模型参数量 |
|---|---:|---:|---:|---:|
| Amazon | 2,608,764 | 384,806 | 239 MiB | 17,666,281 |
| TaobaoAds | 21,929,911 | 3,099,515 | 约 14 GiB | 232,334,505 |
| KuaiVideo | 10,931,092 | 2,730,291 | 约 9.9 GiB | 416,933,865 |
