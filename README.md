# ECI 的数学原理 · 复现实验

用 Epoch AI 的真实评测成绩演示如何从 IRT 和 Beta 似然得到能力后验，再比较全量拟合中的两种 NUTS 配置。这里收录中文文章《ECI 的数学原理》上下篇用到的实验代码、少量教学数据和已保存的结果。

## 先跑教学实验

在仓库根目录执行。前三种实验只用 Python 3.11+ 标准库。

```bash
python3 rsi/build/eci_posterior_experiment.py
python3 rsi/build/eci_posterior_experiment.py --draws 60000
python3 rsi/build/eci_hierarchical_experiment.py
python3 rsi/build/eci_mass_matrix_experiment.py
```

第一个命令用三款模型、两项基准的六格成绩穷举 43,740 组候选参数。Claude Sonnet 4 的网格 ECI 均值为 143.041，90% 等尾可信区间为 [136.667, 150.000]。加上 `--draws 60000` 可把穷举结果与 Metropolis 抽样对照。分层实验再加入 SimpleBench。质量矩阵实验使用二维正态目标演示参数相关性的影响。

## 复跑全量拟合

需要 Git、curl 和 [uv](https://docs.astral.sh/uv/)。下面的命令从 Epoch 下载公开数据，并用 Epoch 锁文件中的依赖运行其原始实现。Epoch 的下载地址会更新。先核对 SHA-256，哈希一致时才是文章使用的输入快照。

```bash
git clone https://github.com/epoch-research/eci-public.git
git -C eci-public checkout e04929ab751531e558b1a61e86f436487c710ef8
curl -fsSL https://epoch.ai/data/benchmark_data.zip -o benchmark_data.zip
shasum -a 256 benchmark_data.zip
# 2026-12-08 快照：3178daf25c4485efc0927b878f0623ec05ec642039e101b7acea1ef0e0241be3

OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
uv run --project eci-public --frozen python rsi/build/eci_epoch_reproduction.py \
  benchmark_data.zip eci-results

OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
uv run --project eci-public --frozen python rsi/build/eci_epoch_reproduction.py \
  benchmark_data.zip eci-results-seed-12346 --diagonal-only --seed 12346
```

[结果目录](writing/eci-reproduction/)收录逐模型对照和采样诊断。纯对角运行未通过收敛检查，结果用于比较采样器表现。

## 数据来源

- [Epoch AI，Capabilities & benchmarking 数据](https://epoch.ai/benchmarks/use-this-data)。`grid-input.csv` 摘录 2026 年 12 月 8 日快照中的九条公开结果，并列出原始得分、归一化口径和归一化后成绩。基准为 GPQA Diamond、WeirdML 和 SimpleBench。Epoch 的数据授权与原始来源说明见其数据页。
- [Epoch AI，ECI 方法文档](https://epoch.ai/data/eci-documentation/methodology)与[贝叶斯版技术报告](https://epoch.ai/publications/eci-bayesian-methodology)。全量对照结果由本仓库的复现脚本调用 Epoch 的公开实现生成。
