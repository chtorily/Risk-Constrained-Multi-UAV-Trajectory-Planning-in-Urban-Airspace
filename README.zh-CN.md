# 城市空域风险约束的多无人机航迹规划：基于体素–时间概率占据的框架

[English](README.md) · **简体中文**

*Risk-Constrained Multi-UAV Trajectory Planning in Urban Airspace: A Voxel–Time Probabilistic Occupancy Framework*

两架无人机沿规划航迹飞行时，即使名义间距满足要求，定位与跟踪误差仍可能使它们在实际飞行中相互接近。P3DA\* 在搜索航迹时，既检查连续时间内的名义间距，也利用位置误差分布估计多架无人机在同一时刻占据同一体素的概率上界，并据此约束风险。

仓库提供规划算法、对比方法、风险审计程序和 **9,510 个固定的规划任务**。每个任务定义了一组求解输入。运行后，可以用[历史结果指纹](data/fingerprints/historical_fingerprints.csv)逐项核对新结果。

[实验设计](data/experiment_design/README.zh-CN.md) · [论文表格索引](docs/manuscript_mapping.md) · [复现指南](docs/reproducibility.md) · [数据来源](docs/data_provenance.md)

## 从环境检查开始

建议先校验全部 9,510 个任务定义，再执行 5 个规划任务。请使用 Python 3.11 或更高版本，在仓库根目录运行以下命令。采用可编辑安装，程序可以直接读取仓库内的基准数据。

```bash
git clone https://github.com/chtorily/Risk-Constrained-Multi-UAV-Trajectory-Planning-in-Urban-Airspace.git
cd Risk-Constrained-Multi-UAV-Trajectory-Planning-in-Urban-Airspace
python -m venv .venv
```

在 Linux 或 macOS 下用 `source .venv/bin/activate` 激活虚拟环境。在 Windows PowerShell 下用 `.\.venv\Scripts\Activate.ps1`。

```bash
python -m pip install -e ".[test]"
python -m pytest -q
p3da verify-inputs --suite full
p3da certificate verify
```

输入校验会核对文件完整性，并检查全部任务在读取和重新序列化后是否保持一致。这一步不会启动求解器。[数值误差证书](docs/certificate.md)给出体素概率质量计算的绝对误差上界，该数值不能解释为机队碰撞概率。

### 运行 5 个规划任务

```bash
p3da reproduce --suite smoke --output smoke_results
p3da compare-fingerprints smoke_results
```

这组小规模测试使用 10 架无人机，场景索引为 24。完成后可以查看两个文件。

- `smoke_results/reports/setting_outcome_counts.csv` 汇总各组机队的完成、风险审计和超时情况。
- `smoke_results/comparison.csv` 逐项列出新结果与历史指纹的差异。程序单独标记接近时限的计时偏差。若要把这类偏差也计为失败，可在比较命令中加入 `--strict-deadline`。

## 以论文表 20 为例复现实验

表 20 比较两种缓冲距离。栅格边长为 20 米，精确对角线长度为 20√2 米，取一位小数后为 28.3 米。这组实验从主基准中选取 240 个使用近似值的任务，与另外 240 个使用精确值的任务配对。

```bash
p3da reproduce --suite diagonal-buffer --output buffer_results
```

在 `buffer_results/reports/` 下，`diagonal_buffer_counts.csv` 给出汇总计数，`buffer_pairs.csv` 保留逐场景配对记录。

| 研究问题 | 实验套件 | 任务数 |
| --- | --- | ---: |
| 求解时限如何影响机队规划结果？（表 19） | `deadlines` | 4,680 |
| 缓冲距离的舍入如何影响准入？（表 20） | `diagonal-buffer` | 480 |
| 在 900 秒时限下，各风险感知方法表现如何？（表 27 计数） | `risk` | 270 |
| 哪些任务支持两组完整的 Holm 多重检验？ | `manuscript-holm` | 7,830 |
| 虚假优先级申报如何影响其他请求？ | `false-claim-deposit` | 180 |
| 迭代风险分配如何影响规划结果？ | `iterative-risk-allocation` | 120 |
| 如何运行全部五个批次及采样分析？ | `full` | 9,510 |

不同套件会复用同一任务，任务数不能直接相加。请为每次选择使用独立的空输出目录。单独运行迭代风险分配套件会执行 120 个规划任务。配对分析还需要已完成的基础批次，请使用 `full`。全量规划与采样耗时较长，建议先完成小规模测试。

```bash
p3da reproduce --suite full --workers 1 --output full_results
p3da compare-fingerprints full_results
```

[论文表格索引](docs/manuscript_mapping.md)列出了各表对应的输入、输出文件及部分结果的命名规则。[复现指南](docs/reproducibility.md)说明了跨机器运行时如何判断结果差异。

## 代码导航

| 功能 | 源码 |
| --- | --- |
| 航迹搜索与机队规划 | [规划算法](src/p3da/planning/) · [多智能体对比方法](src/p3da/mapf/) |
| 概率占据模型与风险审计 | [风险计算](src/p3da/risk/) |
| 任务定义与求解器选择 | [基准实验](src/p3da/benchmarks/) |
| 配对检验与论文表格 | [实验分析](src/p3da/analysis/) · [统计检验](src/p3da/stats/) · [结果报告](src/p3da/reporting/) |
| 完整性与数值校验 | [验证程序](src/p3da/verification/) · [测试](tests/) |

## 许可与引用

代码和[随仓库发布的衍生数据](data/LICENSE-DATA.md)采用 [MIT 许可](LICENSE)。仓库提供由建筑数据生成的体素栅格，未分发第三方原始建筑矢量文件。另见[第三方许可声明](LICENSES/THIRD_PARTY.md)及[引用信息](CITATION.cff)。
