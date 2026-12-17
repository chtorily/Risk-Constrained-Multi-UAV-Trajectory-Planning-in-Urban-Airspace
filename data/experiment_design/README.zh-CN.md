# 实验设计

[English](README.md) · **简体中文**

五份任务清单共包含 **9,510 个互不重复的规划任务**。每条记录都列出场景、主要实验条件，以及复用同一次运行结果的其他实验条件。即使多张论文表格引用同一任务，统计总数时也只计一次。

## 五个批次分别检验什么？

| 任务清单 | 批次标识 | 任务数 | 实验内容 |
| --- | --- | ---: | --- |
| [主基准实验](task_manifests/main_benchmark_tasks.json) | `base` | 8,880 | 比较基线方法、消融设置、不确定性水平、排队策略和参考风险分配方案 |
| [风险感知冲突搜索（CBS）](task_manifests/risk_aware_cbs_tasks.json) | `cbs` | 90 | 在 900 秒求解时限下，分别对 10、20 和 50 架无人机的机队进行配对比较 |
| [对角线缓冲距离](task_manifests/diagonal_buffer_tasks.json) | `diagonal` | 240 | 比较精确的网格对角线长度与主基准实验采用的取整缓冲距离 |
| [虚假申报保证金](task_manifests/false_claim_deposit_tasks.json) | `deposit` | 180 | 比较如实申报与单个申报者偏离如实申报的五种情形 |
| [迭代风险分配（IRA）](task_manifests/iterative_risk_allocation_tasks.json) | `ira` | 120 | 将迭代风险分配与均匀分配、自适应分配分别进行配对比较 |

## 如何比较实验结果？

- [风险感知 CBS 比较方案](protocols/risk_aware_cbs_comparison.json)规定配对的参照条件与评价指标。
- [虚假申报保证金实验方案](protocols/false_claim_deposit.json)列出申报方式、参数组合与任务分配。
- [迭代风险分配实验方案](protocols/iterative_risk_allocation.json)列出参照运行记录与各分配方案的比较条件。
- [主要 Holm 检验清单](statistical_analysis/primary_holm_comparisons.json)列出 204 项比较。加上涉及风险感知优先级搜索（PBS）的 6 项比较，主要检验族共含 210 项。CBS 扩展实验的 12 项比较单独构成一个检验族。

## 任务如何对应论文表格？

以论文表 20 为例，对角线缓冲距离实验选取 240 个使用精确对角线长度的任务，并复用主基准实验中 240 个使用取整缓冲距离的任务。复现该表需要 480 个任务，其中复用的 240 个任务已计入主基准实验。

[论文表格索引](../../docs/manuscript_mapping.md)列出各表对应的输出文件名，[复现指南](../../docs/reproducibility.md)说明如何运行实验。[路径映射表](../path_registry.json)保留原始批次标识，便于将新结果与归档指纹进行比较。
