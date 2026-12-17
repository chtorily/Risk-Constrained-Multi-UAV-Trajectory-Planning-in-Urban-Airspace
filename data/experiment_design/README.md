# Experiment design

**English** · [简体中文](README.zh-CN.md)

The five task manifests contain **9,510 distinct planning tasks**. Each record identifies a scenario, a primary case and any other cases that reuse that run. Count each task once, even if it appears in several manuscript tables.

## What runs?

| Task manifest | Batch ID | Tasks | Scientific question or scope |
| --- | --- | ---: | --- |
| [Main benchmark](task_manifests/main_benchmark_tasks.json) | `base` | 8,880 | Baselines, ablations, uncertainty, queue policies and reference allocations |
| [Risk-aware conflict-based search (CBS)](task_manifests/risk_aware_cbs_tasks.json) | `cbs` | 90 | Matched comparison at 900 seconds for fleets of 10, 20 and 50 |
| [Diagonal buffer](task_manifests/diagonal_buffer_tasks.json) | `diagonal` | 240 | Exact grid diagonal compared with the rounded buffer in the main benchmark |
| [False-claim deposit](task_manifests/false_claim_deposit_tasks.json) | `deposit` | 180 | Truthful reporting and five single-claimant deviations |
| [Iterative risk allocation (IRA)](task_manifests/iterative_risk_allocation_tasks.json) | `ira` | 120 | Paired comparison with uniform and adaptive allocations |

## How are results compared?

- [Risk-aware CBS protocol](protocols/risk_aware_cbs_comparison.json) defines the matched reference cases and endpoints.
- [False-claim deposit protocol](protocols/false_claim_deposit.json) defines declarations, the parameter grid and task assignments.
- [Iterative risk allocation protocol](protocols/iterative_risk_allocation.json) identifies reference runs and conditions for the allocation comparison.
- [Primary Holm comparisons](statistical_analysis/primary_holm_comparisons.json) lists 204 comparisons. Six additional comparisons with risk-aware priority-based search bring the primary family to 210. The CBS extension has a separate family of 12.

## How do the tasks map to the paper?

For Table 20, the diagonal-buffer suite combines 240 exact-diagonal tasks with 240 rounded-buffer tasks from the main benchmark. The suite therefore selects 480 tasks without adding another 240 to the benchmark total.

See the [manuscript table index](../../docs/manuscript_mapping.md) for output filenames and the [reproducibility guide](../../docs/reproducibility.md) for execution details. The [path registry](../path_registry.json) preserves the original batch keys so archived fingerprints remain comparable.
