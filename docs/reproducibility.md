# Reproducibility Guide

## Benchmark Structure and Batches

The complete benchmark (`--suite full` / `all`) spans **9,510** frozen tasks across five execution batches listed in the [experiment design](../data/experiment_design/README.md):

| Batch | Tasks | Contents |
| --- | ---: | --- |
| [base](../data/experiment_design/task_manifests/main_benchmark_tasks.json) | 8,880 | Primary baseline comparisons (`N=10..100`, 180 s / 900 s), NoRisk ablation, fixed-buffer scan, density matrix, queue policies, uncertainty sweep, Risk-aware PBS, reference-demand allocation |
| [cbs](../data/experiment_design/task_manifests/risk_aware_cbs_tasks.json) | 90 | Matched-risk `Risk-aware CBS` extension (`N=10, 20, 50` at 900 s) |
| [diagonal](../data/experiment_design/task_manifests/diagonal_buffer_tasks.json) | 240 | Exact `$20\sqrt{2}$ m` fixed-buffer recovery runs across `1.0 km^2` and `33.4084 km^2` grids |
| [deposit](../data/experiment_design/task_manifests/false_claim_deposit_tasks.json) | 180 | Priority misreporting single-claimant deviations (`truthful`, `single_01..05`) |
| [ira](../data/experiment_design/task_manifests/iterative_risk_allocation_tasks.json) | 120 | Iterative risk allocation (IRA) adaptation runs |

## Output Semantics and Statistical Reporting

- `reports/setting_outcome_counts.csv` (legacy alias `counts.csv`) summarizes completed fleets, risk-qualified fleets, and solver timeouts per setting.
- `reports/case_execution_counts.csv` (legacy alias `by_case.csv`) expands aliased configurations across cases; do not sum counts across aliased rows.
- `reports/preregistered_holm_tests.csv` (legacy alias `paired_tests.csv`) computes exact two-sided McNemar tests and Holm step-down adjustments over the two prespecified families (`primary` with `m=210` covering the 204 pairs in `data/experiment_design/statistical_analysis/primary_holm_comparisons.json` plus 6 Full vs Risk-aware PBS pairs, and `risk_cbs_extension` with `m=12`).
- Campaign exploratory tests inside `base/analysis/exploratory_endpoint_tests.csv` compute per-batch Holm adjustments strictly within that batch scope (`holm_scope=batch_exploratory`) and are separate from the prespecified manuscript tables.

## Deadline Sensitivity and Cross-Host Verification

`p3da compare-fingerprints <output_dir>` validates `selection.json.study_sha256` against `integrity.json` and checks every completed task against `data/fingerprints/historical_fingerprints.csv`:

- `same_except_timing`: bit-identical paths, risk audits, binary outcomes, and counters.
- `deadline_boundary_drift`: binary timeout flip where at least one side hit `timeout=1` within 5% of the task wall-clock budget.
- `different`: non-timing divergence (reported as failure).

Pass `--strict-deadline` (`--strict-wall-timeout`) to fail on boundary timeout flips as well, or `--skip-integrity-check` when inspecting runs produced against an earlier manifest hash.
