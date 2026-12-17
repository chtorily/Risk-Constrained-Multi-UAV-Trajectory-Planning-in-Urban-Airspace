# Manuscript Table and Report Mapping

`p3da report` writes semantic CSV filenames under `<output_dir>/reports/` together with `manuscript_table_map.json`. Passing `--legacy-table-names` additionally writes compatibility copies using the manuscript table numbers.

## Trace a table to its inputs

| Table | Experiment inputs | Suite |
| --- | --- | --- |
| 19. Deadline sensitivity | [Main benchmark](../data/experiment_design/task_manifests/main_benchmark_tasks.json) at 180 and 900 seconds | `deadlines` |
| 20. Diagonal buffer | [Exact diagonal](../data/experiment_design/task_manifests/diagonal_buffer_tasks.json) paired with the 28.3 m cases in the main benchmark | `diagonal-buffer` |
| 27. Risk-aware baselines | [CBS comparison protocol](../data/experiment_design/protocols/risk_aware_cbs_comparison.json) and [primary comparisons](../data/experiment_design/statistical_analysis/primary_holm_comparisons.json) | `manuscript-holm` for both complete Holm families |

See the [experiment design index](../data/experiment_design/README.md) for all task counts and protocols.

## Report filenames

| Semantic Filename | Legacy Alias (`--legacy-table-names`) | Manuscript Reference |
| --- | --- | --- |
| `setting_outcome_counts.csv` | `counts.csv` | Aggregate per-setting fleet counts |
| `case_execution_counts.csv` | `by_case.csv` | Per-case execution counts (includes aliases) |
| `scene_outcomes.csv` | `outcomes.csv` | Per-scene binary outcomes |
| `solver_timing.csv` | `timing.csv` | Per-task solver runtime and expansion diagnostics |
| `full_p3da_accepted_paths.csv` | `accepted_paths.csv` | 7,350 accepted trajectories across qualified Full P3DA* fleets |
| `deadline_sensitivity_counts.csv` | `table19.csv` | **Table 19** (paired 180 s vs 900 s completion and qualification) |
| `diagonal_buffer_counts.csv` | `table20_buffers.csv` | **Table 20** (28.3 m vs exact `$20\sqrt{2}$ m` diagonal recovery) |
| `diagonal_buffer_counts.partial.csv` | `partial_buffers.csv` | **Table 20** partial subset (for filtered `--size`/`--scene` runs) |
| `buffer_pairs.csv` | `buffer_pairs.csv` | Scene-level initial-separation diagnostic pairs |
| `risk_aware_baseline_counts.csv` | `table27.csv` | **Table 27** (`Full` vs `Risk-aware PBS` and `Risk-aware CBS`, 900 s) |
| `risk_aware_baseline_counts.partial.csv` | `table27_counts_partial_tests.csv` | **Table 27** partial subset (when prespecified Holm family is incomplete) |
| `preregistered_holm_tests.csv` | `paired_tests.csv` | Exact McNemar and Holm step-down tests (`m=210`, `m=12`) |
