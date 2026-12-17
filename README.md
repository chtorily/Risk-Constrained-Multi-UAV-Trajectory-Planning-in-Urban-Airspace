# Risk-Constrained Multi-UAV Trajectory Planning in Urban Airspace: A Voxel–Time Probabilistic Occupancy Framework

**English** · [简体中文](README.zh-CN.md)

P3DA\* plans trajectories for multiple UAVs under position uncertainty. Two aircraft can maintain the required separation on their planned paths yet come closer when tracking errors displace them. P3DA\* therefore checks continuous separation along nominal trajectories and uses position-error distributions to bound the probability of occupying the same voxel at the same time.

This repository contains the planner, comparison methods, risk audits and **9,510 frozen planning tasks**. Each task specifies an input to the solver. The [reference fingerprints](data/fingerprints/historical_fingerprints.csv) let you compare a new run with the archived results.

[Experiment design](data/experiment_design/README.md) · [Manuscript tables](docs/manuscript_mapping.md) · [Reproducibility guide](docs/reproducibility.md) · [Data provenance](docs/data_provenance.md)

## Run a first check

Use Python 3.11 or later in a fresh virtual environment. Run the commands from the repository root. The editable install keeps the package beside its benchmark data.

```bash
git clone https://github.com/chtorily/Risk-Constrained-Multi-UAV-Trajectory-Planning-in-Urban-Airspace.git
cd Risk-Constrained-Multi-UAV-Trajectory-Planning-in-Urban-Airspace
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
p3da verify-inputs --suite full
p3da certificate verify
```

Validate all 9,510 task definitions before executing the five planning tasks. The input check verifies the distribution and checks serialization round trips without starting a solver. The [numerical certificate](docs/certificate.md) bounds the absolute error in voxel probability mass. This bound describes numerical precision, not a fleet collision probability.

### Run five planning tasks

```bash
p3da reproduce --suite smoke --output smoke_results
p3da compare-fingerprints smoke_results
```

The smoke suite uses 10 UAVs and scenario index 24. Inspect [the output definitions](docs/reproducibility.md), then open `smoke_results/reports/setting_outcome_counts.csv` for fleet outcomes and `smoke_results/comparison.csv` for task-level differences. The comparison reports wall-clock deadline drift separately. Add `--strict-deadline` to count it as a failure.

## Reproduce a manuscript table

For **Table 20**, compare the rounded 28.3 m buffer with the exact diagonal of a 20 m grid cell. The suite pairs 240 tasks from the main benchmark with 240 exact-diagonal tasks.

```bash
p3da reproduce --suite diagonal-buffer --output buffer_results
```

Open `buffer_results/reports/diagonal_buffer_counts.csv` for the aggregate counts and `buffer_results/reports/buffer_pairs.csv` for the individual pairs.

| Question | Suite | Tasks |
| --- | --- | ---: |
| How does the deadline affect fleet outcomes? (Table 19) | `deadlines` | 4,680 |
| How does rounding the buffer affect admission? (Table 20) | `diagonal-buffer` | 480 |
| How do risk-aware planners compare at 900 s? (Table 27 counts) | `risk` | 270 |
| Which tasks support the two complete Holm families? | `manuscript-holm` | 7,830 |
| How does a false priority claim affect other requests? | `false-claim-deposit` | 180 |
| How does iterative risk allocation change planning? | `iterative-risk-allocation` | 120 |
| How can I run all five batches and the sampling analyses? | `full` | 9,510 |

Suites overlap. Use a fresh output directory for each selection. The standalone allocation suite runs the 120 planning tasks. Use `full` for the paired allocation analysis, which also needs the completed base batch. For planning and sampling across the entire benchmark, allow substantially more time than for the smoke test.

```bash
p3da reproduce --suite full --workers 1 --output full_results
p3da compare-fingerprints full_results
```

The [table index](docs/manuscript_mapping.md) distinguishes partial reports from complete statistical families. The [reproducibility guide](docs/reproducibility.md) explains how to interpret differences across hosts.

## Explore the implementation

| Component | Source |
| --- | --- |
| Trajectory search and fleet planning | [planning](src/p3da/planning/) · [multi-agent baselines](src/p3da/mapf/) |
| Occupancy models and risk audits | [risk](src/p3da/risk/) |
| Task definitions and solver selection | [benchmarks](src/p3da/benchmarks/) |
| Paired tests and manuscript tables | [analysis](src/p3da/analysis/) · [statistics](src/p3da/stats/) · [reporting](src/p3da/reporting/) |
| Integrity and numerical checks | [verification](src/p3da/verification/) · [tests](tests/) |

## License and citation

The [MIT license](LICENSE) covers the code and [distributed data derivatives](data/LICENSE-DATA.md). The repository includes derived voxel grids and excludes the original third-party building shapefiles. See [third-party notices](LICENSES/THIRD_PARTY.md) and [citation metadata](CITATION.cff).
