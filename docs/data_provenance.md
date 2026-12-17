# Data Provenance and Registry

## Frozen Logical Keys and Physical Paths

The 9,510 benchmark tasks in `data/experiment_design/task_manifests/*.json` compute their `task_hash` from serialized task records whose `map_path`, `scenario_path`, and `case` fields retain their original logical path strings (`inputs/maps/...`, `data/shenzhen_corrected/...`, `inputs/scenarios/...`).

To organize distributed files cleanly while keeping all 9,510 reference `task_hash` digests unchanged:

- `data/path_registry.json` maps all 33 logical keys and physical paths to packaged files under `data/{maps,scenarios,priority_reports,validation,experiment_design,fingerprints}/` alongside their expected SHA-256 digests.
- `p3da.runtime.paths.PathResolver` rejects path traversal outside the repository root and verifies file digests on resolution.
- Runtime batch `source_snapshot/` directories preserve the logical key layout so downstream analysis scripts work identically on both fresh runs and archived outputs.

## Provenance Records

`data/PROVENANCE.json` preserves the `archived_sha256` and `package_sha256` records alongside each packaged file's clean `physical_path`:

- Maps (`data/maps/*.json`) and holdout scenarios (`data/scenarios/holdout_*.json`) match `archived_sha256 == package_sha256` byte-for-byte.
- The numerical error certificate (`data/validation/numerical_error_certificate.json`) matches `archived_sha256 == package_sha256` byte-for-byte.
- Six packaged scenario manifests (`data/scenarios/n{010..100}_master_3d_z5_8.json`) record distinct `archived_sha256` and `package_sha256` values as preserved in `PROVENANCE.json`.

All obstacle grids contain integer-indexed derived binary voxel occupancy arrays and grid metadata only. Original third-party Shenzhen building vector shapefiles are excluded pending redistribution rights (see [data/LICENSE-DATA.md](../data/LICENSE-DATA.md)).
