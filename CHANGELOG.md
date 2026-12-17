# Changelog

## 1.1.0

- Restructure `src/p3da/` into clean domain subpackages (`core`, `risk`, `planning`, `mapf`, `io`, `runtime`, `benchmarks`, `analysis`, `stats`, `reporting`, `verification`, `cli`) with compatibility shims and a unified `p3da` console script.
- Consolidate frozen data paths under `data/` using `data/path_registry.json` and `PathResolver` while keeping all 9,510 benchmark `task_hash` values unchanged.
- Add root MIT `LICENSE`, `LICENSES/THIRD_PARTY.md`, `data/LICENSE-DATA.md`, `CITATION.cff`, `.gitattributes`, LF-normalized integrity checks, semantic report CSV filenames (`manuscript_table_map.json` + `--legacy-table-names`), and golden regression tests.

## 1.0.0

Frozen manuscript baseline with 9,510 benchmark tasks.
