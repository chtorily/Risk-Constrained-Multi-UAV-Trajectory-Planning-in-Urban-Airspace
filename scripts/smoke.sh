#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi

OUT="${1:-smoke_results}"

"$PY" -I -c "import numpy, scipy, psutil, mpmath" 2>/dev/null || {
  echo "Missing runtime dependencies for '$PY' under isolated mode (-I)." >&2
  echo "Install into a virtual environment instead of user site-packages: python -m pip install -e ." >&2
  exit 2
}

if "$PY" -I -c "import p3da" 2>/dev/null; then
  "$PY" -I -B -m p3da verify-inputs --suite full
  "$PY" -I -B -m p3da reproduce --suite smoke --output "$OUT"
  "$PY" -I -B -m p3da compare-fingerprints "$OUT"
else
  "$PY" -I -B reproduce.py check --suite all
  "$PY" -I -B reproduce.py pipeline --suite smoke --output "$OUT"
  "$PY" -I -B verification/compare.py "$OUT"
fi

cat "$OUT/reports/setting_outcome_counts.csv"
echo "Smoke verification complete. Reports at $OUT/reports"
