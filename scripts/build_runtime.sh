#!/usr/bin/env bash
# Build the vision-runtime wheel + sdist into runtime/dist/.
# Usage: scripts/build_runtime.sh [python-executable]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${1:-${PYTHON:-python}}"

# Keep the bundled manifest schema identical to the shared contract.
cp "$ROOT/shared/schemas/model-manifest.schema.json" \
   "$ROOT/runtime/src/vision_runtime/schemas/model-manifest.schema.json"

"$PYTHON" -m pip show build >/dev/null 2>&1 || "$PYTHON" -m pip install --quiet build
rm -rf "$ROOT/runtime/dist" "$ROOT/runtime/build"
"$PYTHON" -m build "$ROOT/runtime" --outdir "$ROOT/runtime/dist"

echo
echo "Built artifacts:"
ls -l "$ROOT/runtime/dist"
echo
echo "Install with:  pip install \"$(ls "$ROOT"/runtime/dist/*.whl | head -n1)[onnx]\""
