#!/usr/bin/env bash
# TTF borrowings host unit — the dense update, no clone, no GPU, no vendor.
#
#   ./scripts/phase/ttf_borrowings_unit.sh
#
# Doc: docs/upstream/ttf-borrowings.md · docs/design/training/ttf-ternary.md
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "== TTF: docs present =="
test -f docs/upstream/ttf-borrowings.md
test -f docs/design/training/ttf-ternary.md
test -f scripts/qat/ttf_update.py
test -f scripts/qat/compare_ttf_ste.py

echo "== TTF: noncommercial upstream stays out =="
grep -q 'PolyForm Noncommercial' docs/upstream/ttf-borrowings.md
grep -q 'does \*\*not\*\* vendor' docs/upstream/ttf-borrowings.md

echo "== TTF: not a train-server import =="
if rg -n --glob '!docs/**' --glob '!scripts/qat/**' --glob '!scripts/phase/**' \
  -e 'ttf_update|TTFLinear' \
  runtime training.py server x 2>/dev/null | head -20; then
  echo "error: TTF update imported outside scripts/qat" >&2
  exit 1
fi

echo "== TTF: CPU rule =="
python3 -m pytest scripts/qat/test_ttf_update.py -q --tb=short

echo "PASS: ttf_borrowings_unit"
