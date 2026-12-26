#!/usr/bin/env bash
# Ceiling arithmetic + the speed-lab non-goals. No GPU, no server, no clone.
#
#   ./scripts/phase/inference_ceiling_unit.sh
#
# Doc: docs/upstream/inference-optimisation-borrowings.md
#      docs/research/inference-speed-lab.md
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "== inference ceiling: arithmetic =="
python3 scripts/phase/inference_ceiling.py --check

echo "== inference speed: docs present =="
test -f docs/upstream/inference-optimisation-borrowings.md
test -f docs/research/inference-speed-lab.md
test -f scripts/phase/inference_ceiling_ornith.json

echo "== inference speed: lab stays off production ports =="
grep -q '11434' docs/research/inference-speed-lab.md
grep -q '8081' docs/research/inference-speed-lab.md
grep -q '18082' docs/research/inference-speed-lab.md

echo "== inference speed: harness that stops servers stays out =="
grep -q 'queue.sh' docs/upstream/inference-optimisation-borrowings.md
if find scripts runtime server \( -name 'queue.sh' -o -name 'mem.sh' \) | grep -q .; then
  echo "error: donor queue.sh / mem.sh landed in the tree" >&2
  exit 1
fi

echo "== inference speed: index links =="
grep -q 'inference-optimisation-borrowings.md' AGENTS.md
grep -q 'inference-speed-lab.md' docs/research/README.md
grep -q 'inference-optimisation-borrowings.md' docs/upstream/tracker.md

echo "PASS: inference_ceiling_unit"
