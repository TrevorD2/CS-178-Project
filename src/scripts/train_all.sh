#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

cd "$ROOT_DIR"

for cfg in configs/*.yaml; do
  [ -e "$cfg" ] || continue
  name="$(basename "$cfg" .yaml)"
  echo "=== Training config: $name ==="
  python -m src.train --config "$name"
done
