#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    exec "$VIRTUAL_ENV/bin/python" scripts/run_extension.py "$@"
fi
exec .venv/bin/python scripts/run_extension.py "$@"
