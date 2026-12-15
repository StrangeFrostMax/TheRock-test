#!/usr/bin/env bash
# Offline test suite: no ROCm, no GPU, no compiler required.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
cd "$root"
python3 -m unittest discover -s tests -t tests "$@"
