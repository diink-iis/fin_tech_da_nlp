#!/usr/bin/env bash
set -euo pipefail
# Validate only the reviewed benchmark files passed on the command line.
if [[ $# -lt 1 ]]; then
  echo "Usage: ./scripts_validate_benchmark.sh path/to/reviewed.jsonl [more files...]" >&2
  exit 2
fi
python -m benchmark.validate --require-approved "$@"
