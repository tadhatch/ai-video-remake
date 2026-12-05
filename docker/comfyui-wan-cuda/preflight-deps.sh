#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
lock=$(mktemp)
trap 'rm -f "$lock"' EXIT
uv pip compile --python-version 3.12.12 --python-platform x86_64-manylinux_2_36 \
  --no-build --index https://download.pytorch.org/whl/cu126 \
  --index-strategy unsafe-best-match --constraint constraints.txt --output-file "$lock" \
  torch-cu126.txt requirements.txt >/dev/null
printf 'Linux x86_64 CPython 3.12 wheel resolution passed.\n'
