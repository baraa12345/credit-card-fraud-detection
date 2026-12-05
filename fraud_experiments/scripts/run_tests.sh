#!/usr/bin/env bash
# Synthetic-data test suite (no project data is opened).
cd "$(dirname "$0")/.." && python -m pytest -q "$@"
