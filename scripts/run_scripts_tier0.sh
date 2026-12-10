#!/usr/bin/env bash
set -euo pipefail

# Source-only validation for the ordered scripts surface. Run from any cwd.
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"

python3 scripts/inventory_scripts_assets.py \
  --json .logs/scripts-assets/inventory.json \
  --markdown .logs/scripts-assets/catalog.md
python3 -m compileall -q scripts
PYTHONPATH=.:scripts pytest -q \
  scripts/tests/test_inventory_scripts_assets.py \
  scripts/tests/test_dedupe_case_study.py \
  scripts/tests/test_build_domain_dedupe_catalog.py \
  scripts/tests/test_scripts_dedupe_dispositions.py \
  scripts/tests/test_analyzer_wrapper_contracts.py \
  scripts/tests/test_root_scripts_ast_parse.py \
  scripts/tests/test_production_scripts_ast_parse.py
python3 scripts/check_docs_integrity.py
python3 scripts/check_decisions_ledger.py
