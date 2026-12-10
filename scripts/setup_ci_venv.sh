#!/usr/bin/env bash
# Shared full-suite environment; run from the repository root.
set -euo pipefail

requirements_key="$(
  {
    python3 --version
    sha256sum \
      gem_pipeline/requirements.txt \
      strict_c_pipeline/requirements.txt \
      english_meaning_pipeline/requirements.txt
  } | sha256sum | awk '{print $1}'
)"
key_file=".ci-venv/.cmodels-ci-venv-key"
if [ -x .ci-venv/bin/python ] &&
   [ -r "$key_file" ] &&
   [ "$(cat "$key_file")" = "$requirements_key" ]; then
  .ci-venv/bin/python -m pip check
  exit 0
fi

python3 -m venv .ci-venv
.ci-venv/bin/python -m pip install --upgrade pip
.ci-venv/bin/python -m pip install \
  -r gem_pipeline/requirements.txt \
  -r strict_c_pipeline/requirements.txt \
  -r english_meaning_pipeline/requirements.txt \
  pytest pyyaml
.ci-venv/bin/python -m pip check
printf '%s\n' "$requirements_key" > "$key_file"
