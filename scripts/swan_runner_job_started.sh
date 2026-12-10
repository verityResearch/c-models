#!/bin/sh
set -eu

exec /usr/bin/python3 \
  /usr/local/libexec/c-models/swan_runner_admission.py start
