#!/usr/bin/env bash
# One analyzer shard over its slice of the not-yet-analyzed historic strict-C candidates (D-20261002-45). Resumable.
# Instance name: <generation>-<NNN>, e.g. g2-017 reads reshard-g2/d-017.jsonl and writes admitted-d017 / audit-d017 beside it.
set -u
H=$HOME/c-models/.logs/historic-rerun-20261001; W=/home/user/c-models-workspaces/historic-hr-971d1589
gen=${1%%-*}; i=${1#*-}; R=$H/reshard-$gen
out=$R/admitted-d$i.json; mode=--fresh; [ -f "$out" ] && mode=--resume
cd $W; export STRICT_C_STATE_PROOF=1
exec nice -n 10 $HOME/c-models/.venv/bin/python3.12 scripts/admit_output_candidates.py $mode --max-new 1000000 --save-every 50 \
  --source $R/d-$i.jsonl --out $out --audit-log $R/audit-d$i.jsonl --container-image cmodels-strict-c-verifier:ubuntu24
