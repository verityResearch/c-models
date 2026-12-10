#!/bin/bash
# Operator-side availability wrapper. Never install gh credentials in a runner.
set -euo pipefail
case "${1:-}" in drain|resume) action=$1 ;; *) echo 'usage: swan_ci_on.sh {drain|resume}' >&2; exit 64 ;; esac
repository=TonyRHouston/c-models
# gh 2.45 supports pagination but not --slurp. Collect its JSON pages with jq;
# pipefail still rejects an API failure after a valid partial response.
inventory=$(gh api "repos/$repository/actions/runners" --paginate | jq -s .)
runner_id() {
  jq -er --arg name "$1" '[.[].runners[] | select(.name == $name) | .id] | if length == 1 then .[0] else error("runner missing or duplicate") end' <<< "$inventory"
}
heavy_id=$(runner_id swan-heavy)
if [[ "$action" == resume ]]; then
  # Legacy resume releases its lease. Require a successful drain first.
  ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes \
    swan 'sudo -n c-models-swan-ci drain'
fi
# Establish host-side denial first. Exit 75 means the marker was set but a
# running job must finish; label removal must still happen in that case.
status=0
ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes \
  swan "sudo -n c-models-swan-ci $action" || status=$?
if [[ "$action" == drain ]]; then
  [[ $status == 0 || $status == 75 ]] || exit "$status"
  # Existing heavy only: staged roles deliberately never receive on. Extend
  # this list alongside the tested fleet controller before activating them.
  labels=$(gh api "repos/$repository/actions/runners/$heavy_id/labels")
  if jq -e '.labels | any(.name == "on")' <<< "$labels" >/dev/null; then
    gh api --method DELETE "repos/$repository/actions/runners/$heavy_id/labels/on" >/dev/null
  fi
  [[ $status == 0 ]] || { echo 'Draining: active job remains; do not start independent work.' >&2; exit 75; }
  echo 'Heavy drained; control remains eligible. Staged workers remain disabled.'
else
  [[ $status == 0 ]] || exit "$status"
  if ! gh api --method POST "repos/$repository/actions/runners/$heavy_id/labels" -f 'labels[]=on' >/dev/null; then
    ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes \
      swan 'sudo -n c-models-swan-ci drain' || true
    echo 'Failed to restore on; inspect host drain before retry.' >&2
    exit 70
  fi
  echo 'Heavy on restored after host readiness. Control unchanged.'
fi
