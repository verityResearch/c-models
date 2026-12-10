#!/bin/sh
set -eu

service=actions.runner.TonyRHouston-c-models.swan-heavy.service
marker=/var/lib/c-models-ci/drain
admission=/usr/local/libexec/c-models/swan_runner_admission.py
worker_census=/usr/local/libexec/c-models/swan_runner_workers.py

if [ "$(id -u)" -ne 0 ]; then
  echo "run this command through sudo" >&2
  exit 77
fi

worker_pids() {
  # Includes nested Runner.Worker processes in all known compute units. A
  # missing helper or unavailable census is fatal; never infer idle from it.
  /usr/bin/python3 "$worker_census"
}

case "${1:-status}" in
  drain)
    install -d -o root -g root -m 0755 "$(dirname "$marker")"
    touch "$marker"
    chmod 0644 "$marker"
    active_workers=$(worker_pids)
    if [ -n "$active_workers" ]; then
      echo "Swan heavy CI is draining; active Runner.Worker PID(s): $active_workers" >&2
      exit 75
    fi
    /usr/bin/python3 "$admission" stop
    systemctl stop "$service"
    echo "Swan heavy CI drained"
    ;;
  resume)
    active_workers=$(worker_pids)
    if [ -n "$active_workers" ]; then
      echo "Refusing resume while Runner.Worker PID(s) remain: $active_workers" >&2
      exit 75
    fi
    /usr/bin/python3 "$admission" stop
    /usr/bin/python3 "$admission" check --ignore-drain
    rm -f "$marker"
    if ! systemctl start "$service"; then
      touch "$marker"
      chmod 0644 "$marker"
      echo "Swan heavy CI failed to start and remains drained" >&2
      exit 1
    fi
    systemctl is-active --quiet "$service"
    echo "Swan heavy CI resumed"
    ;;
  status)
    active_workers=$(worker_pids)
    printf 'drain_marker=%s\n' "$(test -e "$marker" && echo present || echo absent)"
    printf 'service=%s\n' "$(systemctl is-active "$service" 2>/dev/null || true)"
    printf 'runner_workers=%s\n' "$(printf '%s' "$active_workers" | paste -sd, -)"
    /usr/bin/python3 "$admission" check --ignore-drain
    ;;
  *)
    echo "usage: $0 {drain|resume|status}" >&2
    exit 64
    ;;
esac
