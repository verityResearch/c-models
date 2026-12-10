#!/bin/bash
# Root-only provisioning; read one short-lived registration token from stdin.
set -euo pipefail
case "${1:-}" in
  oracle-a|oracle-b|oracle-c|contracts) role=$1 ;;
  *) echo 'usage: stage_swan_runner.sh {oracle-a|oracle-b|oracle-c|contracts}' >&2; exit 64 ;;
esac
[[ $(id -u) == 0 ]] || { echo 'requires root' >&2; exit 77; }
name=swan-$role
account=github-runner-$name
destination=/opt/actions-runner-$name
work=/drive/c-models-ci/$name-work
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
[[ ! -e "$destination" ]] || { echo "refusing existing installation: $destination" >&2; exit 73; }
getent passwd "$account" >/dev/null && { echo 'account already exists; inspect before retry' >&2; exit 73; }
mountpoint -q /drive
archive=/var/cache/c-models-ci/actions-runner-linux-x64-2.337.0.tar.gz
install -d -m 0755 /var/cache/c-models-ci
if [[ ! -f "$archive" ]]; then
  curl --fail --location --retry 2 --output "$archive" \
    https://github.com/actions/runner/releases/download/v2.337.0/actions-runner-linux-x64-2.337.0.tar.gz
fi
echo "70920811a4f8ad4328818682bca5c6469c1c942fab52448868071d0063816613  $archive" | sha256sum --check --status
useradd --create-home --shell /usr/sbin/nologin "$account"
install -d -m 0750 -o "$account" -g "$account" "$destination" "$work"
setfacl -m "u:$account:rx" /drive /drive/c-models-ci
tar --extract --gzip --file "$archive" --directory "$destination" --no-same-owner
chown -R "$account:$account" "$destination"
IFS= read -r registration_token
[[ -n "$registration_token" ]] || { echo 'missing registration token' >&2; exit 65; }
cd "$destination"
sudo -u "$account" ./config.sh --unattended \
  --url https://github.com/TonyRHouston/c-models \
  --token "$registration_token" --name "$name" \
  --labels "c-models-staged,swan,$name" --work "$work"
unset registration_token
install -m 0640 -o "$account" -g "$account" \
  "$source_dir/config/swan-runner-path" "$destination/.path"
install -m 0644 "$source_dir/systemd/c-models-swan-staged@.service" \
  /etc/systemd/system/c-models-swan-staged@.service
systemctl daemon-reload
echo "$name registered STAGED: service disabled; no trusted-push, c-models-ci, or on labels"
