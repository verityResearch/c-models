#!/bin/bash
# Root-only staging. Supply one newly issued registration token on stdin.
# No Docker membership, trusted labels, credentials copied from peers, or start.
set +x
set -euo pipefail
umask 027
[[ $# == 1 && $1 == maple-family ]] || {
  echo 'usage: stage_maple_runner.sh maple-family' >&2; exit 64;
}
[[ $(id -u) == 0 ]] || { echo 'requires root' >&2; exit 77; }
[[ $(hostname -s) == maple ]] || { echo 'requires authenticated Maple host' >&2; exit 77; }

name=maple-family
account=github-runner-maple-family
destination=/opt/actions-runner-maple-family
work=/var/lib/c-models-ci/maple-family-work
account_home=/home/user-runner-maple-family
cache=/var/cache/c-models-ci
archive=$cache/actions-runner-linux-x64-2.337.0.tar.gz
unit=/etc/systemd/system/c-models-maple-staged.service
python_bin=/opt/cmodels-python-3.12/bin
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
unit_source=$source_dir/systemd/c-models-maple-staged.service

for target in "$destination" "$work" "$account_home" "$unit"; do
  [[ ! -e "$target" && ! -L "$target" ]] || {
    echo "refusing existing staging target: $target; inspect before retry" >&2; exit 73;
  }
done
for database in passwd group; do
  if getent "$database" "$account" >/dev/null; then
    echo "account or group already exists: $account; inspect before retry" >&2; exit 73
  else
    lookup_status=$?
    [[ $lookup_status == 2 ]] || { echo 'account lookup failed' >&2; exit 74; }
  fi
done
for parent in /opt/ /var/lib/ /var/cache/ /home/; do
  [[ ! -L "${parent%/}" && $(findmnt --noheadings --output TARGET --target "$parent") == / ]] || {
    echo "staging requires existing root filesystem: $parent" >&2; exit 73;
  }
done
for parent in /var/lib/c-models-ci "$cache"; do
  [[ ! -L "$parent" && ( ! -e "$parent" || -d "$parent" ) ]] || {
    echo "refusing unsafe parent: $parent" >&2; exit 73;
  }
  if [[ -d "$parent" && $(findmnt --noheadings --output TARGET --target "$parent") != / ]]; then
    echo "staging parent is not on the root filesystem: $parent" >&2; exit 73
  fi
done
[[ ! -L "$archive" && ( ! -e "$archive" || -f "$archive" ) ]] || {
  echo 'refusing non-regular or symlinked runner archive' >&2; exit 73;
}
[[ -x "$python_bin/python3.12" && -x "$python_bin/python3" &&
   $(readlink -f "$python_bin/python3") == $(readlink -f "$python_bin/python3.12") ]] || {
  echo "missing or wrong isolated python3 alias: provision $python_bin/python3 -> python3.12; leave system Python unchanged" >&2
  exit 69
}
"$python_bin/python3" -I -c 'import sys; assert sys.version_info[:2] == (3, 12)' || {
  echo 'isolated Python 3.12 preflight failed' >&2; exit 69;
}
runner_path=$(sed -n 's/^Environment=PATH=//p' "$unit_source")
[[ "$runner_path" == "$python_bin:"* && "$runner_path" != *$'\n'* ]] || {
  echo 'staged service must bind one isolated Python-first PATH' >&2; exit 65;
}
IFS= read -r registration_token || registration_token=
trap 'unset registration_token' EXIT
[[ -n "$registration_token" && "$registration_token" != *[[:space:]]* ]] || {
  echo 'missing or malformed registration token on stdin' >&2; exit 65;
}

if [[ ! -d "$cache" ]]; then install -d -m 0755 "$cache"; fi
if [[ ! -f "$archive" ]]; then
  curl --fail --location --proto '=https' --tlsv1.2 --retry 2 --output "$archive" \
    https://github.com/actions/runner/releases/download/v2.337.0/actions-runner-linux-x64-2.337.0.tar.gz
fi
printf '%s  %s\n' \
  70920811a4f8ad4328818682bca5c6469c1c942fab52448868071d0063816613 "$archive" \
  | sha256sum --check --status
useradd --user-group --create-home --shell /usr/sbin/nologin "$account"
install -d -m 0750 -o "$account" -g "$account" "$destination" "$work"
tar --extract --gzip --file "$archive" --directory "$destination" --no-same-owner
# tar restores the archive's root mode (0755); restore the private boundary.
chmod 0750 "$destination"
chown -R "$account:$account" "$destination"
install -m 0644 "$unit_source" "$unit"
systemctl daemon-reload
cd "$destination"
sudo -u "$account" env PATH="$runner_path" ./config.sh --unattended \
  --url https://github.com/TonyRHouston/c-models \
  --token "$registration_token" --name "$name" \
  --labels 'c-models-staged,maple,maple-family' --work "$work"
unset registration_token
cmp -- <(printf '%s\n' "$runner_path") "$destination/.path"
chmod 0640 "$destination/.path"
echo 'maple-family registered STAGED: startup denied; no Docker group, trusted-push, c-models-ci, or on labels'
