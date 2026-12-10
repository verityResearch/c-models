#!/usr/bin/env bash
# Create N extra GnuPG homes with a copy of the owner's cmSamples signing key so that the catalog can sign in parallel
# (one gpg-agent signs only about 3 samples per second). Usage: make_sign_homes.sh N [KEY]. The owner unlocks each home once
# (the printed command asks for the passphrase); delete the homes afterwards: rm -rf ~/gnupg-sign-*.
set -eu
N=${1:?count}; KEY=${2:-233C77F934B6CAE2E4498914D8EEF458459EF192}
GRIP=$(gpg --with-keygrip --list-secret-keys "$KEY" | awk '/Keygrip/{print $3}' | head -1)
HOMES=""
for k in $(seq 1 "$N"); do
  H="$HOME/gnupg-sign-$k"; mkdir -p "$H"; chmod 700 "$H"; mkdir -p "$H/private-keys-v1.d"; chmod 700 "$H/private-keys-v1.d"
  cp "$HOME/.gnupg/private-keys-v1.d/$GRIP.key" "$H/private-keys-v1.d/"
  gpg --export "$KEY" | gpg --homedir "$H" --batch --quiet --import 2>/dev/null
  echo "$KEY:6:" | gpg --homedir "$H" --batch --quiet --import-ownertrust 2>/dev/null || true
  HOMES="$HOMES${HOMES:+:}$H"
done
echo "homes: $HOMES"
echo "unlock each once (passphrase prompt), e.g.:"
echo "  for h in \$(echo $HOMES | tr : ' '); do echo unlock | gpg --homedir \$h --local-user $KEY --clearsign >/dev/null; done"
