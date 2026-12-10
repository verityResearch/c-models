# Derived image for the per-line Working: oracle (D-20261002-70): the PINNED strict-C verifier image plus gdb. The pinned
# analyzer image and its digest are untouched. Build on Maple (network for the apt step only): docker build --network host.
FROM cmodels-strict-c-verifier@sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends gdb python3 >/dev/null && rm -rf /var/lib/apt/lists/*
