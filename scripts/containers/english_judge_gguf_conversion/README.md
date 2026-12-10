# English-Judge GGUF Conversion Image

This directory defines the non-serving, CPU-only conversion runtime required by
D-20260829-03. A build context must be assembled privately with these exact
entries:

```text
Dockerfile
conversion_worker.py
requirements-cpu.lock  # fully resolved --require-hashes lock
wheelhouse/             # every wheel named by the lock; CPU-only
llama.cpp/              # minimal, symlink-free closure from the pinned commit
```

`requirements-cpu.lock` is the fully resolved 28-package CPython 3.12 Linux
x86-64 closure for llama.cpp commit `e9fa0781`; every row is pinned to the exact
wheel SHA-256. The repository-owned `wheelhouse-inventory.tsv` records each
external wheel's filename, byte
length, and digest (243,844,105 bytes total). The wheel binaries are build
inputs and must not be committed to Git. The canonical inventory file digest is
`13bd5dc862d14be2666bdc59c363852cf73f9da785cf355f3e866a0046aedeb8`.

The conversion closure is exactly 168 files and 1,916,886 bytes from llama.cpp
commit `e9fa0781f1c25fc4fe8c86be1edc6970661ad6f0`, tree
`4163df59fb46557a444ba9b44d37e70cc421e9d2`. The checked-in dependency
metadata was reproduced against
`python:3.12.8-slim-bookworm` image ID
`sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0`.
This is source provenance, not independent review or runtime authority. The
governed builder holds the root-owned `/usr/bin/git` under a closed environment,
disables replacement refs plus repository fsmonitor and hooks,
accepts only `/usr/bin/docker` and `/run/docker.sock`, holds the root-owned
`/usr/bin/runc`, and requires its reported commit to match Docker's daemon
`RuncCommit` before and after the build. It forces the built-in
legacy builder, removes intermediate containers even after a failed build, and
performs the network-disabled, pull-free, no-cache build:

```bash
python3 scripts/build_english_judge_gguf_conversion_image.py \
  --expected-implementation-commit <clean-implementation-sha40> \
  --llama-repo <clean-llama-repository> \
  --expected-llama-commit e9fa0781f1c25fc4fe8c86be1edc6970661ad6f0 \
  --expected-llama-tree 4163df59fb46557a444ba9b44d37e70cc421e9d2 \
  --expected-llama-closure-file-count 168 \
  --expected-llama-closure-byte-length 1916886 \
  --wheelhouse <external-wheel-directory> \
  --base-image-id sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0 \
  --runc-executable /usr/bin/runc \
  --scratch-root <private-existing-directory> \
  --output <new-build-evidence.json> \
  --runtime-manifest-output <new-runtime-manifest.json>
```

The base argument accepts only a bare, pre-inspected local `sha256:` image ID.
The result must be a previously absent, untagged image. If validation or sealed
evidence publication fails, the builder rechecks the Docker server, full image
inspection digest, tags, and container references before removing only that
exact image ID without force.
If a timed-out Docker request has no trustworthy terminal result, the builder
fails explicitly instead of treating one instantaneous absence check as proof.
An unresolved extraction error reports its reserved container name and expected
owner label. Before retrying, wait for Docker to settle, inspect that exact name,
and remove it only when both bindings match. An unresolved image-build error
means no trustworthy image ID was available and carries the exact pre-run image
inventory plus its digest; manually account for any new untagged image against
that inventory before retrying. Do not guess an ID or bulk-remove Docker state.
The build fails unless Python is exactly 3.12.8, pip
verifies every wheel hash, PyTorch is CPU-only, GPU packages/libraries are
absent, and all embedded inventories can be sealed. Record the resulting local
image ID and the exact SHA-256 of `/opt/cmodels/runtime-manifest.json`; never
select the image by tag for a replay.

The schema-v2 runner mounts a sealed staged tree read-only at `/input`, an empty
private directory at `/output`, and invokes the worker. Run it through its
repository-owned entry point, supplying the image ID and companion manifest
produced above:

```bash
python3 scripts/replay_english_judge_gguf_conversion_v2.py \
  --packet-dir <training-packet> \
  --expected-manifest-sha256 <training-manifest-sha256> \
  --base-snapshot-dir <sealed-base-snapshot> \
  --role <semantic-or-thought-role> \
  --base-repository <repository-id> --base-revision <revision-sha40> \
  --runtime-image-id sha256:<built-image-id> \
  --image-build-report <new-build-evidence.json> \
  --expected-image-build-report-sha256 <build-report-file-sha256> \
  --runtime-manifest <new-runtime-manifest.json> \
  --expected-runtime-manifest-file-sha256 <manifest-file-sha256> \
  --expected-implementation-commit <clean-implementation-sha40> \
  --expected-base-gguf <expected-base.gguf> \
  --expected-adapter-gguf <expected-adapter.gguf> \
  --runtime-lora-scale <canonical-scale> \
  --scratch-root <private-existing-directory> \
  --output <new-replay-evidence.json>
```

The supplied base snapshot directory basename must equal the authenticated
lowercase SHA-40 `base_revision`. Its files are staged under
`/input/base/<base_revision>/`; the fixed adapter path remains
`/input/adapter`, with the manifest-authenticated `README.md`,
`adapter_config.json`, and `adapter_model.safetensors` as its exact files. The
model card is load-bearing because pinned llama.cpp reads its metadata during
adapter conversion. Preserving the single base revision leaf is load-bearing
because the reviewed llama.cpp converter derives GGUF name/fine-tune metadata
from the source directory basename. Success creates only
`base-q8_0.gguf`, `adapter-bf16.gguf`, four per-stream logs, and
`worker-evidence.json`. Each log has an independent byte cap; the first byte
beyond it terminates the converter and fails the run. All seven successful
files are direct, singly linked, mode `0444` files. Evidence is aggregate,
self-digested, and grants no review or downstream authority.

The worker receives the invoking operator's positive non-root UID and GID from
the governed runner and independently verifies both. The runner also fixes
hostname `cmodels-judge-convert`, uses a private
cgroup namespace, disables network and IPC namespaces, drops every capability,
sets `no-new-privileges`, limits PIDs to 64, and mounts the root filesystem
read-only. The image, runner, worker preflight, and converter children also
pin OpenMP and supported BLAS/MKL/NumExpr/vecLib/Rayon pools to one thread and
disable tokenizer parallelism. The worker independently verifies those
observations before reading either model tree.
