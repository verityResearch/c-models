# c-models Local Source Candidate

Private runtime and maintenance source, not a release bundle. No model,
tokenizer, corpus, credentials, binary dependencies or Docker image is included.
SOURCE_MANIFEST.json records the exact source commit, tree and file hashes.
release_model remains null and release_ready remains false.

The layout keeps the existing sanctioned local server and its model loader.
Run commands from this directory, not from gem_pipeline or strict_c_pipeline.
No sibling or parent checkout is required for the included maintenance tests.

## Dependencies

First candidate: Linux x86_64 with CPython 3.12. Runtime and maintenance wheel
versions/hashes are pinned in
scripts/standalone_runtime/requirements-linux-x86_64-cpu.lock. Supply the exact
wheelhouse locally; missing wheels must fail instead of falling back to a
network resolver. With a compatible user-owned Python environment:

```bash
python -m pip --isolated --disable-pip-version-check install \
  --no-index --no-cache-dir --only-binary=:all: --require-hashes \
  --find-links /path/to/wheelhouse \
  -r scripts/standalone_runtime/requirements-linux-x86_64-cpu.lock
python -m pip --isolated check
```

python-linux-x86_64.json in the same directory records the provisional embedded
interpreter artifact. It is a pin, not delivered binary bytes. Use its interpreter
with -m entrypoints after relocation; console-script shebangs can retain old paths.
Host kernel, glibc/native libraries, hardware and container engine remain explicit
prerequisites requiring target-platform acceptance.

The first candidate's static ELF scan references GLIBC_2.28, GLIBCXX_3.4.22,
CXXABI_1.3.11 and GCC_4.3.0. It uses /lib64/ld-linux-x86-64.so.2 and still
loads host glibc, libstdc++, libgcc and zlib. These symbol requirements are not
proof that every machine meeting them works. CPU/RAM/kernel minima, dynamic
library paths and native sandbox behavior need isolated target acceptance.
Python's own GLIBC_2.17 requirement is not sufficient for the whole payload.

## Maintenance Tests

Use the Python environment above. Git is additionally required for the source
export tests; tests create disposable local repositories and never push.

```bash
cd scripts
PYTHONPATH=.:.. C_MODELS_DEVICE=cpu PYTHONDONTWRITEBYTECODE=1 \
  python -B -m pytest -q -W error -p no:cacheprovider tests
```

These tests use fake servers, disposable loopback listeners and tiny generated
CPU fixtures. They test missing-sandbox refusal, not successful native C
verification. Do not substitute fixture weights for a release model.

## Local Runtime

An assembled runtime candidate places this source tree in app/, the installed
interpreter in python/, original installation inputs in payload/, and checked
supplemental materials in notices/. RUNTIME_MANIFEST.json records file hashes,
modes and links. An INCOMPLETE marker means assembly failed: preserve the log
and build a new destination rather than using or resuming that tree.

Use the assembled python/bin/python3.12 with module entrypoints, not relocated
pip/pytest console scripts. Run the maintenance command above from app/scripts
with that interpreter. There is still no selected release model in a candidate.

Only after independently selecting and validating exact model/tokenizer/metadata
and required verifier assets, the existing local command is:

```bash
python scripts/serve_strict_c_model.py --cpu \
  --checkpoint /path/to/model.pt --tokenizer /path/to/tokenizer.json
```

The adjacent model.train_state.pt must carry the required exact checkpoint and
tokenizer bindings and complete architecture. Ctrl-C stops the foreground
server. Its printed loopback address provides the local UI and /health endpoint.
A health response is not a successful oracle or a model capability result.

HTTP sockets have a30-second inactivity timeout. Stalled request bodies receive
JSON408 and close; incomplete request lines/headers close without a body reply.
This is not an inference deadline or total request-time/concurrency limit.

Generated C may run only in the approved Docker sandbox. Missing Docker refuses
verification; do not add a host compile/run fallback. The included Dockerfile is
maintenance source, not an immutable offline image or native acceptance receipt.
Do not build or run it as a substitute for the required pinned-image acceptance.

## Source Rebuild

The assembler requires Linux and Python3.12 on the build host, the exact source
tar/hash, the pinned Python archive, wheels and previously checked notice inputs:

```bash
python scripts/standalone_runtime/assemble_runtime.py \
  --source /path/to/source.tar --source-sha256 SOURCE_ARCHIVE_SHA256 \
  --python-archive /path/to/pinned-python.tar.gz \
  --wheelhouse /path/to/locked-wheels \
  --python-notices /path/to/python-materials-root \
  --tokenizer-notices /path/to/tokenizer-materials-root \
  --output /path/to/new-runtime
```

Python materials paths are pinned in python-notice-files.tsv, including the
original build-metadata tree and separate zlib-ng supplement. Tokenizer notice
paths are pinned in tokenizers-notice-files.tsv. Supply the tokenizer materials
root containing both notices/ and defmt-parser-upstream/, not notices/ alone.
Nothing is fetched. The copied
source, archives, wheelhouse and all notice inputs must pass their hashes before
the new embedded interpreter is executed. Offline pip installation denies
network and subprocess operations through a diagnostic audit hook, followed by
pip check and exact installed-version comparison. These are not OS isolation,
distribution clearance or native oracle acceptance.

An existing assembled candidate can rebuild its original source
snapshot using only its embedded interpreter and retained inputs:

```bash
runtime=/absolute/path/to/runtime
"$runtime/python/bin/python3.12" -I -B \
  "$runtime/app/scripts/standalone_runtime/assemble_runtime.py" \
  --source "$runtime/payload/source.tar" \
  --source-sha256 EXPECTED_SOURCE_SHA256 \
  --python-archive "$runtime/payload/python.tar.gz" \
  --wheelhouse "$runtime/payload/wheels" \
  --python-notices "$runtime/notices/python" \
  --tokenizer-notices "$runtime/notices/tokenizers" \
  --output /absolute/path/to/new-runtime
```

Use the source archive SHA-256 from the reviewed build receipt. This is not
permission to trust an arbitrary edited manifest or interpreter. The destination
must not exist. No Git checkout, developer venv or download is needed for this
retained-input rebuild, but host native-library prerequisites still apply.
New installs contain path-dependent console scripts and RECORD hashes; use
module entrypoints after moving them. Rebuilding is not byte-reproducible output
and does not select a model or establish OS isolation/native acceptance.

### Offline Verifier Image

Add --verifier-archive /path/to/cmodels-strict-c-verifier-7f3b7743.tar.zst
to retain the exact image declared by
scripts/standalone_runtime/verifier-linux-amd64.json. The assembler checks bytes
and SHA-256 before interpreter installation, then copies the archive to
payload/verifier-image.tar.zst. It never runs docker load, builds an image or
executes a container. Without this argument, verifier_image is null in the
runtime manifest and no verifier image is bundled.

When rebuilding a candidate that includes the image, pass
--verifier-archive "$runtime/payload/verifier-image.tar.zst" as well.
Otherwise the new candidate intentionally omits it. Image presence does not
change native_acceptance or license_clearance from false.

The approved OCI manifest digest is
sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db.
The different config digest3f98f6c2... is not an interchangeable image ID.
The target needs the reviewed containerd image-store behavior and explicit
Docker access. Loading and inspecting the image under the approved target
procedure, sandbox smoke and actual verifier acceptance remain separate gates.
Do not rebuild the floating Dockerfile or substitute a mutable tag for this
identity. Archive notice presence does not establish redistribution clearance.

This command repeats the original source snapshot; it does not capture later
source edits. For updated source, the upstream exporter reads one exact local Git
commit. It never fetches or publishes. For a maintained private line, first
review the allowlist and commit the complete intended source state, then:

```bash
python scripts/standalone_runtime/export_source.py \
  --repo . --revision FULL_COMMIT_ID --output /path/to/new-source.tar
```

The destination must not exist. Preserve SOURCE_MANIFEST.json with each export;
it binds files, not the full Git history or third-party build provenance. Keep
internal Git ancestry separately. A source export is not a checkpoint fork,
installation payload, model selection or release approval.

The notice TSVs and wheel inspector record candidate third-party materials.
They do not contain all notice texts or establish distribution clearance.
Keep final notices, dependency bytes, model evaluation, independent installation,
native acceptance and private delivery review open.
