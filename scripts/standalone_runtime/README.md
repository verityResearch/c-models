# Standalone CPU Dependency Candidate

## Committed Source Candidate

export_source.py and source-files.tsv export reviewed runtime and maintenance
blobs from an exact full local Git commit. The inventory is read from that same
commit; dirty files are not included. Use --repo, --revision and a new --output
tar path. No fetch or publication occurs. The generated SOURCE_MANIFEST.json
binds every file while leaving release_model=null and release_ready=false.
See [local source instructions](PROJECT_README.md). Binary payloads, final
notices, model selection and native acceptance remain separate deliverables.

The retained verifier image is now pinned in verifier-linux-amd64.json.
The assembler optionally accepts --verifier-archive, hash-checks it and retains
it as an opaque offline payload. It does not use Docker or grant native
acceptance. See the source instructions for retaining it during a rebuild.

The [embedded Python pin](python-linux-x86_64.json) now supplies a tested
user-owned CPython candidate for these wheels. The older venv recipe below
remains useful for dependency-only checks, not the final distribution layout.

Provisional Linux x86_64 / CPython3.12 dependency payload under D-20260915-07.
This is not the release package or a model checkpoint. It includes runtime and
maintenance dependencies (pytest and pip) so the line can retain local tests.

The lock and TSV inventory describe29 wheels totaling237005491 bytes. Direct
inputs were torch2.14.0+cpu, tokenizers0.23.2, numpy2.5.3, pytest9.1.1 and
pip26.2.1. Torch came from the official PyTorch CPU index; other wheels were
resolved from PyPI. The lock pins every resolved version and SHA-256, not just
direct dependencies. Binaries are ignored runtime artifacts, never Git inputs.

Maple retains the checked wheelhouse at
/home/user/c-models/.logs/standalone-runtime-deps-20260915-9dBikw.
It was rehashed after relocation, preserving exact inventory bytes and digests.
Copy or transport only a checked payload; do not copy the development venv.

## Offline Installation

With the wheelhouse available locally, a compatible CPython3.12 interpreter,
and an empty new venv, install from this directory's lock:

```bash
python3.12 -m venv /path/to/new-venv
/path/to/new-venv/bin/python -m pip --isolated --disable-pip-version-check install \
  --no-index --no-cache-dir --only-binary=:all: --require-hashes \
  --find-links=/path/to/wheelhouse \
  -r scripts/standalone_runtime/requirements-linux-x86_64-cpu.lock
/path/to/new-venv/bin/python -m pip --isolated check
```

Use the [pip hash-checking contract](https://pip.pypa.io/en/stable/topics/secure-installs/):
do not disable hashes, silently resolve newer packages or allow source builds.
Missing wheels or mismatched hashes require repair of the reviewed payload,
not a network fallback. Reacquisition may use the official
[PyTorch CPU index](https://download.pytorch.org/whl/cpu) for the pinned CPU
torch wheel and [PyPI](https://pypi.org/simple) for other wheels; verify all
downloaded bytes against the committed lock before use.

## Actual Evidence And Gaps

A new Maple venv installed all29 wheels with --no-index, --require-hashes and
network/process launches denied by a diagnostic audit hook. Pip's optional
lsb_release/uname probes remained blocked; installation required neither.
pip check passes. PyTorch reports2.14.0+cpu and cuda=None; no CUDA/NVIDIA/Triton
distributions are installed. Lock/source/server122 tests pass in28.23s using
this CPU venv, including copied-source tiny generation and missing-sandbox
refusal. No release weights or successful native C verification were exercised.

The host interpreter remains /opt/cmodels-python-3.12, CPython3.12.14; its
ensurepip bootstrap supplied pip25.0.1 before the locked pip26.2.1 install.
Python distribution, host/native-library closure, supported CPU/glibc baseline,
third-party notice inventory, real model evaluation and the strict-C sandbox
image are not delivered or accepted by this wheel-only candidate. Wheel tags
are compatible with the declared CPython3.12 Linux x86_64 profile, not proof
of execution on older Linux hosts. Audit hooks are not an OS security sandbox.
Keep wheels' embedded notices; complete the notices inventory before delivery.

## Embedded Materials Inventory

Run the read-only inspector with the pinned environment's Python:

```bash
python scripts/standalone_runtime/wheel_materials.py \
  --inventory scripts/standalone_runtime/wheelhouse-inventory.tsv \
  --wheelhouse /path/to/wheelhouse > /path/to/materials.json
```

It rechecks every wheel's size/hash and reports top-level METADATA, declared
license files, recognizable notice candidates (including LICENCE and AUTHORS),
and embedded top-level SBOM files. Selected members carry paths, sizes and
hashes. Nothing is extracted, imported, installed, fetched or changed. Keep
the original wheels: the JSON inventory is not a substitute for their notices.

Metadata2.4+ declarations use the exact .dist-info/licenses/ path specified by
[PEP639](https://peps.python.org/pep-0639/#license-files-in-project-formats).
Older metadata permits the two observed layouts for diagnostic discovery only.
Nested vendored .dist-info/METADATA is not mistaken for the owning distribution.
The scanner rejects changed/unlisted/missing wheels, unsafe/duplicate archive
paths, link members and oversized material reads. These checks do not constitute
an adversarial archive sandbox or a complete wheel-format validator.

A zero exit means inspection completed, not that delivery is approved. Review
review_findings; license_clearance is always false and manual_review_required
is always true. Expressions are recorded, not interpreted or rewritten. The
[current inventory](../../docs/roadmap/tracks/standalone_private_line_20260915/materials_inventory.md)
records229 selected members and a tokenizers notice gap. Python/native payload,
notice sufficiency and distribution review remain open.

## Tokenizer Notice Supplement

The retained tokenizers wheel is unchanged. A separate candidate supplement
contains250 notice files (1255666 bytes) collected from exact source artifacts.
tokenizers-notice-sources.tsv binds129 input files, their URLs, sizes and hashes;
tokenizers-notice-files.tsv binds each selected member and retained output path.
Paths are relative to the Maple evidence root:
/home/user/c-models/.logs/tokenizers-materials-20260915.JZ03PT.
This is a candidate layout, not the final package layout or an installed runtime.

The source archive supplies the tokenizer license. All126 registry components
in its wheel SBOM match source-lock SHA-256 values; their exact crate archives
were downloaded without building or importing them. defmt-parser has no notice
file in its crate; two supplemental upstream notices are pinned to its recorded
Git revision. Original extracted manifest bytes match that revision's manifest.

To reacquire inputs, use the source inventory URLs and check every size/SHA-256
before reading archive contents. Preserve notice bytes, source/member identity,
and the separate upstream supplement. Read only named regular members, never
execute builds or broadly extract an archive. The file inventory is a checksum
receipt, not a replacement for the actual notice payload. Do not copy research
source archives into the final runtime by default.

The [collection report](../../docs/reports/diff_summaries/2026-09-15-tokenizer-notice-supplement.md)
records evidence and limits. No PyPI provenance response was available for the
wheel or source archive. Release/tag/lock agreement is not cryptographic build
provenance. The all-targets SBOM is not a proven list of linked runtime code.
Neither file presence nor this supplement establishes legal sufficiency or
license compatibility; review remains required for all delivered components.

## Embedded Python Candidate

D-20260915-09 pins Astral's python-build-standalone CPython3.12.14, release20260901,
baseline x86_64 GNU/Linux install_only_stripped archive (34143368 bytes).
Release API and SHA256SUMS agree with downloaded bytes. The full build archive
is retained separately for PYTHON.json and native notices; it is not a required
runtime payload. Keep its notices and the pinned zlib-ng supplement with delivery.

After verifying the pin's size/hash, extract the runtime to a fresh user-owned
directory using safe tar extraction. Do not extract over /opt, a development
venv, a protected prefix or an existing candidate. Keep symlinks inside the
candidate. Install into this embedded Python, not a relocatable-copy claim for
a venv. With runtime and wheelhouse paths already validated:

```bash
"$runtime/python/bin/python3.12" -I -B -m pip --isolated --disable-pip-version-check install \
  --no-index --no-cache-dir --no-compile --only-binary=:all: --require-hashes \
  --force-reinstall --find-links="$wheelhouse" \
  -r scripts/standalone_runtime/requirements-linux-x86_64-cpu.lock
"$runtime/python/bin/python3.12" -I -B -m pip --isolated check
```

Use the prefix-relative interpreter and module entrypoints after relocation.
Installed console-script shebangs can retain their installation path; do not
rely on pip/pytest scripts or shell activation. This recipe is not a complete
package assembler, OS sandbox, final launcher or native acceptance test.

A fresh install with network/process launches denied passed, then the entire
candidate moved to a path containing a space. All153 existing package/source/
server tests pass with that Python; pip check and exact29-version equality pass.
The new pin plus inventory33 tests also pass. Tiny fixtures only, no release
weights or native C execution. The [runtime report](../../docs/reports/diff_summaries/2026-09-15-embedded-python-candidate.md)
records denied optional pip probes, actual host-library dependencies and limits.

Maple archives/materials: .logs/python-runtime-20260915.c0zjES.
Successful temporary runtime: /tmp/c-models-python-runtime.uQqeKo/relocated runtime.
These are development evidence, not protected installations. Do not blindly
rerun retained one-shot scripts or overwrite preserved failed attempts.
Host glibc/libstdc++/libgcc/libz dependencies, target baseline, notice sufficiency,
real model provenance/evaluation and sandbox-image acceptance remain open.
