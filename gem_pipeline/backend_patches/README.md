# Private CPUAdam Native State Patch
> Status: current (verified 2026-09-16)

D-20260916-20 pins DeepSpeed `0.19.6+cmodels.1` for the optional 5B backend.
This is a private downstream build, not an upstream DeepSpeed release. The
full production backend and training launch remain disabled. Existing trainers
do not import or require it, and it is not part of the standalone runtime payload.

## Repair

CPUAdam caches its last native step, two FP32 betas and their two FP32 powers.
Sequential multiplication and restart-time `std::pow` can round differently.
The patch serializes those five values without changing update arithmetic.
Both sdist C++ copies are patched: root `csrc/` and packaged
`deepspeed/ops/csrc/`. Linux wheel building does not resynchronize them.

The Python optimizer requires native-state ABI 1 and complete checkpoint state.
Old checkpoints are refused, not approximately restored. The backend rejects
unpatched/other library versions before model construction. Matching a version
string is not authenticity: retain the exact lock, wheel and native evidence.
Do not prime hidden state through dummy updates or loosen equality tolerances.

This qualifies ordinary CPUAdam and rigid single-rank ZeRO-3 checkpoints only
through the cited CPU fixtures. Universal/elastic conversion, ZenFlow,
multi-rank execution, GPU offload and production checkpoint/RNG/cursor/corpus
provenance remain unqualified. The native cache is global to the optimizer's
last processed parameter; do not force it to equal every parameter's step.

## Offline Build

From the repository root, use an already provisioned Python 3.12 build
environment with pip, setuptools, Torch and its required dependencies, capable
of building wheels (the tested setuptools supplies that capability).
The builder requires the `patch` executable and Packaging for metadata parsing.
It downloads and installs nothing and refuses an existing output directory.
Its inputs and output must be exclusively owned during building.

```bash
.ci-venv/bin/python gem_pipeline/private_deepspeed.py \
  --archive .logs/deepspeed-cpu-contract-20260916/packages/deepspeed-0.19.6.tar.gz \
  --output .logs/private-deepspeed-fresh
```

`deepspeed-native-state.json` locks the original archive, patch, and seven
source pre/postimages. The builder checks embedded wheel sources, distribution
identity and the unchanged upstream LICENSE. It clears inherited DS_BUILD
options, fixes the build string, timestamp and Python hash seed, and records
build-tool versions and hashes. Two fresh builds match byte-for-byte in the
recorded Maple environment; that does not guarantee other build environments.
Failures retain their output/logs without a successful build receipt.

The `py3-none-any` wheel carries source. Its native extensions still require
an independently checked compiler/Torch/CPU environment and JIT build. A wheel
receipt does not establish dependency closure or native acceptance. Install
only in an isolated development environment, preserving prior installations.
The current Maple diagnostic uses GCC 13 explicitly through `CXX=/usr/bin/g++-13`.

## Native Qualification

After independently provisioning the isolated optional library/dependencies,
run with CPU acceleration, CUDA hidden, and a dedicated extension cache:

```bash
DS_ACCELERATOR=cpu CUDA_VISIBLE_DEVICES= CXX=/usr/bin/g++-13 \
MAX_JOBS=2 OMP_NUM_THREADS=2 TORCH_EXTENSIONS_DIR=/absolute/private/extensions \
  /absolute/isolated/python gem_pipeline/qualify_cpuadam.py \
  --output /absolute/private/fresh-result.json
```

The diagnostic constructs trusted synthetic tensors, never corpus rows or C
programs. It tests serialized resume, heterogeneous groups, skipped parameters,
beta changes, malformed-state rejection and old-extension refusal. Run its
explicit `--unpatched-control` only in a separate DeepSpeed 0.19.6 environment
and compare all 128 trajectory hashes. That control does not test exact resume.
Results are create-only and failures can leave an empty result file; process
exit and complete content must both be checked. It is not a training launcher.

See the [repair report](../../docs/reports/diff_summaries/2026-09-16-cpuadam-native-state.md)
for exact artifacts and the separate FP32/BF16 ZeRO recovery controls. Retain
the prior failing controls as well as passing evidence.

## Upstream Notices

DeepSpeed source is by the DeepSpeed Team / Microsoft Corporation. The
upstream Apache-2.0 license is retained verbatim as `LICENSE.deepspeed` and in
the built wheel. Existing source headers remain intact. Local modifications
on 2026-09-16 add native-cache state access, validation and serialization, as
shown in the patch; downstream build/qualification tools are separate. Private
delivery does not remove third-party notice or dependency-review obligations.
