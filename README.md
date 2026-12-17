# c-models

Data and training pipelines for small code and reasoning models, built around verification:
generated samples are checked by programs before they are admitted.

| Directory | Contents |
|---|---|
| `strict_c_pipeline/` | Strict-C samples: C11 compilation, `gcc -fanalyzer`, ASan/UBSan and further analysis |
| `english_meaning_pipeline/` | English reasoning samples, oracle checks and judging |
| `gem_pipeline/` | Tokenizer, training, evaluation and GGUF export |
| `schemas/` | Shared data contracts |
| `scripts/` | Generators, verifiers, dataset tooling, CI and fleet utilities |

## What is not here

No datasets, model weights or tokenizers. Test fixtures captured from model-generated data, and the
tests that depended on them, are left out. This is a source snapshot of a private working repository:
history, internal documents and agent configuration are not included.

Host names, user names, addresses and paths have been replaced with placeholders, so deployment
scripts and service units will not run unedited. Some code refers to documents or data that are
not part of the snapshot, and some tests fail for that reason.

## Requirements

Python 3.12 and GCC. Each pipeline has a `requirements.txt`; training also needs PyTorch.

## Tests

These two suites pass from a clean checkout with only `pytest` installed (checked 2026-12-16):

```bash
python3 -m pytest schemas                                    # 32 passed
python3 -m pytest english_meaning_pipeline/tests \
    --ignore=english_meaning_pipeline/tests/test_student_real.py   # 960 passed, 4 skipped
```

`test_student_real.py` needs PyTorch.

The other suites (`strict_c_pipeline/tests`, `scripts/tests`, `gem_pipeline/tests`) are included as
source but are **not expected to pass here**:

- `gem_pipeline/tests` needs PyTorch, `tokenizers` and NumPy; almost every file imports them.
- Many `scripts/tests` files read reports, ledgers or datasets from the private working repository,
  or import its `audits` package. Those files are not part of this snapshot, so the tests fail with
  missing-file or missing-module errors.
- Analyzer tests in `strict_c_pipeline/tests` and `scripts/tests` run `gcc -fanalyzer` and sanitizer
  builds and can take minutes per file.

In a partial run of `scripts/tests` and `gem_pipeline/tests` (272 files, one process each), 96 files
passed, 42 had failures, 107 could not be imported and 24 hit a 4-minute limit. The failures sampled
were all of the kinds listed above. They have not been repaired.

## Licence

MIT. See `LICENSE`, and `NOTICE` for third-party material under its own licences.

Built with the help of coding agents.
