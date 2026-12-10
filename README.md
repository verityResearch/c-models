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

```bash
python3 -m pytest english_meaning_pipeline/tests
python3 -m pytest schemas
```

The first needs PyTorch for `test_student_real.py`.

## Licence

MIT. See `LICENSE`, and `NOTICE` for third-party material under its own licences.

Built with the help of coding agents.
