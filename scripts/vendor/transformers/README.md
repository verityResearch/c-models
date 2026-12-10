# Learning-Rate Reference

Pure warmup/linear/cosine factors extracted unchanged from the owner's local
pkgs/transformers/optimization.py, SHA256
985f8bef608fa57dd2c01e93869424ad193ffe82f03390f22cfd3d3ca99dad27.
Upstream project: Hugging Face Transformers; Apache-2.0. Exact upstream
commit/version was not authenticated from this unpacked directory.
Copyright is preserved in lr_reference.py; full license accompanies it.
Changes: retained three pure functions and added math import; no Torch,
Transformers import, optimizer, scheduler state or training integration.

Use as an independent diagnostic reference when checking planned LR curves.
Not a validated replacement for the trainer's applied-update schedule or
checkpoint contracts. Upstream cosine can rise again beyond training duration;
callers must restrict their comparison to the intended schedule interval.

Other inventory: pycparser is a parser implementation with bundled PLY;
tokenizers contains Python wrappers plus a platform binary; transformers is
a large interdependent library. Keep normal package dependencies, not local
copies. Roslyn DLLs target C#/.NET, not the strict-C oracle; no active pipeline
references were found. No DLLs or compiled Python extensions are vendored.
