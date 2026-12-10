"""Versioned active-prefix training contract shared by producers and consumers."""

# The crop is intentionally conservative: only canonical dense CPU batches are
# eligible, and active length is rounded up so tiny fluctuations do not create
# many kernels.
ACTIVE_PREFIX_TRAINING_MODE = "dense-cpu-right-pad-v1"
ACTIVE_PREFIX_TRAINING_QUANTUM = 128
