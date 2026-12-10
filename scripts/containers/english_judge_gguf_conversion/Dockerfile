# Required: an already-local linux/amd64 Python image addressed by digest, for
# example an exact Python 3.12.8 slim image. There is deliberately no default.
ARG PYTHON_BASE_IMAGE
FROM ${PYTHON_BASE_IMAGE} AS assemble

ARG PYTHON_BASE_IMAGE
RUN python3 -c \
    'import re, sys; assert re.fullmatch(r"sha256:[0-9a-f]{64}", sys.argv[1])' \
    "${PYTHON_BASE_IMAGE}"
RUN test "$(python3 -c 'import platform; print(platform.python_version())')" = "3.12.8"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONNOUSERSITE=1

WORKDIR /opt/cmodels

# The checked-in lock is fully resolved and binds the exact CPU wheel hashes.
# The build context supplies those external wheel binaries; they stay out of
# Git and must match the lock selected for independent review.
COPY requirements-cpu.lock /opt/cmodels/requirements-cpu.lock
COPY wheelhouse/ /opt/cmodels/wheelhouse/
RUN python3 -m pip install \
        --disable-pip-version-check \
        --no-cache-dir \
        --no-index \
        --require-hashes \
        --only-binary=:all: \
        --find-links=/opt/cmodels/wheelhouse \
        -r /opt/cmodels/requirements-cpu.lock \
    && rm -rf /opt/cmodels/wheelhouse

# `llama.cpp/` is a prepared, symlink-free conversion closure from the exact
# reviewed commit, not a live checkout and never a network clone at build time.
COPY llama.cpp/ /opt/cmodels/llama.cpp/
COPY conversion_worker.py /opt/cmodels/conversion_worker.py
RUN chmod 0555 /opt/cmodels/conversion_worker.py \
    && python3 /opt/cmodels/conversion_worker.py build-manifest

# Reset inherited image configuration (especially Env) while retaining the
# exact assembled filesystem. The final image therefore has only this closed,
# non-secret environment in its OCI configuration.
FROM scratch
COPY --from=assemble / /

ENV CUDA_VISIBLE_DEVICES="" \
    BLIS_NUM_THREADS=1 \
    GOTO_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1 \
    HOME=/nonexistent \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    MKL_DYNAMIC=FALSE \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    OMP_DYNAMIC=FALSE \
    OMP_NUM_THREADS=1 \
    OMP_THREAD_LIMIT=1 \
    OPENBLAS_NUM_THREADS=1 \
    PATH=/usr/local/bin:/usr/bin:/bin \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    PYTHONNOUSERSITE=1 \
    RAYON_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    TRANSFORMERS_OFFLINE=1 \
    VECLIB_MAXIMUM_THREADS=1

USER 65532:65532
WORKDIR /opt/cmodels/llama.cpp
ENTRYPOINT ["/usr/local/bin/python3", "/opt/cmodels/conversion_worker.py"]
