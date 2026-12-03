# syntax=docker/dockerfile:1.7
# Reproducible multi-stage build for Patched NVIDIA Flare (Looped DeepSeek-V4.1-Flash-1017)
# Target hardware: 4x NVIDIA RTX PRO 6000 Blackwell Max-Q (SM120 / gb202)
#
# Guardrails:
# - Never bake private signing keys, HF tokens, or model weights into this image.
# - Keep `--prefix-cache-disk` OFF at runtime (io_uring_setup blocked by default seccomp).
# - Preserve canonical served model name `DeepSeek-V4.1-Flash` and `chat_template_kwargs.enable_thinking`.

ARG BASE_FLARE_IMAGE=ghcr.io/local-inference-lab/flare@sha256:d3ae301eb499dfbf5c143aa2447d59c388a4e3bfe1b5f6a9977efc1c205729db
ARG RUST_IMAGE=rust:1.86-bookworm
ARG PYTHON_IMAGE=python:3.11-slim-bookworm

# ----------------------------------------------------------------------------
# Stage 1: Build pure-Rust `helios-loop` runtime library & offline verifier CLI
# ----------------------------------------------------------------------------
FROM ${RUST_IMAGE} AS rust-builder
WORKDIR /src/helios-loop
COPY flare/crates/helios-loop/Cargo.toml ./Cargo.toml
COPY flare/crates/helios-loop/src ./src
RUN cargo test --release && cargo build --release --bin flare-verify-pkg

# ----------------------------------------------------------------------------
# Stage 2: Python Kitchen Packager & Ignition planning stage
# ----------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS kitchen-packager
WORKDIR /opt/flare-loop
RUN pip install --no-cache-dir numpy==2.0.2
COPY flare/__init__.py ./flare/__init__.py
COPY flare/reference ./flare/reference
COPY flare/packager ./flare/packager
COPY flare/ignition ./flare/ignition
COPY flare/tests ./flare/tests
RUN python3 -m unittest discover -s flare/tests -p "test_*.py" -v
ENTRYPOINT ["python3", "-m", "flare.packager.package_loop"]

# ----------------------------------------------------------------------------
# Stage 3: Production Serving Container (Python-free Helios + Loop verifier)
# ----------------------------------------------------------------------------
FROM ${BASE_FLARE_IMAGE} AS runtime
LABEL org.opencontainers.image.title="ds41flash1017-looped-flare" \
      org.opencontainers.image.description="NVIDIA Flare serving container with native recurrent-depth loop verification & config support for DeepSeek-V4.1-Flash-1017"

COPY --from=rust-builder /src/helios-loop/target/release/flare-verify-pkg /usr/local/bin/flare-verify-pkg
COPY flare/patches/HELIOS_INTEGRATION.md /usr/local/share/flare-loop/HELIOS_INTEGRATION.md

ENV FLARE_MODEL=DeepSeek-V4.1-Flash \
    FLARE_CONTEXT=1048576 \
    FLARE_MAX_CONCURRENCY=32 \
    FLARE_MTP_DRAFT_TOKENS=7 \
    FLARE_MTP_BUDGET=128 \
    FLARE_MTP_ALPHA=0.6 \
    FLARE_SCHEDULER_POLICY=throughput \
    FLARE_MEMORY_LIMIT=-1G \
    FLARE_PREFIX_CACHE_MEMORY=112G \
    FLARE_LOOP_DEFAULT_DEPTH=2 \
    FLARE_LOOP_CD_OMEGA=0.0 \
    FLARE_OFFLINE=1
