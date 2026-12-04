# thor_deps and krt_release are curated runtime inputs provided by the release builder.
FROM public.ecr.aws/ubuntu/ubuntu:22.04@sha256:bea3e9ce454d8bbd1fc005efd77dd06e9ac3bcdeceb3efd9d2e0c7d6fc1a11e7

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates gcc libgomp1 libnuma1 python3 python3-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=thor_deps / /
COPY --from=krt_release /usr/ /usr/
COPY --from=krt_release /root/.triton/cache/ /root/.triton/cache/
COPY _startup.py policy.py run.py replay.py close_microwave.npz /opt/generalist_thor/

LABEL org.opencontainers.image.source="https://github.com/kairos-agi/kairos32" \
      org.opencontainers.image.version="rc50-cu130-rc7"

ENV PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:/opt/nvidia/l4t-gpu-libs/nvgpu:/usr/lib/aarch64-linux-gnu/nvidia
WORKDIR /opt/generalist_thor
ENTRYPOINT ["python3", "/opt/generalist_thor/run.py"]
