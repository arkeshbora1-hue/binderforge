# Reproducible CPU image for the binder design funnel.
# GPU is not required: ProteinMPNN is 1.66M parameters and the geometry
# stages are numpy. Swap the base image for a CUDA one only if you wire in
# RFdiffusion or a local ESMFold.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
      --extra-index-url https://download.pytorch.org/whl/cpu

COPY binderforge/ ./binderforge/
COPY vendor/ ./vendor/
COPY weights/ ./weights/
COPY run_pipeline.py fetch_targets.sh ./

RUN bash fetch_targets.sh

ENTRYPOINT ["python", "run_pipeline.py"]
CMD ["--toy"]

# ---------------------------------------------------------------------------
# GPU variant with real ESMFold:
#   docker build --build-arg BASE=nvidia/cuda:12.8.0-runtime-ubuntu22.04 .
# then, inside the image:
#   pip install torch --index-url https://download.pytorch.org/whl/cu128
#   pip install transformers accelerate
# ESM-2 3B at fp16 needs ~6.1 GB of device memory; below that the pipeline
# falls back to the labelled surrogate rather than failing.
# ---------------------------------------------------------------------------
