FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        g++ \
        zstd \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml requirements*.txt ./
COPY doscope ./doscope
COPY experiments ./experiments
COPY plots ./plots
COPY paper/expected.json paper/source-digests.json ./paper/
COPY SHA256SUMS README.md DATASET.md REPRODUCING.md DATA_ACCESS.md LICENSE ./
COPY tests ./tests
COPY examples ./examples

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<3.0" \
    && pip install --no-cache-dir -e ".[gateway,wire]"

# Mount or unpack DoScope-Bench-core-v1.0.0.tar.gz into /workspace before running verify/reproduce.
CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]
