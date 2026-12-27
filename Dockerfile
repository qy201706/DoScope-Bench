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
COPY pyproject.toml MANIFEST.in requirements.txt ./
COPY doscope ./doscope
COPY experiments ./experiments
COPY plots ./plots
COPY SHA256SUMS README.md DATA.md THIRD_PARTY_NOTICES.md CITATION.cff LICENSE ./
COPY tests ./tests
COPY examples ./examples

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.0 \
    && pip install --no-cache-dir -r requirements.txt -e ".[gateway,wire]" \
    && pip check

# Mount or unpack DoScope-Bench-core-v1.0.0.tar.gz into /workspace before running verify/reproduce.
CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]
