# API image. Build from the repo root: docker compose build api
# (or: docker build -f api/Dockerfile .). Multi-arch: python:3.10-slim and the PyTorch CPU
# index both publish linux/arm64 and linux/amd64 wheels.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/app/.cache/huggingface \
    ANONYMIZED_TELEMETRY=False

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/chroma_db \
    && chown app:app /app /app/chroma_db
WORKDIR /app

# CPU-only PyTorch first, so sentence-transformers finds torch already installed and does not
# pull the CUDA build. Only the torch wheel comes from PyTorch's index (--no-deps): that index
# carries some dependencies as source only, without the tools to build them. The second install
# fetches torch's dependencies from PyPI; the installed 2.x.y+cpu already satisfies torch==2.x.y.
ARG TORCH_VERSION=2.14.1
RUN pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}" \
    && pip install "torch==${TORCH_VERSION}" \
    && python -c "import torch; assert torch.version.cuda is None, torch.version.cuda; print('torch', torch.__version__)"

# Then exactly what requirements.txt pins: a wrong or missing pin fails here or at import below.
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && pip check \
    && python -c "import torch; assert torch.version.cuda is None, 'requirements.txt replaced CPU torch'"

# Download the cross-encoder at build time into the app user's cache (no network needed at
# runtime). Must equal rag_engine.job_matcher.RERANK_MODEL; checked after the code is copied.
ARG RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
USER app
RUN python -c "import sys; from sentence_transformers import CrossEncoder; CrossEncoder(sys.argv[1])" "${RERANK_MODEL}"

COPY --chown=app:app matching_agent.py agent_schemas.py ./
COPY --chown=app:app api/ api/
COPY --chown=app:app rag_engine/ rag_engine/
COPY --chown=app:app file_assistant/ file_assistant/
COPY --chown=app:app resumes/ resumes/
COPY --chown=app:app job_descriptions/ job_descriptions/
RUN python -c "import sys; from rag_engine.job_matcher import RERANK_MODEL as m; \
sys.exit(0 if m == sys.argv[1] else f'RERANK_MODEL is {m}, image has {sys.argv[1]}: update the ARG')" "${RERANK_MODEL}" \
    && python -c "import api.main, matching_agent"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 8000
ENTRYPOINT ["/app/api/entrypoint.sh"]
