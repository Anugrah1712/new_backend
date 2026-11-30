FROM python:3.10-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# FAISS uses OpenMP. HTTPS providers and model downloads need CA certificates.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./

# Fetch the CPU wheel from PyTorch and resolve its dependencies from PyPI.
RUN python -m pip download --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu --dest /tmp/pytorch 'torch==2.10.0+cpu' \
    && python -m pip install /tmp/pytorch/torch-*.whl -r requirements.txt \
    && rm /tmp/pytorch/torch-*.whl \
    && python -m pip check \
    && python -c 'import torch; import faiss; from transformers.utils import is_torch_available; from sentence_transformers import SentenceTransformer; assert torch.version.cuda is None; assert is_torch_available()'

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && install -d -o 10001 -g 10001 -m 0750 \
        /data/runtime \
        /data/runtime/projects \
        /data/runtime/cache \
        /data/runtime/tmp \
    && install -d -o 10001 -g 10001 -m 0700 /data/runtime/kb_admin_state

ENV ADMIN_ALLOWED_CIDRS="" \
    BASE_OUTPUT_DIR=/data/runtime/projects \
    KB_STATE_DIR=/data/runtime/kb_admin_state \
    DB_PATH=/data/runtime/chatlog.db \
    CHAT_QUOTA_DB=/data/runtime/chat_daily_quota.sqlite3 \
    MODEL_BUDGET_DB=/data/runtime/model_budget.sqlite3 \
    HOME=/home/appuser \
    TMPDIR=/data/runtime/tmp \
    XDG_CACHE_HOME=/data/runtime/cache \
    HF_HOME=/data/runtime/cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/data/runtime/cache/sentence_transformers

COPY --chown=0:0 *.py lea_source.txt ./
RUN chmod 0444 /app/*.py /app/lea_source.txt

USER 10001:10001
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
