FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    MPLBACKEND=Agg \
    HOME=/root

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libegl1 libgles2 libegl-mesa0 libglib2.0-0 libgomp1 python3-tk git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-railway.txt .

RUN python -m pip install --upgrade pip && \
    python -m pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install -r requirements-railway.txt && \
    python -m pip check

COPY . .

RUN python -m pip install --no-deps -e .

EXPOSE 8000

CMD ["python", "scripts/railway_start.py"]
