FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

# CPU-only PyTorch (small, no CUDA). This layer is cached between builds.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt .
RUN pip install -r requirements.txt

# App code, then the trained model + metrics.json written by kaggle/train.py
COPY app/app.py app/app.py
COPY model/model.pt model/metrics.json app/model/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["gunicorn", "--chdir", "app", "-w", "1", "--threads", "4", "--timeout", "120", "-b", "0.0.0.0:8000", "app:app"]
