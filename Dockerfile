# Flower Classification - Streamlit aplikacija sa ResNet18 modelom (CPU)
#
# Izgradnja slike:   docker build -t flower-classification:1.0 .
# Pokretanje:        docker run --rm -p 8501:8501 flower-classification:1.0
# Aplikacija:        http://localhost:8501

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1) Zavisnosti: CPU verzija PyTorch-a (manja slika, bez CUDA biblioteka),
#    zatim ostale biblioteke sa tacnim verzijama kao u okruzenju projekta.
COPY requirements-docker.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2 \
    && pip install -r requirements-docker.txt

# 2) Kod aplikacije, tema i izabrani model (ResNet18 fine-tune, fold 1).
COPY app.py .
COPY .streamlit/ .streamlit/
COPY artifacts/final_runs/resnet18_finetune/fold_1/best_model.pth models/best_model.pth
ENV FLOWER_MODEL_PATH=/app/models/best_model.pth

# 3) Aplikacija ne radi kao root korisnik.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
