# Reproducible container.   docker build -t concrete-strength-lab .
#                           docker run --rm -p 8501:8501 concrete-strength-lab   -> http://localhost:8501
#                           docker run --rm concrete-strength-lab python verify.py
FROM python:3.13.5-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
# Uses the hash-pinned lock if you generated one (see REPRODUCIBILITY.md); otherwise requirements.txt.
COPY requirements.txt requirements.lock* ./
RUN if [ -f requirements.lock ]; then pip install --require-hashes -r requirements.lock; \
    else pip install -r requirements.txt; fi
COPY app.py verify.py ./
COPY data ./data
COPY models ./models
COPY outputs ./outputs
COPY .streamlit ./.streamlit
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
