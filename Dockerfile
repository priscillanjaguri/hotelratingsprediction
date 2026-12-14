FROM ghcr.io/astral-sh/uv:0.11.27 AS uv
FROM python:3.12-slim AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN useradd --create-home --uid 10001 predictor
WORKDIR /app
COPY pyproject.toml uv.lock ./

FROM base AS tools
RUN uv sync --locked --no-install-project --no-cache
ENV PATH="/app/.venv/bin:$PATH"
WORKDIR /workspace
USER predictor

FROM base AS web
RUN uv export --frozen --no-emit-project --prune jupyterlab --prune mlflow \
    --prune imbalanced-learn --prune matplotlib --prune seaborn --prune openpyxl \
    -o requirements.txt && uv pip install --system --no-cache -r requirements.txt
COPY .streamlit/config.toml .streamlit/config.toml
COPY images/ images/
COPY app.py common.py model.joblib model_votes.joblib lookup.joblib ./
USER predictor
COPY smoke_test.py ./
RUN python smoke_test.py
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8501')+'/_stcore/health',timeout=4)"
CMD ["sh", "-c", "exec streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true --browser.gatherUsageStats=false"]
