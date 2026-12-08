# Simulator + GNN inference + API for the «Говорун» live demo.
# Build from the repository root:  docker compose -f live_demo/docker-compose.yml build
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONIOENCODING=utf-8
WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install torch_geometric numpy "fastapi>=0.111" "uvicorn>=0.30" "pydantic>=2" requests

COPY gnn ./gnn
COPY training_pipeline ./training_pipeline
COPY integrations ./integrations
COPY llm ./llm
COPY rag ./rag
COPY remediation ./remediation
COPY app ./app
COPY live_demo ./live_demo

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["python", "-m", "live_demo.server", "--port", "8000"]
