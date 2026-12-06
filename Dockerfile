FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    DATABASE_URL=sqlite:////data/agentic_sql_demo.db

WORKDIR /app
COPY pyproject.toml README.md ./
COPY agents ./agents
COPY config ./config
COPY database ./database
COPY eval ./eval
COPY llm ./llm
COPY services ./services
COPY state ./state
COPY tools ./tools
COPY ui ./ui
COPY main.py ./

RUN pip install --no-cache-dir ".[openai,ui]" \
    && useradd --create-home app && mkdir /data && chown app /data
USER app

EXPOSE 8000 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["python", "main.py", "--serve"]
