FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY preis_api ./preis_api
COPY tests ./tests
COPY preis.py healthcheck.py pytest.ini ./

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin preis
USER 10001

CMD ["python", "preis.py", "api"]
