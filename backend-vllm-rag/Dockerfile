FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
COPY requirements-faiss.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir -r requirements-faiss.txt || true

COPY app ./app

ENV PYTHONUNBUFFERED=1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
