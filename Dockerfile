FROM python:3.12-slim

WORKDIR /app

COPY requirements-api.txt .

RUN pip install --no-cache-dir --default-timeout=300 -r requirements-api.txt

COPY src/ src/
COPY models/model.joblib models/model.joblib

EXPOSE 8000

CMD ["uvicorn", "src.mp092.api:app", "--host", "0.0.0.0", "--port", "8000"]
