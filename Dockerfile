FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY forecast_vintage_review ./forecast_vintage_review
COPY scripts/cache_dense_model.py ./scripts/cache_dense_model.py
RUN python -m scripts.cache_dense_model --cache /app/model-cache
ENV DENSE_MODEL_CACHE=/app/model-cache
COPY data ./data
EXPOSE 8000
CMD ["uvicorn", "forecast_vintage_review.app:app", "--host", "0.0.0.0", "--port", "8000"]
