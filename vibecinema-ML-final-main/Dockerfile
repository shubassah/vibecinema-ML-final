FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 HOST=0.0.0.0 PORT=10000 REQUIRE_SENTIMENT_API_KEY=1 MODEL_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY model ./model
COPY sentiment_service.py lite_runtime.py hinglish_detector.py preprocess.py ./
RUN useradd --create-home appuser
USER appuser
EXPOSE 10000
CMD ["python", "sentiment_service.py"]
