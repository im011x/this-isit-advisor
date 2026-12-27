# This ISIT Advisor 프론트엔드(Streamlit) 멀티 스테이지 Dockerfile
# 빌드: docker build -t this-isit-advisor-frontend:$USER -f frontend/Dockerfile .

FROM python:3.11-slim AS builder
WORKDIR /build
COPY frontend/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /install /usr/local
COPY frontend/ /app/
ENV BACKEND_URL=http://backend:8000 \
    PYTHONUNBUFFERED=1
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port", "8501", "--server.address", "0.0.0.0", "--browser.gatherUsageStats", "false"]
