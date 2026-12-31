# This ISIT Advisor 백엔드 멀티 스테이지 Dockerfile
# 빌드: docker build -t this-isit-advisor-backend:$USER -f backend/Dockerfile .

# ---- 1단계 builder: 의존성 패키지 설치 전용
FROM python:3.11-slim AS builder
WORKDIR /build
COPY backend/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---- 2단계 runtime: 실행에 필요한 패키지와 코드·가상 샘플만 포함
FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /install /usr/local
COPY backend/ /app/
COPY build_db/ /opt/advisor/build_db/
COPY data/pack/ /data/pack/
COPY ["data/raw/정보보호_공시_FAQ_사례집_개정본(2025.2.).pdf", "data/raw/2026년 정보보호 공시 실무교육 최종본(배포용).pdf", "data/raw/정보보호_공시_가이드라인_개정본(2025.2.).pdf", "/data/raw/"]
ENV OLLAMA_URL=http://sdt-ollama-class:11434 \
    DATA_DIR=/data \
    VECTORSTORE_DIR=/vectorstore \
    SQLITE_PATH=/sqlite/advisor.sqlite3 \
    ADVISOR_ROOT=/opt/advisor \
    ADVISOR_PACK_DIR=/data/pack/KISA_2025.2 \
    PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "main:api", "--host", "0.0.0.0", "--port", "8000"]
