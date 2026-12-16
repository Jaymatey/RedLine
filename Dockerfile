# Stage 1: Build the React + Vite frontend
FROM node:20-slim AS frontend-builder
WORKDIR /frontend
COPY Frontend/package*.json ./
RUN npm ci
COPY Frontend/ ./
RUN npm run build

# Stage 2: Python backend + RapidOCR + SymPy + built frontend
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY Backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN python3 -c "from rapidocr import RapidOCR; RapidOCR()"

COPY Backend/ ./
COPY --from=frontend-builder /frontend/dist ./static
RUN mkdir -p /app/uploads && chmod -R 777 /app

EXPOSE 8080

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]