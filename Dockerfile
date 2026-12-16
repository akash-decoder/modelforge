FROM node:22-bookworm-slim AS frontend
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY index.html tsconfig.json ./
COPY frontend ./frontend
COPY public ./public
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api.py train.py workbench.py ./
COPY reports ./reports
COPY --from=frontend /app/dist ./dist
RUN python train.py && mkdir -p /app/state && useradd --create-home --uid 10001 mf && chown -R mf:mf /app/state
USER mf
ENV MODELFORGE_STATE=/app/state
EXPOSE 8000
CMD ["python","-m","uvicorn","api:app","--host","0.0.0.0","--port","8000"]
