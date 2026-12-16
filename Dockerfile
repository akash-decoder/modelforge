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
COPY requirements.txt requirements-ml.txt ./
ARG INSTALL_ML=0
RUN pip install --no-cache-dir -r requirements.txt && if [ "$INSTALL_ML" = "1" ]; then pip install --no-cache-dir "psycopg[binary]==3.3.10" "mlflow-skinny==3.18.1" && pip install --no-cache-dir "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu; fi
COPY api.py train.py workbench.py modeling.py storage.py tracking.py security.py ./
COPY reports ./reports
COPY --from=frontend /app/dist ./dist
RUN python train.py && mkdir -p /app/state && useradd --create-home --uid 10001 mf && chown -R mf:mf /app/state
USER mf
ENV MODELFORGE_STATE=/app/state
EXPOSE 8000
CMD ["python","-m","uvicorn","api:app","--host","0.0.0.0","--port","8000"]
