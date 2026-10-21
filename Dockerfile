# Container for deploying the web demo (Render, Railway, Fly.io, Google Cloud Run, ...)
#   docker build -t csc8830-cv .
#   docker run -p 8000:8000 csc8830-cv        ->  http://localhost:8000
FROM python:3.11-slim
WORKDIR /app
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt
COPY . .
RUN python tests/test_synthetic.py --save-sample   # self-test + demo data; fails the build if broken
ENV PORT=8000
CMD gunicorn -w 1 --threads 4 -t 300 -b 0.0.0.0:${PORT} webapp.app:app
