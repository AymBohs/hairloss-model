FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY drift.py monitor.py ./
# -u: print logs immediately so "docker compose logs" shows them live
CMD ["python", "-u", "monitor.py"]
