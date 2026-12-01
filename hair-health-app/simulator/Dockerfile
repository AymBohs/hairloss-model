FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY simulate.py .
# ENTRYPOINT is fixed; CMD holds default arguments that you can override on the command line
ENTRYPOINT ["python", "simulate.py"]
CMD ["--n", "200", "--rate", "5"]