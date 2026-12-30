FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY nerre ./nerre
COPY checkpoints ./checkpoints
RUN useradd -m app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=40s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "nerre.api:app", "--host", "0.0.0.0", "--port", "8000"]
