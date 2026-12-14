FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN useradd --create-home --uid 10001 appuser
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py train.py ./
COPY src/ ./src/
COPY templates/ ./templates/
RUN mkdir /app/outputs && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
# Supply trained artifacts via read-only bind mount at /app/outputs.
CMD ["gunicorn", "--workers", "1", "--bind", "0.0.0.0:8000", "--timeout", "60", "app:app"]
