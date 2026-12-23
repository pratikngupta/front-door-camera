FROM python:3.12-slim
WORKDIR /app
# Unbuffered stdout/stderr so `docker logs` streams lines as they happen
# instead of flushing in 8KB chunks.
ENV PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Runtime modules only; extract_templates.py is a dev tool, not shipped.
COPY archive.py config.py detector.py door_sensor.py main.py state.py ./
COPY image/templates/ image/templates/
USER nobody
CMD ["python", "main.py"]