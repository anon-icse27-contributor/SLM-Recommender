FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY council ./council
COPY configs ./configs

# data/ and results/ are mounted at runtime (see docker-compose.yml).
CMD ["python", "-m", "council.run", "--help"]
