# ── Marvin Voice API – Docker image ──────────────────────────────────────
# Use Debian-based Python so the EIM binary's dynamic libs are available
FROM python:3.11-slim

WORKDIR /app

# Install system libs the .eim ELF binary needs at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    libc6 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY main.py .

# The trained model binary – must be present before building
# Place your .eim file in this directory and name it model.eim
COPY model.eim .
RUN chmod +x model.eim

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
