FROM python:3.12-slim

ENV PIP_REQUIRE_VIRTUALENV=false
WORKDIR /app

# Install system deps (git required for harness audit)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps (layer caching — rebuild only if requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files (excluding data/, results/, venv/ via .dockerignore)
COPY . .

# Generate harness checksums
RUN python -c "
import hashlib, json
checksums = {}
for f in ['evaluate.py', 'metrics.py', 'data.py', 'researcher.py', 'program.md']:
    with open(f, 'rb') as fh:
        checksums[f] = hashlib.sha256(fh.read()).hexdigest()
with open('.harness_checksums.json', 'w') as fh:
    json.dump(checksums, fh, indent=4)
"

# Lock infrastructure files read-only (researcher.py + program.md are infra too)
RUN chmod 444 evaluate.py metrics.py data.py researcher.py program.md .harness_checksums.json

# Ensure writable directories exist
RUN mkdir -p results/history results/logs results/models
RUN chmod 755 results results/history results/logs results/models

# strategy.py remains writable
RUN chmod 644 strategy.py

# Configure git for auto-commit tracking
RUN git config --global user.email "harness@autoresearch.local"
RUN git config --global user.name "Autoresearch Harness"

# Init git repo for the audit layer
RUN git init && git add -A && git commit -m "harness: initial snapshot"

RUN chmod +x run_loop.sh

CMD ["./run_loop.sh"]
