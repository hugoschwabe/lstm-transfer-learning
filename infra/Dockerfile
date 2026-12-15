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
# Build context is the repository root (see infra/docker-compose.yml).
COPY . .

# Generate harness checksums
RUN python -c "
import hashlib, json
checksums = {}
for f in ['autoresearch/evaluate.py', 'autoresearch/metrics.py', 'autoresearch/data.py', 'autoresearch/researcher.py', 'docs/program.md']:
    with open(f, 'rb') as fh:
        checksums[f] = hashlib.sha256(fh.read()).hexdigest()
with open('.harness_checksums.json', 'w') as fh:
    json.dump(checksums, fh, indent=4)
"

# Lock infrastructure files read-only (researcher.py + program.md are infra too)
RUN chmod 444 autoresearch/evaluate.py autoresearch/metrics.py autoresearch/data.py autoresearch/researcher.py docs/program.md .harness_checksums.json

# Ensure writable directories exist
RUN mkdir -p results/history results/logs results/models
RUN chmod 755 results results/history results/logs results/models

# strategy.py remains writable
RUN chmod 644 autoresearch/strategy.py

# Configure git for auto-commit tracking
RUN git config --global user.email "harness@autoresearch.local"
RUN git config --global user.name "Autoresearch Harness"

# Init git repo for the audit layer
RUN git init && git add -A && git commit -m "harness: initial snapshot"

RUN chmod +x infra/run_loop.sh

CMD ["./infra/run_loop.sh"]
