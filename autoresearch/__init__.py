"""Autoresearch: LSTM transfer-learning strategy + integrity harness.

Modules:
    strategy    — model architecture, features, simulation (agent-writable)
    data        — data fetching / preprocessing (infra, immutable)
    metrics     — PSR / DSR / PBO math (infra, immutable)
    evaluate    — 3-phase gauntlet + security harness (infra, immutable)
    researcher  — autonomous LLM orchestration (infra, immutable)
    fetch_data  — one-off data downloader (see download instructions in README)

All entry points are run as modules from the repository root, e.g.:
    python -m autoresearch.evaluate
    python -m autoresearch.researcher
    python -m autoresearch.strategy
    python -m autoresearch.fetch_data
"""
