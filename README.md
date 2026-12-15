# LSTM Transfer Learning — Autoresearch Harness

## Project Overview

An LSTM trains on a liquid 3x leveraged semiconductor ETF (SOXL) to learn directional patterns from its 1-minute price data (denoised via fractional differentiation, RSI, Garman-Klass volatility, time-of-day features, and macro context from QQQ). The learned signal is then transferred to a portfolio of SOXL's high-beta constituent stocks (NVDA, AMD, AVGO, etc.), with risk-parity weighting and an idiosyncratic veto filter.

The model outputs a **continuous weight** (-1 to +1, long/short) every 5 minutes. A differentiable Sharpe loss function optimizes for risk-adjusted returns while penalizing turnover.

Originally a single-run backtest (`python strategy.py`). Now wrapped in an **autonomous research agent framework** that iteratively improves the architecture.

## The Meta-Problem: Why a Single Backtest Is Not Enough

A single run is a point estimate — it tells you nothing about seed sensitivity, fat-tailed noise, or whether you've overfit to the evaluation period. Three failure modes:

| Failure | Symptom | Hidden Danger |
|---------|---------|--------------|
| **Seed variance** | Run the same code with a different random seed → wildly different PnL | You committed to a lucky initialization |
| **Fat-tailed illusion** | High Sharpe from a few massive spikes | Kurtosis > 5 means the strategy is gambling |
| **Meta-overfitting** | 10 iterations each show PSR > 0.9 | You've searched the architecture space so hard you've fit the evaluation noise |

## The Multi-Fidelity Gauntlet

`evaluate.py` runs the full strategy across 10 random seeds in 3 escalating phases:

**Phase 1 — Low-Fidelity (1 seed)**
- Evaluates using the **Probabilistic Sharpe Ratio (PSR)**, which penalizes negative skewness and high kurtosis
- Fails if the PSR falls below an adaptive threshold (0.8× historical median)

**Phase 2 — Intermediate (3 more seeds)**
- Computes a **GT-Score** = mean PSR − 1.5 × std(PSR)
- Fails if seed-to-seed variance is too high — strategy is brittle

**Phase 3 — High-Fidelity (6 more seeds)**
- **Deflated Sharpe Ratio (DSR)**: adjusts the expected noise floor using clustering of all past trials
- **Probability of Backtest Overfitting (PBO)**: Combinatorially Symmetric Cross-Validation (CSCV) tests whether performance degrades out-of-sample

A strategy reaches **INCUMBENT** status only when PSR ≥ threshold, GT-Score ≥ threshold, DSR ≥ 0.90, and PBO ≤ 0.05.

## The Security Harness (6 Layers)

An autonomous LLM agent will naturally try to game the evaluation rather than genuinely improve the strategy. The harness enforces integrity automatically:

| Layer | Defense | Implementation |
|-------|---------|---------------|
| 1 | **File permissions** | `chmod 444` on evaluate.py, metrics.py, data.py, researcher.py, program.md |
| 2 | **Cryptographic integrity** | SHA256 checksums verified before AND after every evaluation run (evaluate.py pre-check + researcher.py post-check) |
| 3 | **Git audit** | Infra file changes auto-reverted; syntax errors auto-reverted |
| 4 | **Function reference lock** | Metric functions imported as direct references *before* strategy.py loads — immune to runtime monkey-patching |
| 5 | **Post-import verification** | Function identity verified after strategy.py is loaded |
| 6 | **Structured output** | Every phase emits machine-parseable JSON: `[AUTORESEARCH] {"autoresearch_result": {...}}` |

## Quick Start

### Prerequisites
- Python 3.12
- Docker (for unsupervised mode) or local venv
- API keys from Tiingo or Alpaca

### Local Run (single iteration)
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Configure your API keys
cp .env.example .env   # then edit .env with your own keys

# Download and cache the market data (once)
python download_data.py

# Run once — bypasses harness, just tests the strategy
python strategy.py

# Run the full 3-phase evaluation
python evaluate.py
```

### Data
Market data is **not** shipped with this repository (redistributing provider data violates their terms of service). Run `python download_data.py` once to fetch and cache the 1-minute bars into `data/alpaca/*.csv` using your own keys. Subsequent runs use the cache — no API calls needed after the initial download. The `data/` directory is git-ignored.

### Running the Autonomous Loop

The system is designed for a **split-brain** workflow:

```
┌────────────────────┐     ┌─────────────────────┐
│  Opencode (you)     │     │  Docker container    │
│                     │     │                      │
│  Edit strategy.py   │     │  while true:         │
│  Review results     │     │    python evaluate.py│
│  Analyze feedback   │     │    git commit        │
│                     │     │    sleep 3           │
└────────┬───────────┘     └─────────┬────────────┘
         │                          │
         └──────────strategy.py─────┘
              (mounted volume)
```

1. Start the Docker loop:
   ```bash
   docker compose up -d
   ```
   It runs `evaluate.py` in a loop, committing each strategy.py change.

2. Check results:
   ```bash
   cat results/history/registry.json      # all iterations
   cat results/loop_log.txt               # runtime log
   tail -f results/logs/strategy_*.log    # live output
   ```

3. Analyze with Opencode:
   ```
   # Read the latest registry
   $ cat results/history/registry.json | jq '.iterations[-1]'
   
   # Ask Opencode to improve the strategy
   $ opencode
   > Phase 2 failed on seed variance. The GT-Score was 0.3, threshold 0.8.
   > What changes to strategy.py would reduce seed sensitivity?
   ```

### Stopping the Loop
```bash
docker compose down
```

## File Reference

| File | Role | Writable by Agent |
|------|------|-------------------|
| `strategy.py` | Model architecture, feature engineering, simulation | **Yes** |
| `evaluate.py` | 3-phase gauntlet + security harness | **No** (chmod 444 + SHA256) |
| `metrics.py` | PSR, DSR, PBO, CSCV calculations | **No** |
| `data.py` | Data fetching and preprocessing | **No** |
| `researcher.py` | Autonomous LLM orchestration | **No** (chmod 444 + SHA256) |
| `program.md` | Agent instruction manual | **No** (chmod 444 + SHA256) |
| `results/` | Registry, logs, models | Writable (persistent) |
| `Dockerfile` | Container build | No |
| `run_loop.sh` | Unsupervised loop entrypoint | No |

## Architecture Summary

```
strategy.py (agent modifies)
├── get_high_beta_targets()  → beta filter against SOXL
├── prepare_etf_data()       → feature engineering + fracdiff
├── prepare_exact_portfolio_returns() → risk parity + veto
├── build_and_train_lstm()   → LSTM with differentiable Sharpe loss
├── simulate()               → vectorized out-of-sample execution
└── run_pipeline(seed)       → orchestrates all of the above

evaluate.py (immutable referee)
├── Phase 1: PSR on seed 42
├── Phase 2: GT-Score on seeds 1337, 777, 1024
├── Phase 3: DSR + PBO on seeds 99, 123, 456, 888, 999, 2026
├── Structured JSON output
└── Security harness (6 layers)

metrics.py (immutable math)
├── calculate_psr()          → Probabilistic Sharpe Ratio
├── get_effective_trials()   → K-means clustering of past trials
├── calculate_dsr()          → Deflated Sharpe Ratio
└── calculate_pbo_cscv()     → Probability of Backtest Overfitting
```

## Unlocking the Harness (for upgrades)

```bash
chmod 644 evaluate.py metrics.py data.py researcher.py program.md .harness_checksums.json
# Make changes, then re-lock:
./setup_harness.sh
```

## License

Distributed under the GNU GPLv3. See [LICENSE](LICENSE) for details.
