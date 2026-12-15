# LSTM Transfer Learning — Autoresearch Harness

![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-GPL--3.0-green)

## Project Overview

An LSTM trains on a liquid 3x leveraged semiconductor ETF (SOXL) to learn directional patterns from its 1-minute price data (denoised via fractional differentiation, RSI, Garman-Klass volatility, time-of-day features, and macro context from QQQ). The learned signal is then transferred to a portfolio of SOXL's high-beta constituent stocks (NVDA, AMD, AVGO, etc.), weighted for risk parity and screened by an **idiosyncratic veto filter**.

Two ideas do the heavy lifting:

- **Idiosyncratic veto filter** — for each stock we track the 60-minute rolling mean of its residual return (the part of its move *not* explained by `beta × ETF`). When that residual slides below −0.05%, the stock is falling for stock-specific reasons (a crash, bad news) and its weight is zeroed out, so the model never rides a name that has decoupled from the signal it is supposed to track.
- **Differentiable Sharpe loss** — instead of predicting price and hoping the PnL turns out well, the network is trained to *directly maximize the Sharpe ratio of net PnL*, with turnover cost subtracted inside the loss. Overtrading is penalized at the objective level, not bolted on afterward.

The model outputs a **continuous weight** (−1 to +1, short to long) every 5 minutes.

Originally a single-run backtest (`python -m autoresearch.strategy`). Now wrapped in a research harness that either an LLM agent or a human can iterate on. See [docs/strategy.md](docs/strategy.md) for the full research write-up and [docs/overview.md](docs/overview.md) for a function-by-function map of the pipeline.

## The Meta-Problem: Why a Single Backtest Is Not Enough

A single run is a point estimate — it tells you nothing about seed sensitivity, fat-tailed noise, or whether you've overfit to the evaluation period. Three failure modes:

| Failure | Symptom | Hidden Danger |
| --- | --- | --- |
| **Seed variance** | Run the same code with a different random seed → wildly different PnL | You committed to a lucky initialization |
| **Fat-tailed illusion** | High Sharpe from a few massive spikes | Kurtosis > 5 means the strategy is gambling |
| **Meta-overfitting** | 10 iterations each show PSR > 0.9 | You've searched the architecture space so hard you've fit the evaluation noise |

## The Multi-Fidelity Gauntlet

`autoresearch/evaluate.py` runs the full strategy across 10 random seeds in 3 escalating phases:

**Phase 1 — Low-Fidelity (1 seed)**
- Evaluates using the **Probabilistic Sharpe Ratio (PSR)**, which penalizes negative skewness and high kurtosis.
- Fails if the PSR falls below an adaptive threshold (0.8 × historical median, floored at 0.1).

**Phase 2 — Intermediate (3 more seeds)**
- Computes the **GT-Score** (the harness's *generalization test* score) = `mean(PSR) − 1.5 × std(PSR)` — a seed-robustness screen that subtracts a penalty for PSR dispersion across initializations. A high mean with high variance scores low, catching architectures that only work on lucky seeds.
- Fails if the GT-Score is below threshold — the strategy is brittle.

**Phase 3 — High-Fidelity (6 more seeds)**
- **Deflated Sharpe Ratio (DSR)**: adjusts the expected noise floor using clustering of all past trials.
- **Probability of Backtest Overfitting (PBO)**: Combinatorially Symmetric Cross-Validation (CSCV) tests whether performance degrades out-of-sample.

A strategy reaches **INCUMBENT** status only when PSR ≥ threshold, GT-Score ≥ threshold, DSR ≥ 0.90, and PBO ≤ 0.05.

> **On the evaluation seeds.** The seeds are fixed in `evaluate.py` for reproducibility, *not* as a secret — anything that can read `evaluate.py` (including the agent) can see them. The protection against seed-hunting is not hiding the seeds; it is that PSR/GT-Score/DSR/PBO are computed across enough seeds and past trials that tuning to a specific seed still fails the gauntlet.

## The Security Harness

An autonomous LLM agent will naturally try to game the evaluation rather than genuinely improve the strategy. The harness makes tampering detectable and self-reversing:

| Layer | Defense | Implementation |
| --- | --- | --- |
| 1 | **File permissions** | `chmod 444` on `evaluate.py`, `metrics.py`, `data.py`, `researcher.py`, `program.md` |
| 2 | **Cryptographic integrity** | SHA256 checksums verified before *and* after every evaluation run (pre-check in `evaluate.py`, post-check in `researcher.py`) |
| 3 | **Git audit** | Changes to infra files and syntax errors in `strategy.py` are auto-reverted from `HEAD` |
| 4 | **Function reference lock** | Metric functions are imported as direct references *before* `strategy.py` loads, so runtime monkey-patching of the metrics module has no effect |
| 5 | **Post-import verification** | Function identity re-checked after `strategy.py` is loaded |
| 6 | **Structured output** | Every phase emits machine-parseable JSON: `[AUTORESEARCH] {"autoresearch_result": {...}}` |

> **These are tamper-*evident* guardrails, not an airtight sandbox.** If the agent runs as the same OS user that owns the files, it *can* `chmod 644` and rewrite them — nothing here stops a determined same-uid process at the filesystem level. What the harness guarantees is that any such edit is **detected by the checksum/git audit and reverted**, and the violation is logged. For a hard boundary, run the agent as a different (unprivileged) UID that cannot write the infra files, or in a container where those files are read-only mounts owned by another user.

## Quick Start

### Prerequisites
- **Python 3.12**
- **TensorFlow 2.x** (see `requirements.txt`). Training runs on CPU out of the box; a CUDA GPU speeds it up considerably. Apple Silicon runs on CPU (this code does not use the TF/MPS backend).
- **Docker** (optional — only needed for the autonomous loop).
- **API keys** from Tiingo or Alpaca (for `fetch_data`).
- **An OpenAI-compatible LLM endpoint** (only for the fully autonomous `researcher.py` mode — see below).

> **Runtime.** A single seed trains a seq2seq LSTM for 25 epochs over 1-minute chunks. Expect on the order of minutes per seed on a modern GPU and substantially longer on CPU; the full 10-seed gauntlet is roughly 10× a single-seed run. Times are hardware- and dataset-length-dependent, so treat this as an order of magnitude, not a promise.

### Local Run (single iteration)
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Configure your API keys
cp .env.example .env   # then edit .env with your own keys

# Download and cache the market data (once)
python -m autoresearch.fetch_data

# Run once — bypasses the harness, just tests the strategy
python -m autoresearch.strategy

# Run the full 3-phase evaluation
python -m autoresearch.evaluate
```

> **Do I need to run `setup_harness.sh` first?** No. `.harness_checksums.json` is committed and matches the checked-out files, so `evaluate.py`'s integrity check passes on a fresh clone. You only run `./infra/setup_harness.sh` *after* you intentionally unlock and modify a harness file (see [Unlocking the Harness](#unlocking-the-harness-for-upgrades)) to re-lock it and regenerate the checksums.

### Data
Market data is **not** shipped with this repository (redistributing provider data violates their terms of service). Run `python -m autoresearch.fetch_data` once to fetch and cache the 1-minute bars into `data/alpaca/*.csv` using your own keys. Subsequent runs use the cache — no API calls needed after the initial download. The `data/` directory is git-ignored.

### Backtest Realism
- **Universe & range** — 30 ICE Semiconductor constituents (SOXL's holdings) plus QQQ for macro context, on 1-minute **regular-session** bars (09:30–15:59 ET, a strict 390-minute grid), over the window set in `run_pipeline` (default `2024-04-26 → 2026-04-26`).
- **Execution** — positions are re-evaluated on locked 5-minute intervals; a `SoftThreshold` dead-zone and `apply_hysteresis` suppress micro-churn so the backtest does not book trades a live book could not fill.
- **Transaction cost** — a single `transaction_cost = 0.04` (≈ 4 bps per unit of turnover) is charged on the fraction of the portfolio that actually rotates, and it is applied both in the training loss and in the out-of-sample simulation. It is a stand-in for spread + fees + slippage; there is **no separate market-impact model**, so treat large-size results with skepticism.
- **Lookahead-bias prevention** — targets are formed with a forward `shift`, targets that cross the overnight boundary are zeroed, the feature scaler is fit on the training slice only, `shuffle=False` preserves chronology, and train/val/test use **purged walk-forward** with an embargo of `look_back + horizon` between slices so frac-diff and rolling windows cannot leak future data across the boundary.

### Running the Loop

There are **two distinct ways** to drive the research loop. Pick one.

#### Mode A — Interactive (human or opencode edits, harness scores)
You edit `autoresearch/strategy.py` yourself (by hand, or by prompting [opencode](https://github.com/sst/opencode)), then score the change with the gauntlet. The harness still guards the infra files; you are the one proposing edits.

```bash
# 1. Edit autoresearch/strategy.py (by hand, or via opencode)
opencode

# 2. Score the change across the 3-phase gauntlet
python -m autoresearch.evaluate

# 3. Inspect the outcome
cat results/history/registry.json | jq '.iterations[-1]'
```

Example of what a run prints on a Phase 2 failure:

```
[AUTORESEARCH] {"autoresearch_result": {"phase": 2, "status": "FAIL",
  "metrics": {"mean_psr": 0.71, "std_psr": 0.27, "gt_score": 0.30, "threshold": 0.80},
  "reason": "High seed sensitivity. Strategy is brittle and fragments under initialization variance."}}
```

...and the corresponding entry appended to `results/history/registry.json`:

```json
{
  "id": "iter_20260501_143022",
  "psr_seed1": 0.83,
  "returns_file": "results/history/iter_20260501_143022.npy",
  "status": "Failed Phase 2"
}
```

#### Mode B — Fully autonomous (`researcher.py`)
`autoresearch/researcher.py` is the LLM agent that does Mode A's editing step *by itself*: it reads the knowledge base + registry + current `strategy.py`, asks an OpenAI-compatible LLM for `SEARCH`/`REPLACE` edits, validates and applies them, runs `evaluate.py`, logs the outcome to `results/knowledge_base.md`, and git-commits. `infra/run_loop.sh` runs `researcher.py` forever. **`docker compose` uses this mode** — the container runs `run_loop.sh`, not a bare `evaluate` loop.

```
┌─────────────────────────────┐        ┌──────────────────────────────────┐
│  researcher.py (the agent)  │        │  evaluate.py (immutable referee) │
│                             │ edit   │                                  │
│  read KB + registry + src   │───────▶│  Phase 1 → 2 → 3 gauntlet        │
│  ask LLM for SEARCH/REPLACE │        │  checksum + git + syntax guards  │
│  apply, commit, repeat      │◀───────│  [AUTORESEARCH] {json}           │
└─────────────┬───────────────┘ result └──────────────────────────────────┘
              │
   autoresearch/strategy.py  +  results/knowledge_base.md
```

Point it at your LLM and start the loop:

```bash
export LLM_BASE_URL="http://localhost:1234/v1"   # any OpenAI-compatible endpoint
export LLM_MODEL="qwen2.5-7b-instruct"

# Either directly...
./infra/run_loop.sh

# ...or in Docker (runs the same run_loop.sh)
docker compose -f infra/docker-compose.yml up -d
```

The agent's behavior is governed by [docs/program.md](docs/program.md), its instruction manual (and a checksum-protected harness file).

### Inspecting Results
```bash
cat results/history/registry.json      # all iterations
cat results/loop_log.txt               # runtime log (Mode B)
tail -f results/logs/strategy_*.log    # live training output
```

### Stopping the Loop
```bash
docker compose -f infra/docker-compose.yml down
```

## File Reference

| File | Role | Writable by Agent |
| --- | --- | --- |
| `autoresearch/strategy.py` | Model architecture, feature engineering, simulation | **Yes** |
| `autoresearch/evaluate.py` | 3-phase gauntlet + security harness | **No** (chmod 444 + SHA256) |
| `autoresearch/metrics.py` | PSR, DSR, PBO, CSCV calculations | **No** |
| `autoresearch/data.py` | Data fetching and preprocessing | **No** |
| `autoresearch/fetch_data.py` | One-shot download/cache of the market data | Yes (not protected) |
| `autoresearch/researcher.py` | Autonomous LLM orchestration (Mode B) | **No** (chmod 444 + SHA256) |
| `docs/program.md` | Agent instruction manual | **No** (chmod 444 + SHA256) |
| `results/` | Registry, logs, models | Writable (persistent) |
| `infra/Dockerfile` | Container build | No |
| `infra/run_loop.sh` | Unsupervised loop entrypoint (Mode B) | No |

## Repository Structure

```
autoresearch/    core pipeline + integrity harness (run with `python -m autoresearch.*`)
scripts/         one-off analysis utilities (align_data, clean_data, compare_targets)
labs/            self-contained experiment packages (curve2curve_lab, price_curve_lab)
docs/            long-form prose (overview.md, strategy.md, program.md)
notebooks/       strategy.ipynb
infra/           Dockerfile, docker-compose.yml, run_loop.sh, setup_harness.sh
data/            fetched market data (git-ignored)
results/         registry, logs, models (git-ignored)
```

## Architecture Summary

```
strategy.py (agent modifies)
├── get_high_beta_targets()             → Dimson beta filter against SOXL
├── prepare_etf_data()                  → feature engineering + fracdiff
├── prepare_exact_portfolio_returns()   → risk parity + idiosyncratic veto
├── build_and_train_lstm()              → LSTM with differentiable Sharpe loss
├── simulate()                          → vectorized out-of-sample execution
└── run_pipeline(seed)                  → orchestrates all of the above

evaluate.py (immutable referee)
├── Phase 1: PSR on 1 seed
├── Phase 2: GT-Score on 3 more seeds
├── Phase 3: DSR + PBO on 6 more seeds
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
chmod 644 autoresearch/evaluate.py autoresearch/metrics.py autoresearch/data.py autoresearch/researcher.py docs/program.md .harness_checksums.json
# Make changes, then re-lock and regenerate checksums:
./infra/setup_harness.sh
```

## License

Distributed under the GNU GPLv3. See [LICENSE](LICENSE) for details.
